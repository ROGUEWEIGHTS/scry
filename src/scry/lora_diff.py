# Depends on: math, typing, numpy, norm_fold.py, swiglu_tensor.py.
# Provides: exact pure-FP64 virtual-LoRA layer diff math (2D baselines, 3-factor mlp_gauge shift, 3-site [SDW] shift, factored OV/QK shifts, and correlation adjudication).
"""Pure-NumPy FP64 virtual-LoRA checkpoint diff geometry without materializing dense deltas."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .norm_fold import effective_norm_scale, fold_mlp_norms
from .swiglu_tensor import _mode_marginal, _weighted_subspace_cosine, entropic_scaling_f_theta

DEFAULT_LORA_SCALE = 16.0
MLP_PROJS = ("gate_proj", "up_proj", "down_proj")
ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")


def lora_delta_factors(
    lora_a: np.ndarray, lora_b: np.ndarray, *, scale: float = DEFAULT_LORA_SCALE, layout: str = "mlx"
) -> tuple[np.ndarray, np.ndarray]:
    """Return FP64 (L, R) with ΔW = L @ R.T. Supports mlx (in,r),(r,out) and ba (r,in),(out,r)."""
    a, b = np.asarray(lora_a, dtype=np.float64), np.asarray(lora_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"Expected finite 2D LoRA factors, got {a.shape}, {b.shape}")
    s = float(scale)
    if layout == "mlx":
        if a.shape[1] != b.shape[0]:
            raise ValueError(f"Incompatible mlx LoRA shapes: a={a.shape}, b={b.shape}")
        return np.ascontiguousarray(s * b.T), np.ascontiguousarray(a)
    if layout == "ba":
        if a.shape[0] != b.shape[1]:
            raise ValueError(f"Incompatible ba LoRA shapes: a={a.shape}, b={b.shape}")
        return np.ascontiguousarray(s * b), np.ascontiguousarray(a.T)
    raise ValueError(f"Unknown LoRA layout: {layout!r}")


def subtract_factors(l1: np.ndarray, r1: np.ndarray, l0: np.ndarray, r0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact low-rank difference (L1 @ R1.T) - (L0 @ R0.T) = [L1, -L0] @ [R1, R0].T."""
    return np.hstack([l1, -l0]), np.hstack([r1, r0])


def lowrank_norms(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Exact Frobenius and spectral (top singular value) norms of L @ R.T via compact QR."""
    if left.shape[1] == 0 or not (np.any(left) and np.any(right)):
        return 0.0, 0.0
    r_l, r_r = np.linalg.qr(left, mode="r"), np.linalg.qr(right, mode="r")
    sv = np.linalg.svd(r_l @ r_r.T, compute_uv=False)
    return float(np.linalg.norm(sv)), float(sv[0]) if sv.size else 0.0


def _virtual_row_norms(w_base: np.ndarray, left: np.ndarray, right: np.ndarray, base_row_sq: np.ndarray) -> np.ndarray:
    """Exact row norms of W_base + L @ R.T without materializing dense delta."""
    if left.shape[1] == 0 or not (np.any(left) and np.any(right)):
        return np.sqrt(np.maximum(base_row_sq, 0.0))
    wr, g_r = w_base @ right, right.T @ right
    delta_sq = np.maximum(np.sum((left @ g_r) * left, axis=1), 0.0)
    new_sq = base_row_sq + 2.0 * np.sum(left * wr, axis=1) + delta_sq
    cancel = new_sq < 1e-6 * (base_row_sq + delta_sq)
    if np.any(cancel):
        idx = np.flatnonzero(cancel)
        rows = w_base[idx] + left[idx] @ right.T
        new_sq[idx] = np.sum(rows * rows, axis=1)
    return np.sqrt(np.maximum(new_sq, 0.0))


def _virtual_frob_norm(base_frob_sq: float, w_base: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    """Exact ||W_base + L @ R.T||_F without materializing dense delta."""
    if left.shape[1] == 0 or not (np.any(left) and np.any(right)):
        return math.sqrt(max(base_frob_sq, 0.0))
    dfrob, _ = lowrank_norms(left, right)
    val = base_frob_sq + 2.0 * float(np.sum(left * (w_base @ right))) + dfrob * dfrob
    if val < 1e-6 * (base_frob_sq + dfrob * dfrob):
        return float(np.linalg.norm(w_base + left @ right.T))
    return math.sqrt(max(val, 0.0))


def _gauge_stats(g: np.ndarray, top_k: int = 64) -> dict:
    n, k = int(g.size), min(int(top_k), int(g.size))
    order = np.argsort(-g, kind="stable")
    tot = float(np.sum(g))
    if n > 0 and tot > 1e-30:
        p = g[order] / tot
        pos = p[p > 0.0]
        erank = float(np.exp(-np.dot(pos, np.log(pos))))
        gini = float(1.0 - np.dot(2.0 * np.arange(n, dtype=np.float64) + 1.0, p) / float(n))
    else:
        erank, gini = 0.0, 0.0
    return {"sum": tot, "gini": gini, "erank": erank, "top_k": frozenset(int(i) for i in order[:k])}


def _top_right_eigh(gram: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(0.5 * (gram + gram.T))
    return evecs[:, -rank:][:, ::-1], np.sqrt(np.maximum(evals[-rank:][::-1], 0.0))


def _virtual_top_right(
    w_base: np.ndarray, gram_base: np.ndarray, u_warm: np.ndarray, left: np.ndarray, right: np.ndarray,
    rank: int, *, tol: float = 1e-13, max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact top-r right singular subspace of W_base + L @ R.T via warm thick-restart Block-Krylov."""
    d, r = gram_base.shape[0], min(int(rank), w_base.shape[0], gram_base.shape[0])
    if left.shape[1] == 0 or not (np.any(left) and np.any(right)):
        u = u_warm[:, :r]
        s = np.sqrt(np.maximum(np.sum(u * (gram_base @ u), axis=0), 0.0))
        return u, s, w_base @ u
    b_mat, g_l = w_base.T @ left, left.T @ left
    gram_new = gram_base + b_mat @ right.T + right @ b_mat.T + (right @ g_l) @ right.T
    gram_new = 0.5 * (gram_new + gram_new.T)
    if d <= 256:
        u, s = _top_right_eigh(gram_new, r)
    else:
        q_sub, _ = np.linalg.qr(np.hstack([u_warm, b_mat, right]), mode="reduced")
        w_sub, converged = gram_new @ q_sub, False
        u_top, ev_top = u_warm[:, :r], np.zeros(r, dtype=np.float64)
        for _ in range(max_iter):
            h_mat = q_sub.T @ w_sub
            ev, ec = np.linalg.eigh(0.5 * (h_mat + h_mat.T))
            idx = np.argsort(ev)[::-1]
            ev_top, u_top = ev[idx[:r]], q_sub @ ec[:, idx[:r]]
            res = (w_sub @ ec[:, idx[:r]]) - u_top * ev_top
            rel = np.linalg.norm(res, axis=0) / np.maximum(np.abs(ev_top), 1e-12)
            if float(np.max(rel)) < tol:
                converged = True
                break
            v_new = res[:, rel >= tol]
            if q_sub.shape[1] + v_new.shape[1] > max(180, 4 * r + 48):
                n_keep = min(r + 32, h_mat.shape[0])
                q_sub, w_sub = q_sub @ ec[:, idx[:n_keep]], w_sub @ ec[:, idx[:n_keep]]
            v_new = v_new - q_sub @ (q_sub.T @ v_new)
            v_new = v_new - q_sub @ (q_sub.T @ v_new)
            keep = np.linalg.norm(v_new, axis=0) > 1e-12 * np.maximum(np.linalg.norm(res[:, rel >= tol], axis=0), 1e-12)
            if not np.any(keep):
                break
            u_v, s_v, _ = np.linalg.svd(v_new[:, keep], full_matrices=False)
            v_orth = u_v[:, s_v > 1e-12 * s_v[0]]
            v_orth, _ = np.linalg.qr(v_orth - q_sub @ (q_sub.T @ v_orth), mode="reduced")
            q_sub, w_sub = np.hstack([q_sub, v_orth]), np.hstack([w_sub, gram_new @ v_orth])
        u, s = (u_top, np.sqrt(np.maximum(ev_top, 0.0))) if converged else _top_right_eigh(gram_new, r)
    return u, s, (w_base @ u) + left @ (right.T @ u)


def _sdw_from_subspaces(subs: tuple, *, sdw_max_iter: int = 40, rel_eig_floor: float = 1e-3) -> dict:
    (u_g, s_g, a_g), (u_u, s_u, a_u), (u_d, s_d, a_d) = subs
    core = np.einsum("ja,jb,jc->abc", a_g, a_u, a_d, optimize=True)
    core_frob = float(np.linalg.norm(core))
    init_f = float(2.0 ** (sum(_mode_marginal(core / core_frob, k)[2] for k in range(3)) / 3.0)) if core_frob > 1e-30 else 0.0
    f_th = float(entropic_scaling_f_theta(core, max_iter=sdw_max_iter, rel_eig_floor=rel_eig_floor)["f_theta"]) if sdw_max_iter > 0 else init_f
    a_gu = _weighted_subspace_cosine(u_g, s_g, u_u, s_u)
    a_gd, a_ud = _weighted_subspace_cosine(u_g, s_g, u_d, s_d), _weighted_subspace_cosine(u_u, s_u, u_d, s_d)
    return {"core_frob": core_frob, "initial_f_theta": init_f, "f_theta": f_th,
            "gate_up_align": a_gu, "trilinear_align_mean": (a_gu + a_gd + a_ud) / 3.0}


def prepare_mlp_base(
    w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, *,
    post_norm: np.ndarray | None = None, pre_norm: np.ndarray | None = None,
    gemma_unit_offset: bool = False, core_rank: int = 24, top_k: int = 64, sdw_max_iter: int = 40,
) -> dict:
    """Precompute base MLP norms, Grams, warm eigenspaces, gauge, and [SDW] once per layer."""
    wg_r, wu_r, wd_r = (np.asarray(x, dtype=np.float64) for x in (w_gate, w_up, w_down))
    raw_sq = {p: float(np.sum(m * m)) for p, m in zip(MLP_PROJS, (wg_r, wu_r, wd_r))}
    pre_s = effective_norm_scale(pre_norm, gemma_unit_offset=gemma_unit_offset) if pre_norm is not None else None
    post_s = effective_norm_scale(post_norm, gemma_unit_offset=gemma_unit_offset) if post_norm is not None else None
    wg, wu, wd = fold_mlp_norms(wg_r, wu_r, wd_r, post_norm=post_norm, pre_norm=pre_norm, gemma_unit_offset=gemma_unit_offset)
    rsq_g, rsq_u, csq_d = np.sum(wg * wg, axis=1), np.sum(wu * wu, axis=1), np.sum(wd * wd, axis=0)
    gauge = np.sqrt(rsq_g) * np.sqrt(rsq_u) * np.sqrt(csq_d)
    r, warm_k = min(int(core_rank), wg.shape[0], wg.shape[1]), min(int(core_rank) + 16, wg.shape[1])
    grams = (wg.T @ wg, wu.T @ wu, wd @ wd.T)
    warms = tuple(_top_right_eigh(g, warm_k) for g in grams)
    subs = tuple((u[:, :r], s[:r], m @ u[:, :r]) for (u, s), m in zip(warms, (wg, wu, wd.T)))
    return {
        "wg_raw": wg_r, "wu_raw": wu_r, "wd_raw": wd_r, "wg": wg, "wu": wu, "wd": wd,
        "pre_scale": pre_s, "post_scale": post_s, "rsq_g": rsq_g, "rsq_u": rsq_u, "csq_d": csq_d,
        "grams": grams, "u_warms": tuple(u for u, _ in warms),
        "core_rank": r, "top_k": int(top_k), "sdw_max_iter": int(sdw_max_iter),
        "state": {"raw_frob": {p: math.sqrt(v) for p, v in raw_sq.items()}, "raw_frob_sq": raw_sq,
                  "gauge": gauge, "gauge_stats": _gauge_stats(gauge, top_k=top_k),
                  "sdw": _sdw_from_subspaces(subs, sdw_max_iter=sdw_max_iter)},
    }


def virtual_mlp_state(base: dict, factors: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Compute exact gauge, raw Frobenius, and [SDW] state for virtual W_base + L @ R.T."""
    raw_frob = {p: _virtual_frob_norm(base["state"]["raw_frob_sq"][p], base[k], *factors[p])
                for p, k in (("gate_proj", "wg_raw"), ("up_proj", "wu_raw"), ("down_proj", "wd_raw"))}
    pre_s, post_s = base["pre_scale"], base["post_scale"]
    eff = {
        "gate_proj": (factors["gate_proj"][0], factors["gate_proj"][1] * pre_s[:, None] if pre_s is not None else factors["gate_proj"][1]),
        "up_proj": (factors["up_proj"][0], factors["up_proj"][1] * pre_s[:, None] if pre_s is not None else factors["up_proj"][1]),
        "down_proj": (factors["down_proj"][0] * post_s[:, None] if post_s is not None else factors["down_proj"][0], factors["down_proj"][1]),
    }
    ng = _virtual_row_norms(base["wg"], *eff["gate_proj"], base["rsq_g"])
    nu = _virtual_row_norms(base["wu"], *eff["up_proj"], base["rsq_u"])
    nd = _virtual_row_norms(base["wd"].T, eff["down_proj"][1], eff["down_proj"][0], base["csq_d"])
    gauge = ng * nu * nd
    r = base["core_rank"]
    subs = (
        _virtual_top_right(base["wg"], base["grams"][0], base["u_warms"][0], *eff["gate_proj"], r),
        _virtual_top_right(base["wu"], base["grams"][1], base["u_warms"][1], *eff["up_proj"], r),
        _virtual_top_right(base["wd"].T, base["grams"][2], base["u_warms"][2], eff["down_proj"][1], eff["down_proj"][0], r),
    )
    return {"raw_frob": raw_frob, "gauge": gauge, "gauge_stats": _gauge_stats(gauge, top_k=base["top_k"]),
            "sdw": _sdw_from_subspaces(subs, sdw_max_iter=base["sdw_max_iter"])}


def _delta_neuron_norms(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape[1] == 0 or not (np.any(left) and np.any(right)):
        return np.zeros(left.shape[0], dtype=np.float64)
    return np.sqrt(np.maximum(np.sum((left @ (right.T @ right)) * left, axis=1), 0.0))


def diff_mlp_states(ref_state: dict, new_state: dict, delta_factors: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Compute exact 2D Frobenius/spectral baselines vs coupled 3-factor gauge & [SDW] shifts."""
    frobs, specs, rels = {}, {}, {}
    for p in MLP_PROJS:
        frobs[p], specs[p] = lowrank_norms(*delta_factors[p])
        denom = ref_state["raw_frob"][p]
        rels[p] = frobs[p] / denom if denom > 1e-30 else 0.0
    frob_mlp = math.sqrt(sum(v * v for v in frobs.values()))
    ref_tot = math.sqrt(sum(ref_state["raw_frob"][p] ** 2 for p in MLP_PROJS))
    rel_frob_mlp, incoh_rel = (frob_mlp / ref_tot if ref_tot > 1e-30 else 0.0), sum(rels.values())
    dg_vec, st0, st1 = new_state["gauge"] - ref_state["gauge"], ref_state["gauge_stats"], new_state["gauge_stats"]
    gauge_l1 = float(np.sum(np.abs(dg_vec)))
    gauge_l1_rel = gauge_l1 / st0["sum"] if st0["sum"] > 1e-30 else 0.0
    union = len(st0["top_k"] | st1["top_k"])
    jacc = len(st0["top_k"] & st1["top_k"]) / union if union else 1.0
    dn_g = _delta_neuron_norms(*delta_factors["gate_proj"])
    dn_u = _delta_neuron_norms(*delta_factors["up_proj"])
    dn_d = _delta_neuron_norms(delta_factors["down_proj"][1], delta_factors["down_proj"][0])
    tri_pure = float(np.sum(dn_g * dn_u * dn_d))
    l3_prod = float((np.sum(dn_g ** 3) * np.sum(dn_u ** 3) * np.sum(dn_d ** 3)) ** (1.0 / 3.0))
    sdw0, sdw1 = ref_state["sdw"], new_state["sdw"]
    d_if = sdw1["initial_f_theta"] - sdw0["initial_f_theta"]
    return {
        "frob_delta_mlp": frob_mlp, "rel_frob_delta_mlp": rel_frob_mlp,
        "spectral_delta_mlp": max(specs.values()), "spectral_delta_mlp_sum": sum(specs.values()),
        "frob_delta_gate": frobs["gate_proj"], "frob_delta_up": frobs["up_proj"], "frob_delta_down": frobs["down_proj"],
        "delta_mlp_gauge_l1": gauge_l1, "delta_mlp_gauge_l1_rel": gauge_l1_rel,
        "delta_mlp_gauge_signed_sum": float(np.sum(dg_vec)), "mlp_gauge_top64_jaccard": jacc,
        "delta_mlp_gauge_top64_jaccard": 1.0 - jacc, "delta_mlp_gauge_gini": st1["gini"] - st0["gini"],
        "delta_mlp_gauge_erank": st1["erank"] - st0["erank"],
        "delta_tri_neuron_align": tri_pure / l3_prod if l3_prod > 1e-30 else 0.0,
        "delta_tri_pure": tri_pure, "delta_tri_over_incoherent": gauge_l1_rel / incoh_rel if incoh_rel > 1e-30 else 0.0,
        "delta_initial_f_theta": d_if, "abs_delta_initial_f_theta": abs(d_if),
        "delta_f_theta": sdw1["f_theta"] - sdw0["f_theta"],
        "delta_gate_up_align": sdw1["gate_up_align"] - sdw0["gate_up_align"],
        "delta_trilinear_align_mean": sdw1["trilinear_align_mean"] - sdw0["trilinear_align_mean"],
        "delta_core_frob_rel": (sdw1["core_frob"] - sdw0["core_frob"]) / sdw0["core_frob"] if sdw0["core_frob"] > 1e-30 else 0.0,
    }


def _bilinear_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.linalg.qr(a.T, mode="r") @ np.linalg.qr(b.T, mode="r").T))


def prepare_attn_base(
    w_q: np.ndarray, w_k: np.ndarray, w_v: np.ndarray, w_o: np.ndarray, *, n_heads: int, n_kv_heads: int
) -> dict:
    """Precompute base attention per-head OV/QK operator norms once per layer."""
    wq, wk, wv, wo = (np.asarray(x, dtype=np.float64) for x in (w_q, w_k, w_v, w_o))
    d_model, d_h = wq.shape[1], wq.shape[0] // n_heads
    if n_heads % n_kv_heads or wk.shape != (n_kv_heads * d_h, d_model) or wo.shape != (d_model, n_heads * d_h):
        raise ValueError("Incompatible attention projection shapes")
    gs = n_heads // n_kv_heads
    ov_h = [_bilinear_norm(wo[:, h * d_h:(h + 1) * d_h].T, wv[(h // gs) * d_h:(h // gs + 1) * d_h]) for h in range(n_heads)]
    qk_h = [_bilinear_norm(wq[h * d_h:(h + 1) * d_h], wk[(h // gs) * d_h:(h // gs + 1) * d_h]) for h in range(n_heads)]
    raw = {p: float(np.linalg.norm(w)) for p, w in zip(ATTN_PROJS, (wq, wk, wv, wo))}
    return {
        "wq": wq, "wk": wk, "wv": wv, "wo": wo, "n_heads": int(n_heads), "n_kv_heads": int(n_kv_heads), "head_dim": d_h,
        "raw_frob_tot": math.sqrt(sum(v * v for v in raw.values())),
        "ov_head_frob": ov_h, "ov_frob": math.sqrt(sum(v * v for v in ov_h)),
        "qk_head_frob": qk_h, "qk_frob": math.sqrt(sum(v * v for v in qk_h)),
    }


def factored_bilinear_diff_norms(
    a_base: np.ndarray, b_base: np.ndarray, l_da: np.ndarray, r_da: np.ndarray, l_db: np.ndarray, r_db: np.ndarray,
    *, ref_a: tuple[np.ndarray, np.ndarray] | None = None, ref_b: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float]:
    """Exact ||(A0+ΔA).T (B0+ΔB) - A0.T B0||_{F,2} where A0=A_base+ref_a, B0=B_base+ref_b."""
    a0_ldb = a_base.T @ l_db + (ref_a[1] @ (ref_a[0].T @ l_db) if ref_a is not None else 0.0)
    b0_lda = b_base.T @ l_da + (ref_b[1] @ (ref_b[0].T @ l_da) if ref_b is not None else 0.0)
    return lowrank_norms(np.hstack([a0_ldb, r_da]), np.hstack([r_db, b0_lda + r_db @ (l_db.T @ l_da)]))


def diff_attn_layer(
    base: dict, delta_factors: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *, ref_factors: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Compute exact attention 2D Frobenius/spectral baselines and factored OV/QK operator shifts."""
    frobs, specs = {}, {}
    for p in ATTN_PROJS:
        frobs[p], specs[p] = lowrank_norms(*delta_factors[p])
    frob_attn = math.sqrt(sum(v * v for v in frobs.values()))
    rel_attn = frob_attn / base["raw_frob_tot"] if base["raw_frob_tot"] > 1e-30 else 0.0
    h_cnt, gs, d_h = base["n_heads"], base["n_heads"] // base["n_kv_heads"], base["head_dim"]
    ov_f, ov_s, ov_rh, qk_f, qk_s, qk_rh = [], [], [], [], [], []
    (lq, rq), (lk, rk), (lv, rv), (lo, ro) = (delta_factors[p] for p in ATTN_PROJS)
    for h in range(h_cnt):
        hs, he, gs0, ge0 = h * d_h, (h + 1) * d_h, (h // gs) * d_h, (h // gs + 1) * d_h
        ref_o = (ref_factors["o_proj"][1][hs:he], ref_factors["o_proj"][0]) if ref_factors else None
        ref_v = (ref_factors["v_proj"][0][gs0:ge0], ref_factors["v_proj"][1]) if ref_factors else None
        ref_q = (ref_factors["q_proj"][0][hs:he], ref_factors["q_proj"][1]) if ref_factors else None
        ref_k = (ref_factors["k_proj"][0][gs0:ge0], ref_factors["k_proj"][1]) if ref_factors else None
        fo, so = factored_bilinear_diff_norms(base["wo"][:, hs:he].T, base["wv"][gs0:ge0], ro[hs:he], lo, lv[gs0:ge0], rv, ref_a=ref_o, ref_b=ref_v)
        fq, sq = factored_bilinear_diff_norms(base["wq"][hs:he], base["wk"][gs0:ge0], lq[hs:he], rq, lk[gs0:ge0], rk, ref_a=ref_q, ref_b=ref_k)
        ov_f.append(fo); ov_s.append(so); qk_f.append(fq); qk_s.append(sq)
        ov_rh.append(fo / base["ov_head_frob"][h] if base["ov_head_frob"][h] > 1e-30 else 0.0)
        qk_rh.append(fq / base["qk_head_frob"][h] if base["qk_head_frob"][h] > 1e-30 else 0.0)
    ov_frob, qk_frob = math.sqrt(sum(v * v for v in ov_f)), math.sqrt(sum(v * v for v in qk_f))
    ov_rel = ov_frob / base["ov_frob"] if base["ov_frob"] > 1e-30 else 0.0
    qk_rel = qk_frob / base["qk_frob"] if base["qk_frob"] > 1e-30 else 0.0
    return {
        "frob_delta_attn": frob_attn, "rel_frob_delta_attn": rel_attn, "spectral_delta_attn": max(specs.values()),
        "ov_frob_shift": ov_frob, "ov_rel_shift": ov_rel, "ov_spectral_shift": max(ov_s), "ov_max_head_rel_shift": max(ov_rh),
        "qk_frob_shift": qk_frob, "qk_rel_shift": qk_rel, "qk_spectral_shift": max(qk_s), "qk_max_head_rel_shift": max(qk_rh),
        "ov_shift_over_attn_frob": ov_rel / rel_attn if rel_attn > 1e-30 else 0.0,
        "qk_shift_over_attn_frob": qk_rel / rel_attn if rel_attn > 1e-30 else 0.0,
    }


def _avg_ranks(v: np.ndarray) -> np.ndarray:
    return (v[:, None] > v[None, :]).sum(axis=1) + 0.5 * (v[:, None] == v[None, :]).sum(axis=1)


def pearson_r(x: Sequence[float], y: Sequence[float]) -> float | None:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return float(np.corrcoef(a, b)[0, 1]) if (a.size >= 2 and a.size == b.size and np.std(a) > 1e-15 and np.std(b) > 1e-15) else None


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float | None:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return pearson_r(_avg_ranks(a), _avg_ranks(b)) if (a.size >= 2 and a.size == b.size) else None


def within_group_correlations(x: Sequence[float], y: Sequence[float], groups: Sequence[str]) -> dict:
    """Arm-demeaned (fixed-effects) Pearson/Spearman plus per-group correlations."""
    a, b, g_arr = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(groups)
    a_dm, b_dm, per_group = a.copy(), b.copy(), {}
    for g in sorted(set(groups)):
        mask = g_arr == g
        a_dm[mask] -= float(np.mean(a[mask])); b_dm[mask] -= float(np.mean(b[mask]))
        per_group[str(g)] = {"pearson": pearson_r(a[mask], b[mask]), "spearman": spearman_rho(a[mask], b[mask])}
    sp_vals = [v["spearman"] for v in per_group.values() if v["spearman"] is not None]
    return {"within_pearson": pearson_r(a_dm, b_dm), "within_spearman": spearman_rho(a_dm, b_dm),
            "mean_group_spearman": float(np.mean(sp_vals)) if sp_vals else None, "per_group": per_group}


def binary_auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    pos, neg = s[y == 1], s[y == 0]
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (pos.size * neg.size)) if (pos.size and neg.size) else None


def adjudicate_metrics(
    rows: Sequence[Mapping], metric_names: Sequence[str], target_key: str,
    *, group_key: str = "arm", baselines: Sequence[str] = ("frob_delta_mlp", "rel_frob_delta_mlp"),
) -> dict:
    """Rank metrics vs target on overall & within-group Spearman/Pearson vs Frobenius baselines."""
    y, groups = [float(r[target_key]) for r in rows], [str(r[group_key]) for r in rows]
    scored = []
    for m in metric_names:
        x = [float(r[m]) for r in rows]
        wg = within_group_correlations(x, y, groups)
        scored.append({"metric": m, "is_baseline": m in baselines, "pearson": pearson_r(x, y),
                       "spearman": spearman_rho(x, y), "within_pearson": wg["within_pearson"],
                       "within_spearman": wg["within_spearman"], "mean_group_spearman": wg["mean_group_spearman"]})
    base_rows = [r for r in scored if r["is_baseline"]]
    best_all = max((abs(r["spearman"]) for r in base_rows if r["spearman"] is not None), default=0.0)
    best_win = max((abs(r["within_spearman"]) for r in base_rows if r["within_spearman"] is not None), default=0.0)
    for r in scored:
        r["beats_frob_overall"] = (abs(r["spearman"]) > best_all) if r["spearman"] is not None else False
        r["beats_frob_within"] = (abs(r["within_spearman"]) > best_win) if r["within_spearman"] is not None else False
    scored.sort(key=lambda r: (-(abs(r["within_spearman"]) if r["within_spearman"] is not None else -1.0),
                               -(abs(r["spearman"]) if r["spearman"] is not None else -1.0), r["metric"]))
    return {"target": target_key, "n": len(rows), "best_baseline_abs_spearman": best_all,
            "best_baseline_abs_within_spearman": best_win, "ranking": scored}
