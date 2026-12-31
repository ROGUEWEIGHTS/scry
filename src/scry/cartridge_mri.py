# Depends on: __future__, math, typing, numpy, scry.swiglu_tensor.
# Provides: Pure-CPU FP64 gauge-invariant zero-data 3D MRI for SwiGLU Knowledge Cartridges (`canonical_balance_cartridge`, `swiglu_tensor_inner_product`, `analyze_cartridge_anatomy`, `analyze_cartridge_library`, `project_cartridge_onto_basis`, `compute_shared_tucker_capture`).
"""Zero-data FP64 3D weight-geometry MRI for native SwiGLU Knowledge Cartridges & multi-cartridge libraries."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .swiglu_tensor import entropic_scaling_f_theta, project_swiglu_core


def _gini(values: np.ndarray) -> float:
    x = np.sort(np.maximum(np.asarray(values, dtype=np.float64).ravel(), 0.0))
    n = x.size
    total = float(np.sum(x))
    if n == 0 or total <= 1e-30:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x)) / (n * total) - (n + 1.0) / n)


def _spectrum_stats(svals: np.ndarray, shape: tuple[int, int]) -> dict[str, Any]:
    s = np.maximum(np.asarray(svals, dtype=np.float64).ravel(), 0.0)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-30 or s.size == 0:
        return {"frob": 0.0, "erank": 0.0, "r50": 0, "r80": 0, "r90": 0, "r95": 0, "r99": 0, "top1": 0.0, "top8": 0.0, "top32": 0.0, "mp_spikes": 0}
    p = e / tot
    pos = p[p > 1e-18]
    erank = float(math.exp(-float(np.sum(pos * np.log(pos)))))
    cum = np.cumsum(p)
    def _rk(thr: float) -> int:
        return int(np.searchsorted(cum, thr) + 1)
    # Bulk Marchenko-Pastur upper edge estimate from median singular value
    m, n = sorted(int(v) for v in shape)
    gamma = m / max(float(n), 1.0)
    med_e = float(np.median(e))
    mp_edge = med_e * ((1.0 + math.sqrt(gamma)) ** 2) / max(1e-12, (1.0 - 0.25 * gamma))
    mp_spikes = int(np.sum(e > 1.5 * mp_edge)) if med_e > 1e-30 else int(np.sum(p > 1e-4))
    return {
        "frob": round(math.sqrt(tot), 6), "erank": round(erank, 2),
        "r50": _rk(0.50), "r80": _rk(0.80), "r90": _rk(0.90), "r95": _rk(0.95), "r99": _rk(0.99),
        "top1": round(float(cum[0]), 4), "top8": round(float(cum[min(7, cum.size - 1)]), 4),
        "top32": round(float(cum[min(31, cum.size - 1)]), 4), "mp_spikes": mp_spikes,
    }


def canonical_balance_cartridge(
    w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, *, sort_by_energy: bool = True,
) -> dict[str, Any]:
    """Exact SwiGLU gauge balancing (u_j *= s_j, d_j /= s_j) + neuron energy E_j = ||g_j|| ||u_j|| ||d_j||."""
    wg, wu, wd = (np.asarray(x, dtype=np.float64) for x in (w_gate, w_up, w_down))
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Incompatible shapes: gate={wg.shape}, up={wu.shape}, down={wd.shape}")
    if not (np.all(np.isfinite(wg)) and np.all(np.isfinite(wu)) and np.all(np.isfinite(wd))):
        raise ValueError("Non-finite values in SwiGLU weights")
    g_n, u_n, d_n = np.linalg.norm(wg, axis=1), np.linalg.norm(wu, axis=1), np.linalg.norm(wd, axis=0)
    # Scale-invariant active check: preserves extreme exact gauges (u -> a*u, d -> d/a)
    prod_ud = u_n * d_n
    active = (g_n > 0.0) & (u_n > 0.0) & (d_n > 0.0) & np.isfinite(prod_ud) & ((g_n * prod_ud) > 1e-300)
    scale = np.ones_like(u_n)
    scale[active] = np.sqrt(d_n[active] / u_n[active])
    wg_b, wu_b, wd_b = wg.copy(), np.zeros_like(wu), np.zeros_like(wd)
    if np.any(active):
        wu_b[active], wd_b[:, active] = wu[active] * scale[active, None], wd[:, active] / scale[None, active]
    if not np.all(active):
        wg_b[~active, :] = 0.0
    energy, raw_du_ratio = np.where(active, g_n * prod_ud, 0.0), np.where(active, d_n / np.maximum(u_n, 1e-300), 0.0)
    if sort_by_energy:
        order = np.argsort(-energy, kind="mergesort")
        wg_b, wu_b, wd_b = wg_b[order], wu_b[order], wd_b[:, order]
        energy, raw_du_ratio, active = energy[order], raw_du_ratio[order], active[order]
    else:
        order = np.arange(wg.shape[0], dtype=np.int64)
    return {"w_gate": wg_b, "w_up": wu_b, "w_down": wd_b, "energy": energy, "raw_du_ratio": raw_du_ratio, "active": active, "order": order}


def swiglu_tensor_inner_product(
    cart_a: tuple[np.ndarray, np.ndarray, np.ndarray], cart_b: tuple[np.ndarray, np.ndarray, np.ndarray],
    *, symmetric: bool = True, block_size: int = 1024,
) -> float:
    """Exact (P, D, O(D))-invariant 3-tensor inner product <T_A, T_B> via blocked O(block_size^2) Hadamard sum."""
    ga, ua, da = (np.asarray(x, dtype=np.float64) for x in cart_a)
    gb, ub, db = (np.asarray(x, dtype=np.float64) for x in cart_b)
    ma, mb, bs, acc = int(ga.shape[0]), int(gb.shape[0]), max(64, int(block_size)), 0.0
    for i0 in range(0, ma, bs):
        i1 = min(i0 + bs, ma)
        gai, uai, dai = ga[i0:i1], ua[i0:i1], da[:, i0:i1]
        for j0 in range(0, mb, bs):
            j1 = min(j0 + bs, mb)
            gbj, ubj, dbj = gb[j0:j1], ub[j0:j1], db[:, j0:j1]
            dd, gg, uu = dai.T @ dbj, gai @ gbj.T, uai @ ubj.T
            acc += float(np.sum(gg * uu * dd)) if not symmetric else float(0.5 * np.sum((gg * uu + (gai @ ubj.T) * (uai @ gbj.T)) * dd))
    return acc


def _scale_cart(
    cart: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float] | None:
    g, u, d = (np.asarray(x, dtype=np.float64) for x in cart)
    if not (g.size and u.size and d.size and np.all(np.isfinite(g)) and np.all(np.isfinite(u)) and np.all(np.isfinite(d))):
        return None
    gm, um, dm = np.max(np.abs(g), axis=1), np.max(np.abs(u), axis=1), np.max(np.abs(d), axis=0)
    ok = (gm > 0.0) & (um > 0.0) & (dm > 0.0)
    if not np.any(ok):
        return None
    _, eg = np.frexp(np.where(ok, gm, 1.0))
    _, eu = np.frexp(np.where(ok, um, 1.0))
    _, ed = np.frexp(np.where(ok, dm, 1.0))
    etot = eg.astype(np.int64) + eu.astype(np.int64) + ed.astype(np.int64)
    rel = etot - int(np.max(etot[ok]))
    tgt = rel // 3
    sg, su, sd = np.where(ok, tgt - eg, 0), np.where(ok, tgt - eu, 0), np.where(ok, rel - 2 * tgt - ed, 0)
    g = np.ldexp(np.where(ok[:, None], g, 0.0), sg[:, None])
    u = np.ldexp(np.where(ok[:, None], u, 0.0), su[:, None])
    d = np.ldexp(np.where(ok[None, :], d, 0.0), sd[None, :])
    e_l1 = float(np.sum(np.linalg.norm(g, axis=1) * np.linalg.norm(u, axis=1) * np.linalg.norm(d, axis=0)))
    return (g, u, d), e_l1 * e_l1


def swiglu_tensor_cosine(
    cart_a: tuple[np.ndarray, np.ndarray, np.ndarray], cart_b: tuple[np.ndarray, np.ndarray, np.ndarray], *, symmetric: bool = True,
) -> float:
    """Exact gauge-invariant 3-tensor cosine between two SwiGLU cartridges in [-1, 1]."""
    res_a, res_b = _scale_cart(cart_a), _scale_cart(cart_b)
    if res_a is None or res_b is None:
        return 0.0
    (sa, ea_sq), (sb, eb_sq) = res_a, res_b
    na, nb = swiglu_tensor_inner_product(sa, sa, symmetric=symmetric), swiglu_tensor_inner_product(sb, sb, symmetric=symmetric)
    if na <= max(1e-300, 1e-11 * ea_sq) or nb <= max(1e-300, 1e-11 * eb_sq) or not (math.isfinite(na) and math.isfinite(nb)):
        return 0.0
    denom = math.sqrt(na) * math.sqrt(nb)
    return 0.0 if (denom <= 0.0 or not math.isfinite(denom)) else float(np.clip(swiglu_tensor_inner_product(sa, sb, symmetric=symmetric) / denom, -1.0, 1.0))


def _weighted_gram_cos(m1: np.ndarray, m2: np.ndarray) -> float:
    """Exact Frobenius cosine between M1^T M1 and M2^T M2 using the smaller Gram orientation."""
    a, b = np.asarray(m1, dtype=np.float64), np.asarray(m2, dtype=np.float64)
    sa, sb = (float(np.max(np.abs(a))) if a.size else 0.0), (float(np.max(np.abs(b))) if b.size else 0.0)
    if sa <= 0.0 or sb <= 0.0 or not (math.isfinite(sa) and math.isfinite(sb)):
        return 0.0
    a, b = np.ldexp(a, 1 - math.frexp(sa)[1]), np.ldexp(b, 1 - math.frexp(sb)[1])
    if max(a.shape[0], b.shape[0]) <= a.shape[1]:
        c11, c22 = float(np.sum((a @ a.T) ** 2)), float(np.sum((b @ b.T) ** 2))
        c12 = float(np.sum((a @ b.T) ** 2)) if (c11 > 1e-300 and c22 > 1e-300) else 0.0
    else:
        ga, gb = a.T @ a, b.T @ b
        c11, c22 = float(np.sum(ga * ga)), float(np.sum(gb * gb))
        c12 = float(np.sum(ga * gb)) if (c11 > 1e-300 and c22 > 1e-300) else 0.0
    return 0.0 if (c11 <= 1e-300 or c22 <= 1e-300) else float(np.clip(c12 / (math.sqrt(c11) * math.sqrt(c22)), 0.0, 1.0))


def analyze_cartridge_anatomy(
    w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray,
    *, router_w: np.ndarray | None = None, router_b: np.ndarray | None = None,
    write_s0_s2: np.ndarray | None = None, core_rank: int = 24,
) -> dict[str, Any]:
    """Deep zero-data FP64 anatomy of one SwiGLU Knowledge Cartridge."""
    bal = canonical_balance_cartridge(w_gate, w_up, w_down, sort_by_energy=True)
    wg, wu, wd, e = bal["w_gate"], bal["w_up"], bal["w_down"], bal["energy"]
    e2, d_ff, d_model = e * e, int(wg.shape[0]), int(wg.shape[1])
    tot_e2 = float(np.sum(e2))

    if tot_e2 > 1e-30:
        pe = e2 / tot_e2
        pos = pe[pe > 1e-18]
        n_eff = float(math.exp(-float(np.sum(pos * np.log(pos)))))
        cum_e = np.cumsum(pe)
        n_counts = {f"n{k}": int(np.searchsorted(cum_e, k / 100.0) + 1) for k in (50, 80, 90, 95, 99)}
        dead_frac, max_over_med = float(np.mean(e < 0.01 * float(e[0]))), float(e[0] / max(float(np.median(e)), 1e-18))
    else:
        n_eff, n_counts, dead_frac, max_over_med = 0.0, {f"n{k}": 0 for k in (50, 80, 90, 95, 99)}, 1.0, 0.0

    sg, su, sd = np.linalg.svd(wg, compute_uv=False), np.linalg.svd(wu, compute_uv=False), np.linalg.svd(wd, compute_uv=False)
    gu_stack = np.vstack([wg, wu])
    sgu = np.linalg.svd(gu_stack, compute_uv=False)
    gn, un = np.linalg.norm(wg, axis=1), np.linalg.norm(wu, axis=1)
    gu_cos_row = np.where((gn > 1e-18) & (un > 1e-18), np.sum(wg * wu, axis=1) / np.maximum(gn * un, 1e-30), 0.0)
    w_norm = e2 / max(tot_e2, 1e-30)
    gu_abs_cos_w, gu_signed_cos_w = float(np.sum(w_norm * np.abs(gu_cos_row))), float(np.sum(w_norm * gu_cos_row))

    core_info = project_swiglu_core(wg, wu, wd, core_rank=min(core_rank, d_ff, d_model), canonical_balance=False)
    t_norm_sq = max(0.0, swiglu_tensor_inner_product((wg, wu, wd), (wg, wu, wd), symmetric=False))
    t_sym_sq = max(0.0, swiglu_tensor_inner_product((wg, wu, wd), (wg, wu, wd), symmetric=True))
    e_l1_sq = float(np.sum(e)) ** 2
    t_tol = max(1e-300, 1e-11 * e_l1_sq)
    t_active = t_norm_sq > t_tol
    sdw = entropic_scaling_f_theta(core_info["core"], max_iter=120)
    prune_ret = {str(k): round(float(np.sum(e2[: min(k, d_ff)]) / max(tot_e2, 1e-30)), 5) for k in (8, 16, 32, 64, 128, 256, 384) if k <= d_ff}
    act_ratios = bal["raw_du_ratio"][bal["active"]]
    out: dict[str, Any] = {
        "shape": [d_ff, d_model],
        "neuron_energy": {"gini": round(_gini(e), 4), "n_eff": round(n_eff, 2), **n_counts, "dead_frac_1pct": round(dead_frac, 4),
                          "max_over_med": round(max_over_med, 2), "raw_du_ratio_med": round(float(np.median(act_ratios)), 4) if act_ratios.size else 0.0, "prune_e2_retention": prune_ret},
        "spectra": {"gate": _spectrum_stats(sg, wg.shape), "up_bal": _spectrum_stats(su, wu.shape), "down_bal": _spectrum_stats(sd, wd.shape), "read_gu": _spectrum_stats(sgu, gu_stack.shape)},
        "coupling": {"neuron_gu_abs_cos_w": round(gu_abs_cos_w, 4), "neuron_gu_signed_cos_w": round(gu_signed_cos_w, 4),
                     "gram_cos_gu": round(_weighted_gram_cos(wg, wu), 4), "gram_cos_gd": round(_weighted_gram_cos(wg, wd.T), 4),
                     "gram_cos_ud": round(_weighted_gram_cos(wu, wd.T), 4), "sym_over_asym_tensor": (round(t_sym_sq / t_norm_sq, 4) if t_active else 0.0)},
        "tensor_3d": {"full_frob": (round(math.sqrt(t_norm_sq), 6) if t_active else 0.0), "core_rank": core_info["core_rank"],
                      "core_capture_frac": (round(min(1.0, (core_info["core_frob"] ** 2) / t_norm_sq), 4) if t_active else 0.0), "sdw_f_theta": round(float(sdw["f_theta"]), 4)},
    }
    if router_w is not None:
        rw = np.asarray(router_w, dtype=np.float64).reshape(1, -1)
        if not np.all(np.isfinite(rw)):
            raise ValueError("Non-finite values in router_w")
        rb_val = None
        if router_b is not None:
            rb_arr = np.asarray(router_b, dtype=np.float64).ravel()
            if rb_arr.size > 0:
                if not np.all(np.isfinite(rb_arr)):
                    raise ValueError("Non-finite values in router_b")
                rb_val = round(float(rb_arr[0]), 5)
        out["router"] = {
            "norm": round(float(np.linalg.norm(rw)), 5),
            "bias": rb_val,
            "gram_cos_gate": round(_weighted_gram_cos(rw, wg), 4),
            "gram_cos_up": round(_weighted_gram_cos(rw, wu), 4),
            "gram_cos_down": round(_weighted_gram_cos(rw, wd.T), 4),
        }
    if write_s0_s2 is not None:
        ws_arr = np.asarray(write_s0_s2, dtype=np.float64).ravel()
        if not np.all(np.isfinite(ws_arr)):
            raise ValueError("Non-finite values in write_s0_s2")
        out["write_s0_s2"] = [round(float(v), 5) for v in ws_arr]
    return out


def project_cartridge_onto_basis(
    mat_rows: np.ndarray,
    basis_cols: np.ndarray,
) -> float:
    """Fraction of squared Frobenius energy of rows of `mat_rows` (N, D) lying inside orthonormal columns `basis_cols` (D, R)."""
    m = np.asarray(mat_rows, dtype=np.float64)
    q = np.asarray(basis_cols, dtype=np.float64)
    tot = float(np.sum(m * m))
    if tot <= 1e-30:
        return 0.0
    proj = m @ q
    return float(np.clip(float(np.sum(proj * proj)) / tot, 0.0, 1.0))


def compute_shared_tucker_capture(
    matrices: Mapping[str, np.ndarray],
    ranks: Sequence[int] = (16, 32, 64, 128, 256, 384, 512),
) -> dict[str, Any]:
    """Measure global shared-basis energy capture + leave-one-out transfer across M cartridges."""
    names = sorted(matrices.keys())
    if not names:
        return {"n_carts": 0, "ranks": {}, "loo_transfer": {}}
    # Unit-Frobenius normalize each cartridge so shared basis weights every skill equally
    normed = {}
    d_model = None
    for nm in names:
        m = np.asarray(matrices[nm], dtype=np.float64)
        d_model = m.shape[1]
        fn = float(np.linalg.norm(m))
        normed[nm] = m / max(fn, 1e-30)

    # Global covariance G = sum_i M_i^T M_i
    cov_per = {nm: normed[nm].T @ normed[nm] for nm in names}
    cov_all = sum(cov_per.values())
    evals, evecs = np.linalg.eigh(0.5 * (cov_all + cov_all.T))
    order = np.argsort(-evals)
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    valid_ranks = [int(r) for r in ranks if int(r) <= int(d_model)]

    rank_summary: dict[str, Any] = {}
    for r in valid_ranks:
        q = evecs[:, :r]
        caps = {nm: round(project_cartridge_onto_basis(normed[nm], q), 4) for nm in names}
        vals = list(caps.values())
        rank_summary[str(r)] = {
            "mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4), "per_cart": caps,
        }

    # Leave-one-out basis transfer: does an UNSEEN cartridge live in the other M-1 cartridges' subspace?
    loo: dict[str, dict[str, float]] = {str(r): {} for r in valid_ranks}
    if len(names) >= 2:
        for nm in names:
            cov_loo = cov_all - cov_per[nm]
            ev_l, ec_l = np.linalg.eigh(0.5 * (cov_loo + cov_loo.T))
            ord_l = np.argsort(-ev_l)
            ec_l = ec_l[:, ord_l]
            for r in valid_ranks:
                loo[str(r)][nm] = round(project_cartridge_onto_basis(normed[nm], ec_l[:, :r]), 4)

    loo_agg = {
        rk: {"mean": round(float(np.mean(list(d.values()))), 4), "min": round(float(np.min(list(d.values()))), 4)}
        for rk, d in loo.items()
        if d
    }
    total_rows = sum(int(normed[nm].shape[0]) for nm in names)
    return {
        "n_carts": len(names),
        "global_spectrum": _spectrum_stats(np.sqrt(evals), (total_rows, int(d_model))),
        "shared_capture": rank_summary, "loo_transfer": loo_agg,
    }


def analyze_cartridge_library(
    cartridges: Mapping[str, Mapping[str, np.ndarray]],
    *,
    host_bases: Mapping[str, np.ndarray] | None = None,
    ranks: Sequence[int] = (16, 32, 64, 128, 256, 384, 512),
    core_rank: int = 24,
    precomputed_anatomy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Full zero-data multi-cartridge library MRI: shared Tucker bases, pairwise 3D cosines, Regulator & host alignment."""
    names = sorted(cartridges.keys())
    balanced: dict[str, dict[str, Any]] = {}
    per_cart: dict[str, Any] = {}
    read_mats, write_mats, gate_mats, up_mats = {}, {}, {}, {}
    active_read: list[int] = []
    active_write: list[int] = []
    active_tensor: list[int] = []
    dead_names: list[str] = []

    for idx, nm in enumerate(names):
        c = cartridges[nm]
        wg, wu, wd = c["gate_proj.weight"], c["up_proj.weight"], c["down_proj.weight"]
        rw, rb, ws = c.get("router.weight"), c.get("router.bias"), c.get("write_s0_s2")
        bal = canonical_balance_cartridge(wg, wu, wd, sort_by_energy=True)
        balanced[nm] = bal
        if precomputed_anatomy is not None and nm in precomputed_anatomy:
            per_cart[nm] = precomputed_anatomy[nm]
        else:
            per_cart[nm] = analyze_cartridge_anatomy(wg, wu, wd, router_w=rw, router_b=rb, write_s0_s2=ws, core_rank=core_rank)
        gate_mats[nm], up_mats[nm] = bal["w_gate"], bal["w_up"]
        read_mats[nm], write_mats[nm] = np.vstack([bal["w_gate"], bal["w_up"]]), bal["w_down"].T
        e_l1_sq = float(np.sum(bal["energy"])) ** 2
        t_sym_self = swiglu_tensor_inner_product((bal["w_gate"], bal["w_up"], bal["w_down"]), (bal["w_gate"], bal["w_up"], bal["w_down"]), symmetric=True)
        r_ok = float(np.linalg.norm(read_mats[nm])) > 0.0
        w_ok = float(np.linalg.norm(write_mats[nm])) > 0.0
        t_ok = t_sym_self > max(1e-300, 1e-11 * e_l1_sq)
        if r_ok: active_read.append(idx)
        if w_ok: active_write.append(idx)
        if t_ok: active_tensor.append(idx)
        if not t_ok: dead_names.append(nm)

    n = len(names)
    gram_read = np.zeros((n, n), dtype=np.float64)
    gram_write = np.zeros((n, n), dtype=np.float64)
    tensor_sym = np.zeros((n, n), dtype=np.float64)
    router_cos = np.eye(n, dtype=np.float64)
    for idx in active_read: gram_read[idx, idx] = 1.0
    for idx in active_write: gram_write[idx, idx] = 1.0
    for idx in active_tensor: tensor_sym[idx, idx] = 1.0

    for i in range(n):
        ni, bi, ri = names[i], balanced[names[i]], cartridges[names[i]].get("router.weight")
        ci = (bi["w_gate"], bi["w_up"], bi["w_down"])
        for j in range(i + 1, n):
            nj, bj, rj = names[j], balanced[names[j]], cartridges[names[j]].get("router.weight")
            cj = (bj["w_gate"], bj["w_up"], bj["w_down"])
            gram_read[i, j] = gram_read[j, i] = _weighted_gram_cos(read_mats[ni], read_mats[nj])
            gram_write[i, j] = gram_write[j, i] = _weighted_gram_cos(write_mats[ni], write_mats[nj])
            if i in active_tensor and j in active_tensor:
                tensor_sym[i, j] = tensor_sym[j, i] = swiglu_tensor_cosine(ci, cj, symmetric=True)
            if ri is not None and rj is not None:
                a, b = np.asarray(ri, dtype=np.float64).ravel(), np.asarray(rj, dtype=np.float64).ravel()
                router_cos[i, j] = router_cos[j, i] = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))

    def _reg(mat: np.ndarray, idxs: list[int]) -> float | None:
        if not idxs: return None
        sub = mat[np.ix_(idxs, idxs)]
        ev = np.maximum(np.linalg.eigvalsh(0.5 * (sub + sub.T)), 1e-18)
        return round(float(math.exp(float(np.mean(np.log(ev))))), 5)

    host_align: dict[str, dict[str, dict[str, float]]] = {}
    if host_bases:
        for bname, basis in host_bases.items():
            q = np.asarray(basis, dtype=np.float64)
            host_align[bname] = {
                nm: {"read": round(project_cartridge_onto_basis(read_mats[nm], q), 4), "write": round(project_cartridge_onto_basis(write_mats[nm], q), 4),
                     "gate": round(project_cartridge_onto_basis(gate_mats[nm], q), 4), "up": round(project_cartridge_onto_basis(up_mats[nm], q), 4)}
                for nm in names
            }

    return {
        "names": names, "dead_cartridges": dead_names, "per_cart": per_cart,
        "shared_tucker": {
            "read_gu": compute_shared_tucker_capture(read_mats, ranks=ranks), "write_down": compute_shared_tucker_capture(write_mats, ranks=ranks),
            "gate": compute_shared_tucker_capture(gate_mats, ranks=ranks), "up_bal": compute_shared_tucker_capture(up_mats, ranks=ranks),
        },
        "pairwise": {
            "gram_read": np.round(gram_read, 4).tolist(), "gram_write": np.round(gram_write, 4).tolist(),
            "tensor_3d_sym_cos": np.round(tensor_sym, 4).tolist(), "router_cos": np.round(router_cos, 4).tolist(),
        },
        "regulators": {"read_regulator": _reg(gram_read, active_read), "write_regulator": _reg(gram_write, active_write), "tensor_3d_regulator": _reg(tensor_sym, active_tensor)},
        "host_alignment": host_align,
    }
