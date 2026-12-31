# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 zero-data differential MRI (`matrix_diff_spectrum`, `head_operator_diff`, `swiglu_diff_summary`, `token_subspace_diff`, `summarize_checkpoint_diff`) and reversible subspace surgery operators (`projected_rollback_np`, `lowrank_rollback_np`, `random_subspace_rollback_np`, `so2_angle_shift_wchan`).
"""Zero-data differential weight-geometry MRI and reversible subspace surgery operators."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _gini(x: np.ndarray) -> float:
    v = np.sort(np.abs(np.asarray(x, dtype=np.float64)).ravel())
    s = float(v.sum())
    if v.size == 0 or s <= 1e-18:
        return 0.0
    idx = np.arange(1, v.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v)) / (v.size * s) - (v.size + 1.0) / v.size)


def _exact_svdvals_fast(dw: np.ndarray) -> np.ndarray:
    """Exact singular values in FP64 (direct SVD on small/medium shapes to avoid Gram squaring noise)."""
    m, n = dw.shape
    if min(m, n) <= 256:
        return np.linalg.svd(dw, compute_uv=False)
    gram = (dw @ dw.T) if m <= n else (dw.T @ dw)
    gram = 0.5 * (gram + gram.T)
    ev = np.linalg.eigvalsh(gram)
    ev = np.maximum(ev[::-1], 0.0)
    sv = np.sqrt(ev)
    if sv.size and sv[0] > 0.0:
        sv = np.where(sv > 1e-7 * sv[0], sv, 0.0)
    return sv


def matrix_diff_spectrum(w_a: np.ndarray, w_b: np.ndarray) -> dict[str, Any]:
    """Compute exact FP64 Frobenius drift, cosine, effective rank, and MP spike estimator of `W_b - W_a`."""
    a = np.asarray(w_a, dtype=np.float64)
    b = np.asarray(w_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite values in compared weights")
    dw = b - a
    frob_a = float(np.linalg.norm(a))
    frob_b = float(np.linalg.norm(b))
    frob_dw = float(np.linalg.norm(dw))
    rel_dw = (frob_dw / frob_a) if frob_a > 0.0 else (0.0 if frob_dw == 0.0 else float("inf"))
    cos_ab = float(np.sum((a / frob_a) * (b / frob_b))) if (frob_a > 0.0 and frob_b > 0.0) else (1.0 if frob_dw == 0.0 else 0.0)
    out: dict[str, Any] = {
        "shape": [int(s) for s in a.shape],
        "frob_a": round(frob_a, 6), "frob_b": round(frob_b, 6), "frob_dw": round(frob_dw, 6),
        "rel_dw": round(rel_dw, 6) if math.isfinite(rel_dw) else None, "cos_ab": round(cos_ab, 6),
        "smax": 0.0, "s_ratio_12": None, "erank": 0.0, "erank_frac": 0.0,
        "top1_e": 0.0, "top4_e": 0.0, "top16_e": 0.0, "top64_e": 0.0, "mp_spikes": 0, "top_sv": [],
    }
    if dw.ndim != 2 or min(dw.shape) < 1 or frob_dw == 0.0:
        return out
    if min(dw.shape) == 1:
        out.update({"smax": round(frob_dw, 6), "erank": 1.0, "erank_frac": 1.0, "top1_e": 1.0, "top4_e": 1.0, "top16_e": 1.0, "top64_e": 1.0, "mp_spikes": 1, "top_sv": [round(frob_dw, 5)]})
        return out
    # Normalize before SVD so tiny nonzero matrices (e.g. 1e-18 * I) never underflow squared singular values (P1-R4)
    sv_u = _exact_svdvals_fast(dw / frob_dw)
    sv = sv_u * frob_dw
    s2 = sv_u * sv_u
    tot = float(np.sum(s2))
    p = s2 / max(tot, 1e-30)
    p_nz = p[p > 1e-24]
    erank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
    m, n = dw.shape
    q = min(m, n) / max(m, n)
    med = float(np.median(sv_u))
    mp_edge = med * (1.0 + math.sqrt(q)) / max(math.sqrt(max(1.0 - 0.5 * q, 0.25)), 1e-6)
    mp_spikes = int(np.sum(sv_u > max(mp_edge, 1e-10 * float(sv_u[0]))))
    out.update({
        "smax": round(float(sv[0]), 6),
        "s_ratio_12": round(float(sv_u[0] / sv_u[1]), 4) if (sv_u.size >= 2 and sv_u[1] > 1e-12 * sv_u[0]) else None,
        "erank": round(erank, 2), "erank_frac": round(erank / min(m, n), 5),
        "top1_e": round(float(np.sum(s2[:1]) / tot), 5), "top4_e": round(float(np.sum(s2[:4]) / tot), 5),
        "top16_e": round(float(np.sum(s2[:16]) / tot), 5), "top64_e": round(float(np.sum(s2[:64]) / tot), 5),
        "mp_spikes": mp_spikes, "top_sv": [round(float(x), 5) for x in sv[:12]],
    })
    return out


def _bilinear_diff_stats(l_a: np.ndarray, r_a: np.ndarray, l_b: np.ndarray, r_b: np.ndarray) -> dict[str, float]:
    """Exact GL(d_h)-gauge-invariant diff of `L_b @ R_b` vs `L_a @ R_a` in `O(d * d_h^2)` time."""
    n2_a = max(float(np.sum((l_a.T @ l_a) * (r_a @ r_a.T))), 0.0)
    n2_b = max(float(np.sum((l_b.T @ l_b) * (r_b @ r_b.T))), 0.0)
    dot_ab = float(np.sum((l_a.T @ l_b) * (r_a @ r_b.T)))
    na, nb, nd = math.sqrt(n2_a), math.sqrt(n2_b), math.sqrt(max(n2_a + n2_b - 2.0 * dot_ab, 0.0))
    nta = float(np.sum(l_a * r_a.T)) / max(na, 1e-12)
    ntb = float(np.sum(l_b * r_b.T)) / max(nb, 1e-12)
    return {
        "frob_a": round(na, 5), "frob_b": round(nb, 5), "frob_diff": round(nd, 5),
        "rel_diff": round(nd / max(na, 1e-12), 6), "cos": round(dot_ab / max(na * nb, 1e-18), 6),
        "norm_trace_a": round(nta, 6), "norm_trace_b": round(ntb, 6), "delta_norm_trace": round(ntb - nta, 6),
    }


def head_operator_diff(
    q_a: np.ndarray, k_a: np.ndarray, v_a: np.ndarray, o_a: np.ndarray,
    q_b: np.ndarray, k_b: np.ndarray, v_b: np.ndarray, o_b: np.ndarray,
    *, n_heads: int, n_kv_heads: int, crossed_gqa: bool = False,
) -> dict[str, Any]:
    """Gauge-invariant per-head `ΔOV` and `ΔQK` drift across a GQA/MHA attention block."""
    qa, ka, va, oa = (np.asarray(x, dtype=np.float64) for x in (q_a, k_a, v_a, o_a))
    qb, kb, vb, ob = (np.asarray(x, dtype=np.float64) for x in (q_b, k_b, v_b, o_b))
    nh, nkv = int(n_heads), int(n_kv_heads)
    if nh < 1 or nkv < 1 or nh % nkv != 0:
        raise ValueError(f"Invalid head counts: n_heads={nh}, n_kv_heads={nkv}")
    if any(a.ndim != 2 or a.shape != b.shape for a, b in ((qa, qb), (ka, kb), (va, vb), (oa, ob))):
        raise ValueError("Attention projections must be 2D and shape-matched between checkpoints")
    d_attn, d_model = qa.shape
    if d_attn % nh != 0 or d_attn < nh:
        raise ValueError(f"n_heads={nh} does not evenly divide q_proj rows {d_attn}")
    dh, n_rep = d_attn // nh, nh // nkv
    if oa.shape != (d_model, d_attn) or ka.shape != (nkv * dh, d_model) or va.shape != (nkv * dh, d_model):
        raise ValueError(f"Incompatible attention shapes: q={qa.shape}, k={ka.shape}, v={va.shape}, o={oa.shape}, nh={nh}, nkv={nkv}")
    ov_rows, qk_rows = [], []
    for h in range(nh):
        gk = h // n_rep
        gv = (h % nkv) if crossed_gqa else gk
        hs, he, ks, ke, vs, ve = h * dh, (h + 1) * dh, gk * dh, (gk + 1) * dh, gv * dh, (gv + 1) * dh
        ov = _bilinear_diff_stats(oa[:, hs:he], va[vs:ve, :], ob[:, hs:he], vb[vs:ve, :])
        qk = _bilinear_diff_stats(qa[hs:he, :].T, ka[ks:ke, :], qb[hs:he, :].T, kb[ks:ke, :])
        ov["head"], qk["head"] = h, h
        ov_rows.append(ov)
        qk_rows.append(qk)
    ov_rels, qk_rels = [r["rel_diff"] for r in ov_rows], [r["rel_diff"] for r in qk_rows]
    return {
        "ov_rel_mean": round(float(np.mean(ov_rels)), 6), "ov_rel_max": round(float(np.max(ov_rels)), 6),
        "ov_max_head": int(np.argmax(ov_rels)),
        "qk_rel_mean": round(float(np.mean(qk_rels)), 6), "qk_rel_max": round(float(np.max(qk_rels)), 6),
        "qk_max_head": int(np.argmax(qk_rels)),
        "ov_heads": ov_rows, "qk_heads": qk_rows,
    }


def swiglu_diff_summary(
    g_a: np.ndarray, u_a: np.ndarray, d_a: np.ndarray,
    g_b: np.ndarray, u_b: np.ndarray, d_b: np.ndarray, *, top_n: int = 16,
) -> dict[str, Any]:
    """Exact nonzero-diagonal-gauge-invariant SwiGLU neuron drift (`g` + rank-1 `d_j u_j^T` composite)."""
    ga, ua, da = (np.asarray(x, dtype=np.float64) for x in (g_a, u_a, d_a))
    gb, ub, db = (np.asarray(x, dtype=np.float64) for x in (g_b, u_b, d_b))
    if ga.ndim != 2 or ga.shape != gb.shape or ua.shape != ga.shape or ub.shape != ga.shape or da.shape != (ga.shape[1], ga.shape[0]) or db.shape != da.shape:
        raise ValueError(f"Incompatible SwiGLU shapes: ga={ga.shape}, ua={ua.shape}, da={da.shape}")
    gn_a, un_a, dn_a = np.linalg.norm(ga, axis=1), np.linalg.norm(ua, axis=1), np.linalg.norm(da, axis=0)
    gn_b, un_b, dn_b = np.linalg.norm(gb, axis=1), np.linalg.norm(ub, axis=1), np.linalg.norm(db, axis=0)
    # Gate drift (SiLU(g*x) depends on both direction AND magnitude of g)
    g_denom = np.maximum(gn_a, gn_b)
    rel_g = np.where(g_denom > 0.0, np.linalg.norm(gb - ga, axis=1) / np.where(g_denom > 0.0, g_denom, 1.0), 0.0)
    # Factor-space balanced composite diff ||d_b u_b^T - d_a u_a^T||_F without catastrophic cancellation (P0-R1)
    ma_n, mb_n = dn_a * un_a, dn_b * un_b
    act_a, act_b = (dn_a > 0.0) & (un_a > 0.0), (dn_b > 0.0) & (un_b > 0.0)
    sa = np.where(act_a, np.sqrt(dn_a / np.where(act_a, un_a, 1.0)), 1.0)
    sb = np.where(act_b, np.sqrt(dn_b / np.where(act_b, un_b, 1.0)), 1.0)
    ua_b, da_b = np.where(act_a[:, None], ua * sa[:, None], 0.0), np.where(act_a[None, :], da / sa[None, :], 0.0)
    ub_b, db_b = np.where(act_b[:, None], ub * sb[:, None], 0.0), np.where(act_b[None, :], db / sb[None, :], 0.0)
    sgn = np.where(np.sum(da_b * db_b, axis=0) < 0.0, -1.0, 1.0)
    ub_b, db_b = ub_b * sgn[:, None], db_b * sgn[None, :]
    dd, du = db_b - da_b, ub_b - ua_b
    m_diff2 = np.sum(dd * dd, axis=0) * np.sum(ub_b * ub_b, axis=1) + np.sum(da_b * da_b, axis=0) * np.sum(du * du, axis=1) + 2.0 * np.sum(dd * da_b, axis=0) * np.sum(ub_b * du, axis=1)
    m_denom = np.maximum(ma_n, mb_n)
    rel_m = np.where(m_denom > 0.0, np.sqrt(np.maximum(m_diff2, 0.0)) / np.where(m_denom > 0.0, m_denom, 1.0), 0.0)
    rel_m = np.where(rel_m < 1e-13, 0.0, rel_m)
    dot_m = np.sum(da * db, axis=0) * np.sum(ua * ub, axis=1)
    cos_m = np.where((ma_n > 0.0) & (mb_n > 0.0), np.clip(dot_m / np.where((ma_n > 0.0) & (mb_n > 0.0), ma_n * mb_n, 1.0), -1.0, 1.0), np.where(m_denom == 0.0, 1.0, 0.0))
    cos_g = np.where((gn_a > 0.0) & (gn_b > 0.0), np.clip(np.sum(ga * gb, axis=1) / np.where((gn_a > 0.0) & (gn_b > 0.0), gn_a * gn_b, 1.0), -1.0, 1.0), np.where(g_denom == 0.0, 1.0, 0.0))
    du_a = np.where(ma_n > 0.0, np.sum(da.T * ua, axis=1) / np.where(ma_n > 0.0, ma_n, 1.0), 0.0)
    du_b = np.where(mb_n > 0.0, np.sum(db.T * ub, axis=1) / np.where(mb_n > 0.0, mb_n, 1.0), 0.0)
    neuron_drift = rel_g + rel_m
    order = np.argsort(neuron_drift)[::-1]
    return {
        "n_neurons": int(ua.shape[0]),
        "mean_cos_gate": round(float(np.mean(cos_g)), 6),
        "mean_cos_up_down_composite": round(float(np.mean(cos_m)), 6),
        "du_cos_a": round(float(np.mean(du_a)), 6), "du_cos_b": round(float(np.mean(du_b)), 6),
        "delta_du_cos": round(float(np.mean(du_b) - np.mean(du_a)), 6),
        "neuron_drift_mean": round(float(np.mean(neuron_drift)), 6),
        "neuron_drift_max": round(float(np.max(neuron_drift)), 6),
        "neuron_drift_gini": round(_gini(neuron_drift), 5),
        "top_neurons": [
            {"idx": int(i), "drift": round(float(neuron_drift[i]), 5), "cos_composite": round(float(cos_m[i]), 5)}
            for i in order[: int(top_n)]
        ],
    }


def token_subspace_diff(w_e_a: np.ndarray, w_e_b: np.ndarray, token_groups: Mapping[str, Sequence[int]]) -> dict[str, dict[str, Any]]:
    """Measure relative `ΔW_E` drift across named vocabulary token subsets (zero forward passes)."""
    ea, eb = np.asarray(w_e_a, dtype=np.float64), np.asarray(w_e_b, dtype=np.float64)
    row_norm_a, row_norm_de = np.linalg.norm(ea, axis=1), np.linalg.norm(eb - ea, axis=1)
    row_rel = row_norm_de / np.maximum(row_norm_a, 1e-12)
    out: dict[str, dict[str, Any]] = {}
    for name, ids in token_groups.items():
        idx = np.asarray([int(i) for i in ids if 0 <= int(i) < ea.shape[0]], dtype=np.int64)
        if idx.size == 0:
            out[name] = {"n": 0, "mean_rel_dw": 0.0, "max_rel_dw": 0.0}
            continue
        sub = row_rel[idx]
        out[name] = {
            "n": int(idx.size), "mean_rel_dw": round(float(np.mean(sub)), 6), "median_rel_dw": round(float(np.median(sub)), 6),
            "max_rel_dw": round(float(np.max(sub)), 6), "mean_norm_a": round(float(np.mean(row_norm_a[idx])), 5),
            "mean_norm_b": round(float(np.mean(np.linalg.norm(eb[idx], axis=1))), 5),
        }
    return out


def classify_organ(key: str) -> str:
    """Group Loom/Transformer weight parameter keys into anatomical surgical organs."""
    if key.startswith(("embed.", "lm_head.")): return "embed"
    if key.startswith("prelude."): return "prelude"
    if key.startswith("gate."): return "gate"
    if key.startswith("exit_layers."): return "exit_layers"
    if key.startswith("final_norm."): return "final_norm"
    if key == "prelude_mix" or key.startswith("cart_norm."): return "loop_glue"
    if key.startswith("core."):
        if ".attn." in key:
            return "core_controls" if any(t in key for t in ("v_lambda", "sink_logit", "nope_tap", "k_shift")) else "core_attn"
        return "core_mlp" if ".mlp." in key else "core_norms"
    return "other"


def summarize_checkpoint_diff(
    weights_a: Mapping[str, np.ndarray], weights_b: Mapping[str, np.ndarray], *,
    n_heads: int | None = 24, n_kv_heads: int | None = 6, crossed_blocks: Sequence[str] = ("prelude.0",),
    token_groups: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Run a complete zero-data differential MRI across all shared tensors, attention blocks, and SwiGLU blocks."""
    keys_a, keys_b = set(weights_a.keys()), set(weights_b.keys())
    added_keys = sorted(keys_b - keys_a)
    removed_keys = sorted(keys_a - keys_b)
    excluded_keys: list[str] = []
    incompatible_keys: list[str] = []
    shared: list[str] = []
    for k in sorted(keys_a & keys_b):
        if k == "lm_head.weight" and "embed.weight" in keys_a and "embed.weight" in keys_b:
            if np.array_equal(weights_a[k], weights_a["embed.weight"]) and np.array_equal(weights_b[k], weights_b["embed.weight"]):
                excluded_keys.append(k)
                continue
        if np.asarray(weights_a[k]).shape != np.asarray(weights_b[k]).shape:
            incompatible_keys.append(k)
            continue
        shared.append(k)
    if not shared:
        raise ValueError(f"No shape-compatible shared tensors to compare (added={len(added_keys)}, removed={len(removed_keys)}, incompatible={len(incompatible_keys)})")
    per_tensor, organ_acc = {}, {}
    for k in shared:
        wa_k, wb_k = np.asarray(weights_a[k], dtype=np.float64), np.asarray(weights_b[k], dtype=np.float64)
        spec = matrix_diff_spectrum(wa_k, wb_k)
        spec["organ"] = classify_organ(k)
        per_tensor[k] = spec
        acc = organ_acc.setdefault(spec["organ"], [[], [], 0])
        # Store per-tensor Frobenius norms so hypot/norm avoids 1e-36 underflow on tiny weights (P1-R4)
        acc[0].append(float(np.linalg.norm(wa_k)))
        acc[1].append(float(np.linalg.norm(wb_k - wa_k)))
        acc[2] += 1
    organs = {}
    for org, (fas, fdws, cnt) in sorted(organ_acc.items()):
        fa, fdw = float(np.linalg.norm(np.asarray(fas, dtype=np.float64))), float(np.linalg.norm(np.asarray(fdws, dtype=np.float64)))
        organs[org] = {"n_tensors": int(cnt), "frob_a": round(fa, 5), "frob_dw": round(fdw, 5), "rel_dw": round(fdw / fa, 6) if fa > 0.0 else (0.0 if fdw == 0.0 else None)}
    shared_set = set(shared)
    crossed_set, attn_blocks, mlp_blocks = set(crossed_blocks), {}, {}
    if n_heads is not None and n_kv_heads is not None:
        attn_prefixes = sorted({k.rsplit(".attn.q_proj.weight", 1)[0] for k in shared if k.endswith(".attn.q_proj.weight")})
        for bp in attn_prefixes:
            ka_k = f"{bp}.attn.k_proj.weight" if f"{bp}.attn.k_proj.weight" in weights_a else f"{bp}.attn.k_proj.base.weight"
            kb_k = f"{bp}.attn.k_proj.weight" if f"{bp}.attn.k_proj.weight" in weights_b else f"{bp}.attn.k_proj.base.weight"
            qvo = (f"{bp}.attn.q_proj.weight", f"{bp}.attn.v_proj.weight", f"{bp}.attn.o_proj.weight")
            if all(k in shared_set for k in qvo) and ka_k in weights_a and kb_k in weights_b:
                attn_blocks[bp] = head_operator_diff(
                    weights_a[qvo[0]], weights_a[ka_k], weights_a[qvo[1]], weights_a[qvo[2]],
                    weights_b[qvo[0]], weights_b[kb_k], weights_b[qvo[1]], weights_b[qvo[2]],
                    n_heads=n_heads, n_kv_heads=n_kv_heads, crossed_gqa=(bp in crossed_set),
                )
    mlp_prefixes = sorted({k.rsplit(".mlp.gate_proj.weight", 1)[0] for k in shared if k.endswith(".mlp.gate_proj.weight")})
    for bp in mlp_prefixes:
        mk = [f"{bp}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")]
        if all(k in shared_set for k in mk):
            mlp_blocks[bp] = swiglu_diff_summary(*(weights_a[k] for k in mk), *(weights_b[k] for k in mk))
    top_rel = sorted(((k, v["rel_dw"] if v["rel_dw"] is not None else -1.0, v["frob_dw"], v["organ"], v.get("erank_frac", 0.0), v.get("top16_e", 0.0)) for k, v in per_tensor.items()), key=lambda r: r[1], reverse=True)
    out: dict[str, Any] = {
        "n_shared_tensors": len(shared), "added_keys": added_keys, "removed_keys": removed_keys,
        "excluded_keys": excluded_keys, "incompatible_keys": incompatible_keys, "organs": organs,
        "top_relative_drift": [{"key": k, "rel_dw": (r if r >= 0.0 else None), "frob_dw": f, "organ": o, "erank_frac": ef, "top16_e": t16} for k, r, f, o, ef, t16 in top_rel[:30]],
        "attn_blocks": attn_blocks, "mlp_blocks": mlp_blocks, "tensors": per_tensor,
    }
    if token_groups and "embed.weight" in shared_set:
        out["token_subspace_diff"] = token_subspace_diff(weights_a["embed.weight"], weights_b["embed.weight"], token_groups)
    return out


def projected_rollback_np(
    w_b: np.ndarray, w_a: np.ndarray, *, p_out: np.ndarray | None = None, p_in: np.ndarray | None = None, alpha: float = 1.0,
) -> np.ndarray:
    """Apply `W_surgery = W_b - alpha * P_out (W_b - W_a) P_in` using orthonormal basis columns `(Q_out, Q_in)`."""
    wb, wa = np.asarray(w_b, dtype=np.float64), np.asarray(w_a, dtype=np.float64)
    if wb.shape != wa.shape:
        raise ValueError(f"Shape mismatch: w_b={wb.shape} vs w_a={wa.shape}")
    dw = wb - wa
    if float(alpha) == 0.0:
        return wb.copy()
    if p_out is not None:
        qo = np.asarray(p_out, dtype=np.float64)
        if qo.ndim != 2 or qo.shape[0] != dw.shape[0] or (qo.shape[1] > 0 and not np.allclose(qo.T @ qo, np.eye(qo.shape[1]), atol=1e-5)):
            raise ValueError(f"p_out must be orthonormal with {dw.shape[0]} rows, got {qo.shape}")
        dw = qo @ (qo.T @ dw)
    if p_in is not None:
        qi = np.asarray(p_in, dtype=np.float64)
        if qi.ndim != 2 or qi.shape[0] != dw.shape[1] or (qi.shape[1] > 0 and not np.allclose(qi.T @ qi, np.eye(qi.shape[1]), atol=1e-5)):
            raise ValueError(f"p_in must be orthonormal with {dw.shape[1]} rows, got {qi.shape}")
        dw = (dw @ qi) @ qi.T
    return wb - float(alpha) * dw


def lowrank_rollback_np(w_b: np.ndarray, w_a: np.ndarray, *, rank: int, alpha: float = 1.0) -> tuple[np.ndarray, dict[str, float]]:
    """Apply exact top-`rank` SVD projected rollback `W_b - alpha * U_r diag(S_r) V_r^T` in FP64."""
    wb, wa = np.asarray(w_b, dtype=np.float64), np.asarray(w_a, dtype=np.float64)
    if wb.shape != wa.shape or wb.ndim != 2 or int(rank) < 0:
        raise ValueError(f"Invalid shapes ({wb.shape}, {wa.shape}) or rank={rank}")
    if int(rank) == 0 or float(alpha) == 0.0:
        return wb.copy(), {"rank": 0.0, "captured_energy": 0.0, "edit_frob": 0.0}
    dw = wb - wa
    r = min(int(rank), min(dw.shape))
    u, s, vt = np.linalg.svd(dw, full_matrices=False)
    delta = (u[:, :r] * s[:r][None, :]) @ vt[:r, :]
    tot2 = float(np.sum(s * s))
    cap_e = float(np.sum(s[:r] * s[:r]) / tot2) if tot2 > 1e-30 else 0.0
    return wb - float(alpha) * delta, {"rank": float(r), "captured_energy": round(cap_e, 6), "edit_frob": round(float(np.linalg.norm(float(alpha) * delta)), 6)}


def random_subspace_rollback_np(
    w_b: np.ndarray, w_a: np.ndarray, *, rank: int, alpha: float = 1.0, seed: int = 0, target_frob: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Matched-rank random Haar subspace rollback control (optionally Frobenius-matched to a surgical edit)."""
    wb, wa = np.asarray(w_b, dtype=np.float64), np.asarray(w_a, dtype=np.float64)
    if wb.shape != wa.shape or wb.ndim != 2 or int(rank) < 0 or (target_frob is not None and float(target_frob) < 0.0):
        raise ValueError(f"Invalid rollback args: shapes=({wb.shape},{wa.shape}), rank={rank}, target_frob={target_frob}")
    if int(rank) == 0 or float(alpha) == 0.0:
        return wb.copy(), {"rank": 0.0, "edit_frob": 0.0}
    dw = wb - wa
    m, n = dw.shape
    r = min(int(rank), min(m, n))
    rng = np.random.default_rng(int(seed))
    q_out, _ = np.linalg.qr(rng.standard_normal((m, r)))
    q_in, _ = np.linalg.qr(rng.standard_normal((n, r)))
    edit = float(alpha) * (q_out @ (q_out.T @ dw @ q_in) @ q_in.T)
    cur_f = float(np.linalg.norm(edit))
    if target_frob is not None and cur_f > 1e-18:
        edit, cur_f = edit * (float(target_frob) / cur_f), float(target_frob)
    return wb - edit, {"rank": float(r), "edit_frob": round(cur_f, 6)}


def so2_angle_shift_wchan(w_chan: np.ndarray, delta_theta_rad: float, *, g_max: float = 0.92, eps: float = 1e-5) -> np.ndarray:
    """Shift Pythagorean SO(2) gate channel logits `w_chan` so base angle `theta_0 -> clamp(theta_0 + delta_theta_rad)`."""
    w, scale = np.asarray(w_chan, dtype=np.float64), 0.5 * math.pi * float(g_max)
    sig = 1.0 / (1.0 + np.exp(-np.clip(w, -40.0, 40.0)))
    theta_new = np.clip(scale * sig + float(delta_theta_rad), scale * eps, scale * (1.0 - eps))
    p_new = np.clip(theta_new / scale, eps, 1.0 - eps)
    return np.log(p_new / (1.0 - p_new))


def gate_geometry_alarms(weights: Mapping[str, np.ndarray], *, g_max: float = 0.92) -> dict[str, Any]:
    """Static zero-data telemetry for Householder `du_proj` pi-saturation and `SO(2)` `w_chan` spectral gap."""
    out: dict[str, Any] = {}
    if "gate.du_proj.weight" in weights and "gate.u1_proj.weight" in weights:
        du_f = float(np.linalg.norm(np.asarray(weights["gate.du_proj.weight"], dtype=np.float64)))
        u1_f = float(np.linalg.norm(np.asarray(weights["gate.u1_proj.weight"], dtype=np.float64)))
        ratio = du_f / max(u1_f, 1e-12)
        out["householder_du_sat"] = {"du_fro": round(du_f, 4), "u1_fro": round(u1_f, 4), "du_over_u1_fro": round(ratio, 4), "saturated_pi_warning": bool(du_f > 20.0 and ratio > 1.0)}
    if "gate.w_chan" in weights:
        wc = np.asarray(weights["gate.w_chan"], dtype=np.float64).ravel()
        if wc.size > 0 and np.all(np.isfinite(wc)):
            th = (0.5 * math.pi * float(g_max)) / (1.0 + np.exp(-np.clip(wc, -40.0, 40.0)))
            med = float(np.median(wc))
            slow, fast = th[wc < med], th[wc >= med]
            sm, fm = (float(np.mean(slow)) if slow.size else float(np.mean(th))), (float(np.mean(fast)) if fast.size else float(np.mean(th)))
            out["so2_spectral_gap"] = {"theta_slow_mean": round(sm, 5), "theta_fast_mean": round(fm, 5), "spectral_gap_rad": round(fm - sm, 5), "theta_std": round(float(np.std(th)), 5)}
    return out


def compact_watch_diff(
    prev_weights: Mapping[str, np.ndarray], cur_weights: Mapping[str, np.ndarray],
    *, n_heads: int | None, n_kv_heads: int | None, crossed_blocks: Sequence[str] = ("prelude.0",),
) -> dict[str, Any]:
    """Lean longitudinal `scry-watch` diff (organs, per-block ΔOV/ΔQK, coverage keys, top-10 tensors)."""
    full = summarize_checkpoint_diff(prev_weights, cur_weights, n_heads=n_heads, n_kv_heads=n_kv_heads, crossed_blocks=crossed_blocks)
    attn_lean = {bp: {k: v for k, v in st.items() if k not in ("ov_heads", "qk_heads")} for bp, st in full["attn_blocks"].items()}
    return {
        "n_shared_tensors": full["n_shared_tensors"], "added_keys": full["added_keys"],
        "removed_keys": full["removed_keys"], "excluded_keys": full["excluded_keys"],
        "organs": full["organs"], "attn_blocks": attn_lean, "top_relative_drift": full["top_relative_drift"][:10],
    }
