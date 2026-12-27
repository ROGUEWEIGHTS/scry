# Depends on: math, pathlib, sys, typing, numpy, attn_mlp_graph/mlp_gauge.py.
# Provides: gauge-invariant OV copy-sign / push-pull detection, GQA W_V-norm bias audit, compact QK singular values & effective rank, hybrid/composite KV scoring, and canonical balanced MLP descriptors.
"""Pure-NumPy zero-data circuit diagnostics and hybrid KV policies for the 3D."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np


from .mlp_gauge import canonical_balanced_gated_mlp  # noqa: E402


def product_norm(a, b, gb=None):
    """Frobenius norm of A B.T, switching to compact QR near Gram cancellation."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pa, pb = (float(np.max(np.abs(x))) for x in (a, b))
    if not math.isfinite(pa) or not math.isfinite(pb):
        raise ValueError("Nonfinite factor")
    if not pa or not pb:
        return 0.
    if min(pa, pb) < 1e-70 or max(pa, pb) > 1e70:
        # Separate exponents to keep reciprocal gauges finite.
        ma, ea = math.frexp(pa)
        mb, eb = math.frexp(pb)
        norm = product_norm(a / pa, b / pb)
        result = math.ldexp(ma * mb * norm, ea + eb)
        if norm and not result:
            raise ValueError("Factor product underflow")
        return result
    terms = (a.T @ a) * (b.T @ b if gb is None else gb)
    energy = float(terms.sum())
    if math.isfinite(energy) and energy > 1e-6 * float(np.abs(terms).sum()):
        return math.sqrt(energy)
    compact = np.linalg.qr(a, mode="r") @ np.linalg.qr(b, mode="r").T
    result = math.hypot(*compact.ravel())
    noise = np.finfo(float).eps * max(a.shape + b.shape) * np.linalg.norm(a) * np.linalg.norm(b)
    if not math.isfinite(result) or not math.isfinite(noise):
        raise ValueError("Nonfinite factor product")
    if noise and result <= noise:
        if max(a.shape + b.shape) <= 64:
            # A dense FP64 product can also lose the residual. Resolve
            # products exactly before rounding each entry once.
            from fractions import Fraction
            left = [[Fraction(float(x)) for x in row] for row in a]
            right = [[Fraction(float(x)) for x in row] for row in b]
            entries = [sum(x*y for x,y in zip(u,v)) for u in left for v in right]
            norm = math.hypot(*(float(x) for x in entries))
            if norm or not any(entries):
                return norm
        raise ValueError("Unresolved factor product at QR precision")
    return result


def energy_rank(s):
    """Effective dimension from normalized squared singular values. Zero denotes no support."""
    if not np.isfinite(s).all():
        raise ValueError("Nonfinite spectrum")
    peak = np.max(s, initial=0.)
    if peak == 0:
        return 0.
    p = (s / peak)**2
    p = p[p > 0] / p.sum()
    return float(np.exp(-p @ np.log(p)))


def ov_spectrum_sign(
    w_v: np.ndarray,
    w_o: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    *,
    strong_threshold: float = 0.4,
) -> dict:
    """Exact O(D)/GL(d_h)-invariant per-head OV trace & eigenvalue sign (push-pull detector).

    Uses M_small = W_{V,g(h)} W_{O,h} (d_h x d_h), which shares all nonzero eigenvalues and
    exact trace with W_{O,h} W_{V,g(h)} (D x D) and transforms by similarity under the shared value gauge.
    """
    wv = np.asarray(w_v, dtype=np.float64)
    wo = np.asarray(w_o, dtype=np.float64)
    d_model = wo.shape[0]
    d_h = wo.shape[1] // n_heads
    if n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads or wv.shape != (n_kv_heads * d_h, d_model):
        raise ValueError("Incompatible W_V / W_O shapes for ov_spectrum_sign")
    gs = n_heads // n_kv_heads
    wv_g = wv.reshape(n_kv_heads, d_h, d_model)
    wo_h = wo.reshape(d_model, n_heads, d_h).transpose(1, 0, 2)  # (H, D, d_h)

    v_grams = [wv_g[g] @ wv_g[g].T for g in range(n_kv_heads)]
    tr_norm: list[float] = []
    eig_bal: list[float] = []
    unresolved_real_heads: list[int] = []
    scale_denom = math.sqrt(float(d_h))

    for h in range(n_heads):
        g = h // gs
        m_small = wv_g[g] @ wo_h[h]  # (d_h, d_h)
        tr = float(np.trace(m_small))
        frob = product_norm(wo_h[h], wv_g[g].T, v_grams[g])
        if frob > 0:
            tr_norm.append(float(np.clip(tr / (scale_denom * frob), -1.0, 1.0)))
        else:
            tr_norm.append(0.0)
        eigs = np.linalg.eigvals(m_small)
        scale = max(float(np.max(np.abs(eigs))) if eigs.size else 0.0, frob / scale_denom, 1e-30)
        real_tol = max(1e-12, 1e-9 * scale)
        re = eigs.real
        pos_e = float(np.sum(re[re > real_tol]))
        neg_e = float(np.sum(-re[re < -real_tol]))
        denom = pos_e + neg_e
        if denom <= max(1e-12, 1e-8 * scale):
            eig_bal.append(0.0)
            unresolved_real_heads.append(h)
        else:
            eig_bal.append(float((pos_e - neg_e) / denom))

    push_pull_groups: list[dict] = []
    for g in range(n_kv_heads):
        g_heads = list(range(g * gs, (g + 1) * gs))
        pos_h = [h for h in g_heads if eig_bal[h] >= strong_threshold]
        neg_h = [h for h in g_heads if eig_bal[h] <= -strong_threshold]
        if pos_h and neg_h:
            push_pull_groups.append({
                "kv_group": g,
                "pos_heads": pos_h,
                "neg_heads": neg_h,
                "max_eig_bal": round(max(eig_bal[h] for h in g_heads), 4),
                "min_eig_bal": round(min(eig_bal[h] for h in g_heads), 4),
            })

    return {
        "trace_norm": [round(x, 4) for x in tr_norm],
        "eig_balance": [round(x, 4) for x in eig_bal],
        "push_pull_groups": push_pull_groups,
        "strong_pos_heads": [h for h, v in enumerate(eig_bal) if v >= strong_threshold],
        "strong_neg_heads": [h for h, v in enumerate(eig_bal) if v <= -strong_threshold],
        "unresolved_real_heads": unresolved_real_heads,
        "gauge_invariance": "exact_O(D)_GL(d_h)",
    }


def gqa_group_balance(
    w_v: np.ndarray,
    w_o: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    *,
    bias_ratio_threshold: float = 2.0,
) -> dict:
    """Audit per-KV-group W_V/OV norm variance (raw-OV crowding risk) and V-O nuclear balance."""
    wv = np.asarray(w_v, dtype=np.float64)
    wo = np.asarray(w_o, dtype=np.float64)
    d_model = wo.shape[0]
    d_h = wo.shape[1] // n_heads
    if n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads or wv.shape != (n_kv_heads * d_h, d_model):
        raise ValueError("Incompatible W_V / W_O shapes for gqa_group_balance")
    gs = n_heads // n_kv_heads
    wv_g = wv.reshape(n_kv_heads, d_h, d_model)
    wo_h = wo.reshape(d_model, n_heads, d_h).transpose(1, 0, 2)

    wv_frobs, ov_frobs, ov_energies, kappas = [], [], [], []
    for g in range(n_kv_heads):
        v_f = float(np.linalg.norm(wv_g[g]))
        wv_frobs.append(v_f)
        gb = wv_g[g] @ wv_g[g].T
        g_ov_sq = []
        for h in range(g * gs, (g + 1) * gs):
            g_ov_sq.append(product_norm(wo_h[h], wv_g[g].T, gb)**2)
        ov_frobs.append(float(np.mean([math.sqrt(e) for e in g_ov_sq])))
        ov_energies.append(float(np.mean(g_ov_sq)))

        # Per-head-dim V-O diagonal nuclear balance kappa_diag (1.0 = proportional active coordinate norms)
        v_dim = np.linalg.norm(wv_g[g], axis=1)
        o_block = wo_h[g * gs : (g + 1) * gs]  # (gs, D, d_h)
        o_dim = np.sqrt(np.sum(o_block * o_block, axis=(0, 1)))
        valid = (v_dim > 1e-12) & (o_dim > 1e-12)
        if np.any(valid):
            r = np.sqrt(o_dim[valid] / v_dim[valid])
            kappas.append(float(np.max(r) / np.min(r)))
        else:
            kappas.append(1.0)

    min_ov_sq = min(ov_energies) if ov_energies else 0.0
    max_ov_sq = max(ov_energies) if ov_energies else 0.0
    energy_ratio = float(max_ov_sq / min_ov_sq) if min_ov_sq > 1e-30 else float("inf")
    return {
        "wv_group_frob": [round(x, 4) for x in wv_frobs],
        "ov_group_mean_frob": [round(x, 4) for x in ov_frobs],
        "ov_group_mean_energy": [round(x, 4) for x in ov_energies],
        "vo_kappa_diag_mean": round(float(np.mean(kappas)), 4),
        "ov_group_energy_ratio": round(energy_ratio, 4) if math.isfinite(energy_ratio) else None,
        "wv_norm_bias_risk": bool(not math.isfinite(energy_ratio) or energy_ratio >= bias_ratio_threshold),
    }


def compact_qk_singular_values(
    wq_h: np.ndarray,
    wk_g: np.ndarray,
    *,
    rk: np.ndarray | None = None,
) -> np.ndarray:
    """Exact singular values of W_{Q,h}^T W_{K,g} via compact QR: svd(R_q @ R_k^T)."""
    q = np.asarray(wq_h, dtype=np.float64)
    k = np.asarray(wk_g, dtype=np.float64)
    if q.ndim != 2 or k.ndim != 2 or q.shape != k.shape:
        raise ValueError(f"Incompatible Q/K head shapes {q.shape} vs {k.shape}")
    rq = np.linalg.qr(q.T, mode="r")
    rk_mat = np.linalg.qr(k.T, mode="r") if rk is None else np.asarray(rk, dtype=np.float64)
    return np.linalg.svd(rq @ rk_mat.T, compute_uv=False)


def qk_effective_rank_groups(
    w_q: np.ndarray,
    w_k: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
) -> dict:
    """Compact-QR exact QK effective rank per head and per KV group (squared singular mass, no token behavior implied)."""
    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    d_model = wq.shape[1]
    d_h = wq.shape[0] // n_heads
    if n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads or wk.shape != (n_kv_heads * d_h, d_model):
        raise ValueError("Incompatible W_Q / W_K shapes for qk_effective_rank_groups")
    gs = n_heads // n_kv_heads
    wq_h = wq.reshape(n_heads, d_h, d_model)
    wk_g = wk.reshape(n_kv_heads, d_h, d_model)

    def scaled(x):
        peak = np.max(np.abs(x))
        if not (peak > 0 and np.isfinite(peak)):
            raise ValueError("Undefined QK effective rank for zero or nonfinite factor")
        return x / peak

    head_erank = np.empty(n_heads, dtype=np.float64)
    for g in range(n_kv_heads):
        k = scaled(wk_g[g])
        rk = np.linalg.qr(k.T, mode="r")
        error = np.finfo(float).eps * max(k.shape) * np.linalg.norm(rk)
        for h in range(g * gs, (g + 1) * gs):
            q = scaled(wq_h[h])
            s = compact_qk_singular_values(q, k, rk=rk)
            if s[0] <= error * np.linalg.norm(q):
                raise ValueError(f"Undefined or unresolved QK effective rank at head {h}")
            head_erank[h] = energy_rank(s)

    grp_mean = [float(np.mean(head_erank[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)]
    grp_low = [float(1.0 / max(er, 1e-6)) for er in grp_mean]
    return {
        "head_eff_rank": [round(float(x), 3) for x in head_erank],
        "group_mean_eff_rank": [round(x, 3) for x in grp_mean],
        "group_low_rank_score": [round(x, 6) for x in grp_low],
    }


def rank_normalize_2d(mat: np.ndarray) -> np.ndarray:
    """Monotone rank-percentile normalization of a 2D score matrix into [0, 1]."""
    arr = np.asarray(mat, dtype=np.float64)
    flat = arr.ravel()
    n = flat.size
    if n <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    sorted_vals = flat[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return (ranks / float(n - 1)).reshape(arr.shape)


def composite_kv_scores(layer_rows: Sequence[dict], policy: str) -> np.ndarray:
    """Compute (n_layers, n_kv) KV priority scores for composite_ov_qk, unit_ov_qk, or early_hybrid."""
    n_layers = len(layer_rows)
    n_kv = int(layer_rows[0]["n_kv_heads"])
    n_heads = int(layer_rows[0]["n_heads"])
    gs = n_heads // n_kv

    def _comp_side(field: str, use_max: bool) -> np.ndarray:
        out = np.empty((n_layers, n_kv), dtype=np.float64)
        metric_key = "raw_cond" if policy == "unit_ov_qk" else "m1_collapse"
        for i, row in enumerate(layer_rows):
            if field not in row or row[field].get(metric_key) is None:
                raise ValueError(f"Policy {policy!r} requires --compare (missing {field!r}.{metric_key} on layer {row.get('layer', i)})")
            if policy == "unit_ov_qk" and not row[field].get("unit_normalized", False):
                raise ValueError("Policy 'unit_ov_qk' requires --unit-composites (unit-normalized OV/QK)")
            val = float(row[field][metric_key])
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"Invalid composite {metric_key}")
            score = math.log(max(val, 1.0))
            ret = np.asarray(row[field]["retention"], dtype=np.float64)
            if (ret.shape != (n_heads,) or not np.isfinite(ret).all()
                    or np.any(ret < 0) or np.any(ret > 1 + 1e-9)):
                raise ValueError("Invalid composite head retention")
            for g in range(n_kv):
                sl = ret[g * gs : (g + 1) * gs]
                out[i, g] = score * float(np.max(sl) if use_max else np.mean(sl))
        return out

    ov_sc = _comp_side("ov", use_max=True)
    qk_sc = _comp_side("qk", use_max=False)
    comp_bus = np.maximum(ov_sc, qk_sc)
    if policy in ("composite_ov_qk", "unit_ov_qk"):
        return comp_bus

    if policy == "early_hybrid":
        o_log = np.log(np.maximum(np.array([float(r["o_m2"]) for r in layer_rows], dtype=np.float64), 1.0))
        q_log = np.log(np.maximum(np.array([float(r["q_m2"]) for r in layer_rows], dtype=np.float64), 1.0))
        o_max = np.array([r["kv_groups"]["o_max_ret"] for r in layer_rows], dtype=np.float64)
        q_mean = np.array([r["kv_groups"]["q_mean_ret"] for r in layer_rows], dtype=np.float64)
        bidir = np.maximum(o_log[:, None] * o_max, q_log[:, None] * q_mean)
        if any("qk_eff_rank" not in r for r in layer_rows):
            raise ValueError("Policy 'early_hybrid' requires qk_eff_rank per layer (--compare)")
        qk_low = np.array([r["qk_eff_rank"]["group_low_rank_score"] for r in layer_rows], dtype=np.float64)
        if qk_low.shape != bidir.shape or not np.isfinite(qk_low).all() or np.any(qk_low <= 0):
            raise ValueError("Invalid inverse rank scores")
        z_bus = 0.50 * rank_normalize_2d(bidir) + 0.50 * rank_normalize_2d(comp_bus)
        z_qk = rank_normalize_2d(qk_low)
        depth_frac = np.arange(n_layers, dtype=np.float64) / float(max(n_layers - 1, 1))
        w_early = np.exp(-3.0 * depth_frac)[:, None]
        return np.maximum(z_bus, 0.90 * w_early * z_qk)

    raise ValueError(f"Unsupported composite/hybrid policy {policy!r}")


def split_gate_up(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split Phi-3/Phi-4 fused gate_up_proj (2*d_ff, d_model) into (w_gate, w_up)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] % 2 != 0:
        raise ValueError(f"Expected 2D even-row gate_up_proj, got shape {w.shape}")
    half = w.shape[0] // 2
    return w[:half].copy(), w[half:].copy()


def analyze_mlp_layer(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    top_k: int = 32,
    post_norm: np.ndarray | None = None,
    pre_norm: np.ndarray | None = None,
    post_norm_name: str | None = None,
    pre_norm_name: str | None = None,
    gemma_unit_offset: bool = False,
    include_3tensor: bool = False,
    core_rank: int = 24,
) -> dict:
    """Compute strictly (P, D, R)-invariant canonical balanced gated MLP summary plus optional norm-fold/3-tensor."""
    from .norm_fold import analyze_norm_folded_mlp_gauge, fold_mlp_norms

    bal = canonical_balanced_gated_mlp(w_gate, w_up, w_down)
    mass = bal["m_trilinear"]
    order = np.argsort(mass)[::-1]
    tot = float(np.sum(mass))
    k = min(top_k, mass.size)
    top_frac = float(np.sum(mass[order[:k]]) / tot) if tot > 1e-30 else 0.0

    s = np.sort(mass)
    n = s.size
    gini = float((2.0 * np.sum(np.arange(1, n + 1, dtype=np.float64) * s) / (n * tot)) - (n + 1.0) / n) if (n > 0 and tot > 1e-30) else 0.0
    nf = analyze_norm_folded_mlp_gauge(
        w_gate, w_up, w_down, post_norm=post_norm, pre_norm=pre_norm,
        post_norm_name=post_norm_name, pre_norm_name=pre_norm_name, gemma_unit_offset=gemma_unit_offset,
    )
    out = {
        "d_ff": int(mass.size),
        "nuclear_mass": round(float(bal["nuclear_mass"]), 3),
        "trilinear_mass": round(float(bal["trilinear_mass"]), 3),
        "trilinear_gini": round(gini, 4),
        "raw_imbalance_median": round(float(bal["raw_imbalance_median"]), 4),
        "top_k_mass_frac": round(top_frac, 4),
        "top_neurons": [int(x) for x in order[:k]],
        "invariant_fields": ["nuclear_mass", "trilinear_mass", "trilinear_gini", "top_k_mass_frac"],
        "coordinate_dependent_fields": ["raw_imbalance_median", "top_neurons"],
        "gauge_invariance": "exact_P_D_O(D)_on_invariant_scalars",
        **nf,
    }
    if include_3tensor:
        from .swiglu_tensor import analyze_swiglu_3tensor
        wg_e, wu_e, wd_e = fold_mlp_norms(w_gate, w_up, w_down, post_norm=post_norm, pre_norm=pre_norm, gemma_unit_offset=gemma_unit_offset)
        out["swiglu_3tensor"] = analyze_swiglu_3tensor(wg_e, wu_e, wd_e, core_rank=core_rank, canonical_balance=True)
    return out
