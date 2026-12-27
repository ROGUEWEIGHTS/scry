# Depends on: __future__, math, typing, numpy.
# Provides: Exact GL(d_h)- and O(D)-invariant multi-hop quiver path operators, closed-loop trace invariants, reader path enrichment, and Kempf-Ness SwiGLU/GeGLU gauge-balanced quantization prep.
"""Quiver representation path invariants and exact SwiGLU/GeGLU gauge balancing for scry."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _effective_rank(svs: np.ndarray, eps: float = 1e-30) -> float:
    e = np.maximum(np.asarray(svs, dtype=np.float64) ** 2, 0.0)
    tot = float(np.sum(e))
    if tot <= eps:
        return 0.0
    p = e / tot
    pos = p[p > 1e-15]
    return float(math.exp(float(-np.sum(pos * np.log(pos)))))


def _factor_frob_norm(o_mat: np.ndarray, v_mat: np.ndarray) -> float:
    """Exact GL(d_h)- and O(D)-invariant Frobenius norm ||O V||_F via O(d_h^2 D) Gram product."""
    o = np.asarray(o_mat, dtype=np.float64)
    v = np.asarray(v_mat, dtype=np.float64)
    g_o = o.T @ o
    g_v = v @ v.T
    val = float(np.sum(g_o * g_v.T))
    return math.sqrt(max(val, 0.0))


def quiver_path_core(
    hops: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress an L-hop factored quiver path P = O_L (V_L O_{L-1}) ... (V_2 O_1) V_1.

    Each hop is `(O_k, V_k)` with `O_k: (D, d_k)` and `V_k: (d_k, D)`.
    Returns `(Q_left, core, Q_right)` such that `P = Q_left @ core @ Q_right.T` with
    orthonormal `Q_left: (D, r_L)`, `Q_right: (D, r_1)`, and tiny `(r_L, r_1)` core —
    never materializing a `(D, D)` matrix.
    """
    if not hops:
        raise ValueError("quiver_path_core requires at least one (O_k, V_k) hop")
    d_model = int(np.asarray(hops[0][0]).shape[0])
    o_prev, v_first = np.asarray(hops[0][0], dtype=np.float64), np.asarray(hops[0][1], dtype=np.float64)
    if v_first.shape[1] != d_model or o_prev.shape[1] != v_first.shape[0]:
        raise ValueError(f"Incompatible hop 0 shapes O={o_prev.shape}, V={v_first.shape}")

    q_right, r_right = np.linalg.qr(v_first.T, mode="reduced")  # V_1 = r_right.T @ q_right.T
    acc = r_right.T  # (d_1, r_1)

    for idx in range(1, len(hops)):
        o_cur = np.asarray(hops[idx][0], dtype=np.float64)
        v_cur = np.asarray(hops[idx][1], dtype=np.float64)
        if o_cur.shape[0] != d_model or v_cur.shape[1] != d_model or o_cur.shape[1] != v_cur.shape[0]:
            raise ValueError(f"Incompatible hop {idx} shapes O={o_cur.shape}, V={v_cur.shape}")
        coupling = v_cur @ o_prev  # (d_cur, d_prev)
        acc = coupling @ acc
        o_prev = o_cur

    q_left, r_left = np.linalg.qr(o_prev, mode="reduced")  # O_L = q_left @ r_left
    core = r_left @ acc  # (r_L, r_1)
    return q_left, core, q_right


def quiver_path_invariants(
    hops: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    reader: np.ndarray | None = None,
    trace_powers: Sequence[int] = (1, 2, 3),
) -> dict[str, Any]:
    """Compute strictly GL(d_k)- and O(D)-invariant multi-hop quiver path descriptors.

    Under arbitrary independent head gauge changes `O_k -> U O_k G_k^{-1}`, `V_k -> G_k V_k U^T`
    for `G_k in GL(d_k)` and global residual rotation `U in O(D)`, every scalar returned here
    (singular values, path Frobenius norm, normalized path gain, effective rank, closed-loop
    trace invariants Tr(P^m), push-pull sign, and reader enrichment) is exact to machine precision.
    """
    q_left, core, q_right = quiver_path_core(hops)
    d_model = q_left.shape[0]
    svs = np.linalg.svd(core, compute_uv=False)
    path_frob = float(np.linalg.norm(svs))
    hop_norms = [_factor_frob_norm(o, v) for o, v in hops]
    norm_prod = float(np.prod(hop_norms)) if hop_norms else 0.0
    normalized_gain = float(path_frob / norm_prod) if norm_prod > 1e-30 else 0.0

    # Closed-loop trace invariants Tr(P^m) via cyclicity: P^m has same nonzero eigenvalues as
    # the tiny square operator M_loop = (Q_right.T @ Q_left) @ core  (or core @ (Q_right.T @ Q_left)).
    overlap = q_right.T @ q_left  # (r_1, r_L)
    m_loop = overlap @ core if overlap.shape[0] <= core.shape[0] else core @ overlap
    traces: dict[str, float] = {}
    m_pow = np.eye(m_loop.shape[0], dtype=np.float64)
    max_p = max((int(p) for p in trace_powers if int(p) >= 1), default=0)
    power_set = {int(p) for p in trace_powers if int(p) >= 1}
    for p in range(1, max_p + 1):
        m_pow = m_pow @ m_loop
        if p in power_set:
            traces[f"tr_p{p}"] = float(np.trace(m_pow))

    tr1 = traces.get("tr_p1", float(np.trace(m_loop)))
    # Normalized loop trace in [-1, 1] by exact nuclear norm (|Tr(P)| <= sum_i sigma_i = ||P||_*):
    # +1.0 on any PSD copy operator, -1.0 on any NSD suppressor, 0.0 on zero operator.
    rank_eff = _effective_rank(svs)
    nuclear_norm = float(np.sum(svs))
    loop_sign_ratio = float(tr1 / nuclear_norm) if nuclear_norm > 0.0 else 0.0
    loop_spectral_radius = float(np.max(np.abs(np.linalg.eigvals(m_loop)))) if m_loop.size else 0.0

    out: dict[str, Any] = {
        "n_hops": len(hops),
        "d_model": int(d_model),
        "hop_frob_norms": hop_norms,
        "path_frob": path_frob,
        "path_spectral_norm": float(svs[0]) if svs.size else 0.0,
        "normalized_gain": normalized_gain,
        "path_effective_rank": rank_eff,
        "top_singular_values": [float(x) for x in svs[:8]],
        "loop_traces": traces,
        "loop_sign_ratio": loop_sign_ratio,
        "loop_spectral_radius": loop_spectral_radius,
    }

    if reader is not None:
        r_mat = np.asarray(reader, dtype=np.float64)
        if r_mat.ndim != 2 or r_mat.shape[1] != d_model:
            raise ValueError(f"Reader shape {r_mat.shape} incompatible with d_model={d_model}")
        r_frob = float(np.linalg.norm(r_mat))
        if r_frob > 1e-30 and path_frob > 1e-30:
            # R P = (R Q_left) @ core @ Q_right.T  =>  ||R P||_F = ||(R Q_left) @ core||_F
            rp_core = (r_mat @ q_left) @ core
            rp_frob = float(np.linalg.norm(rp_core))
            # Isotropic null E[||R P||_F^2] = (1/D) ||R||_F^2 ||P||_F^2  => enrichment = D * ||RP||^2 / (||R||^2 ||P||^2)
            enrichment = float(d_model * (rp_frob ** 2) / ((r_frob ** 2) * (path_frob ** 2)))
            out["reader_path_frob"] = rp_frob
            out["reader_enrichment"] = enrichment
        else:
            out["reader_path_frob"] = 0.0
            out["reader_enrichment"] = 0.0
    return out


def balance_swiglu_for_quant(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    metric: str = "l2",
    clip_scale: float | None = 1e4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply exact function-preserving monomial scaling D in (R_{>0})^{d_ff} to (W_up, W_down).

    Transforms `W_up' = D W_up`, `W_down' = W_down D^{-1}` (leaving `W_gate` untouched), which is
    an exact mathematical identity for any gated MLP `W_down (act(W_gate x) * (W_up x))` while
    equalizing per-neuron scale between `W_up` and `W_down` prior to low-bit quantization.
    """
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Bad SwiGLU/GeGLU shapes: gate={wg.shape}, up={wu.shape}, down={wd.shape}")

    if metric == "l2":
        n_up = np.linalg.norm(wu, axis=1)
        n_down = np.linalg.norm(wd, axis=0)
    elif metric == "linf":
        n_up = np.max(np.abs(wu), axis=1)
        n_down = np.max(np.abs(wd), axis=0)
    else:
        raise ValueError(f"Unsupported metric {metric!r}; expected 'l2' or 'linf'")

    valid = (n_up > 1e-30) & (n_down > 1e-30)
    scales = np.ones_like(n_up)
    scales[valid] = np.sqrt(n_down[valid] / n_up[valid])
    if clip_scale is not None and clip_scale > 1.0:
        scales = np.clip(scales, 1.0 / float(clip_scale), float(clip_scale))

    wu_bal = wu * scales[:, None]
    wd_bal = wd / scales[None, :]
    imbalance = np.maximum(scales[valid], 1.0 / scales[valid]) if np.any(valid) else np.ones(1)
    stats = {
        "metric": metric,
        "median_imbalance_before": float(np.median(imbalance)),
        "p95_imbalance_before": float(np.percentile(imbalance, 95)),
        "max_imbalance_before": float(np.max(imbalance)),
        "frob_sum_before": float(np.sum(wu * wu) + np.sum(wd * wd)),
        "frob_sum_after": float(np.sum(wu_bal * wu_bal) + np.sum(wd_bal * wd_bal)),
    }
    return wg.copy(), wu_bal, wd_bal, stats


def simulate_affine_group_quant(
    mat: np.ndarray,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> np.ndarray:
    """Pure-CPU reference per-row group affine quantization + dequantization (matches MLX affine layout)."""
    w = np.asarray(mat, dtype=np.float64)
    rows, cols = w.shape
    gs = min(int(group_size), cols)
    if cols % gs != 0:
        raise ValueError(f"cols={cols} must be divisible by group_size={gs}")
    n_groups = cols // gs
    g = w.reshape(rows, n_groups, gs)
    qmax = float((1 << int(bits)) - 1)
    lo = np.min(g, axis=-1, keepdims=True)
    hi = np.max(g, axis=-1, keepdims=True)
    scale = np.maximum((hi - lo) / qmax, 1e-30)
    q = np.clip(np.round((g - lo) / scale), 0.0, qmax)
    deq = q * scale + lo
    return deq.reshape(rows, cols)
