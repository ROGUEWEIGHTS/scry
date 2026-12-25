# Depends on: typing, numpy, norm_fold.py, swiglu_tensor.py.
# Provides: pure-FP64 activation-conditioned 3-factor mlp_gauge, gate-weighted 3-site [SDW] F_theta, and target selectors.
"""Activation-conditioned 3D MLP tensor geometry bridging static weights and dynamic RMSNorm/gate sparsity."""

from __future__ import annotations

import numpy as np

from .norm_fold import effective_norm_scale
from .swiglu_tensor import entropic_scaling_f_theta


def cov_sqrt_factor(second_moment: np.ndarray, *, rank: int = 64, eig_floor: float = 1e-12) -> np.ndarray:
    """Return top-r Cholesky-like square-root factor S (D, r) with S S^T ~= E[x x^T]."""
    cov = np.asarray(second_moment, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Expected square second-moment matrix, got {cov.shape}")
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    r = min(int(rank), cov.shape[0])
    top_vals = np.maximum(evals[-r:][::-1], 0.0)
    top_vecs = evecs[:, -r:][:, ::-1]
    keep = top_vals > eig_floor * max(float(top_vals[0]) if r else 0.0, 1.0)
    if not np.any(keep):
        return np.zeros((cov.shape[0], 1), dtype=np.float64)
    return top_vecs[:, keep] * np.sqrt(top_vals[keep])[None, :]


def _summarize_vector(scores: np.ndarray, top_k: int = 64) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    n = int(s.size)
    k = min(int(top_k), n)
    order = np.argsort(-s, kind="stable")
    tot = float(np.sum(s))
    if n > 0 and tot > 1e-30:
        p = s[order] / tot
        pos = p[p > 0.0]
        erank = float(np.exp(-np.dot(pos, np.log(pos))))
        gini = float(1.0 - np.dot(2.0 * np.arange(n, dtype=np.float64) + 1.0, p) / float(n))
        top_share = float(np.sum(p[:k]))
    else:
        erank, gini, top_share = 0.0, 0.0, 0.0
    return {
        "d_ff": n,
        "mean": round(float(np.mean(s)) if n else 0.0, 6),
        "std": round(float(np.std(s)) if n else 0.0, 6),
        "effective_rank": round(erank, 4),
        "gini": round(gini, 4),
        "top_64_share": round(top_share, 4),
        "top_64_indices": [int(i) for i in order[:k]],
    }


def _effective_down(
    w_down: np.ndarray,
    *,
    post_norm: np.ndarray | None = None,
    inv_rms_post: float = 1.0,
    gemma_unit_offset: bool = False,
) -> np.ndarray:
    wd = np.asarray(w_down, dtype=np.float64)
    if post_norm is not None:
        s_post = effective_norm_scale(post_norm, gemma_unit_offset=gemma_unit_offset)
        wd = s_post[:, None] * wd
    return wd * float(inv_rms_post)


def conditioned_mlp_gauge(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    gate_rms: np.ndarray,
    cov_sqrt: np.ndarray,
    post_norm: np.ndarray | None = None,
    inv_rms_post: float = 1.0,
    gemma_unit_offset: bool = False,
    top_k: int = 64,
) -> tuple[np.ndarray, dict]:
    """Compute empirical-RMS & input-manifold conditioned 3-factor neuron scores."""
    wu = np.asarray(w_up, dtype=np.float64)
    a_g = np.asarray(gate_rms, dtype=np.float64)
    s_x = np.asarray(cov_sqrt, dtype=np.float64)
    if a_g.shape != (wu.shape[0],):
        raise ValueError(f"gate_rms shape {a_g.shape} != d_ff {(wu.shape[0],)}")
    if s_x.ndim != 2 or s_x.shape[0] != wu.shape[1]:
        raise ValueError(f"cov_sqrt shape {s_x.shape} incompatible with d_model {wu.shape[1]}")
    wd_eff = _effective_down(
        w_down, post_norm=post_norm, inv_rms_post=inv_rms_post, gemma_unit_offset=gemma_unit_offset
    )
    up_manifold_norm = np.linalg.norm(wu @ s_x, axis=1)
    down_eff_norm = np.linalg.norm(wd_eff, axis=0)
    scores = a_g * up_manifold_norm * down_eff_norm
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite conditioned_mlp_gauge scores")
    summary = _summarize_vector(scores, top_k=top_k)
    summary["inv_rms_post"] = round(float(inv_rms_post), 6)
    summary["gate_rms_erank"] = round(_summarize_vector(a_g, top_k=top_k)["effective_rank"], 4)
    return scores, summary


def _top_r_right(mat: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(mat, dtype=np.float64)
    n_rows, n_cols = w.shape
    r = min(int(rank), n_rows, n_cols)
    if max(n_rows, n_cols) <= 512 or n_rows <= n_cols:
        _, svals, vt = np.linalg.svd(w, full_matrices=False)
        u_r, s_top = vt[:r].T, svals[:r]
    else:
        evals, evecs = np.linalg.eigh(w.T @ w)
        u_r = evecs[:, -r:][:, ::-1]
        s_top = np.sqrt(np.maximum(evals[-r:][::-1], 0.0))
    return u_r, s_top, w @ u_r


def conditioned_swiglu_sdw(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    gate_rms: np.ndarray,
    cov_sqrt: np.ndarray,
    post_norm: np.ndarray | None = None,
    inv_rms_post: float = 1.0,
    gemma_unit_offset: bool = False,
    core_rank: int = 24,
    rel_eig_floor: float = 1e-3,
    power: float = 1.0,
) -> dict:
    """Build gate-weighted, manifold-conditioned 3-site SwiGLU core and run [SDW] F_theta."""
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    a_g = np.maximum(np.asarray(gate_rms, dtype=np.float64), 0.0)
    s_x = np.asarray(cov_sqrt, dtype=np.float64)
    wd_eff = _effective_down(
        w_down, post_norm=post_norm, inv_rms_post=inv_rms_post, gemma_unit_offset=gemma_unit_offset
    )
    # Weight each neuron slice symmetrically by a_j^(power/3) so C_{abc} = sum_j a_j^power * (g_j)(u_j)(d_j)
    # while keeping subspace extraction focused on actually active neurons!
    w_slice = a_g ** (float(power) / 3.0)
    wg_act = (wg @ s_x) * w_slice[:, None]
    wu_act = (wu @ s_x) * w_slice[:, None]
    wd_act = wd_eff.T * w_slice[:, None]

    r = min(int(core_rank), wg_act.shape[0], wg_act.shape[1], wd_act.shape[1])
    _, _, a_g_proj = _top_r_right(wg_act, r)
    _, _, a_u_proj = _top_r_right(wu_act, r)
    _, _, a_d_proj = _top_r_right(wd_act, r)
    core = np.einsum("ja,jb,jc->abc", a_g_proj, a_u_proj, a_d_proj, optimize=True)
    sdw = entropic_scaling_f_theta(core, rel_eig_floor=rel_eig_floor)
    sdw["core_rank"] = int(r)
    sdw["core_frob"] = round(float(np.linalg.norm(core)), 6)
    return sdw


def select_targets_by_gini(
    layer_scores: list[np.ndarray], *, k_per_layer: int = 64, top_layers: int = 3
) -> tuple[dict[int, list[int]], list[int]]:
    """Select top_layers by Gini concentration, then top k_per_layer neurons per layer."""
    ginis = [(_summarize_vector(s, top_k=k_per_layer)["gini"], idx) for idx, s in enumerate(layer_scores)]
    ginis.sort(key=lambda x: (-x[0], x[1]))
    chosen = [idx for _, idx in ginis[:top_layers]]
    targets = {
        idx: [int(i) for i in np.argsort(-layer_scores[idx], kind="stable")[:k_per_layer]]
        for idx in chosen
    }
    return targets, chosen


def select_targets_global(
    layer_scores: list[np.ndarray], *, global_k: int = 192
) -> dict[int, list[int]]:
    """Pool scores across all layers and select the global top global_k neurons."""
    flat = []
    for l_idx, s in enumerate(layer_scores):
        for n_idx, val in enumerate(s):
            flat.append((float(val), l_idx, n_idx))
    flat.sort(key=lambda x: (-x[0], x[1], x[2]))
    targets: dict[int, list[int]] = {}
    for _, l_idx, n_idx in flat[:global_k]:
        targets.setdefault(l_idx, []).append(int(n_idx))
    return targets
