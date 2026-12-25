# Depends on: pathlib, sys, typing, numpy, toolkit/xray_core.py, stretch_radar/metrics.py, arch_law/interventions.py, round3a_retrieval/eval_helpers.py, vo_precond.py.
# Provides: gauge comparison metrics, compact gauge-invariant OV/QK 3D tensor X-ray, and composite bus coupling.
"""Gauge-invariance diagnostics and compact-factor composite OV/QK 3D tensor invariants."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


from .circuit_extras import product_norm
from .diagnostics import scaling_status  # noqa: E402
from .eval_helpers import static_cliff_team  # noqa: E402
from .interventions import haar_stiefel  # noqa: E402
from .metrics import ScalingOptions  # noqa: E402
from .xray_core import analyze_layer_qo, build_kv_budget_mask, scan_bus_coupling  # noqa: E402, F401


def jaccard_sets(a: Sequence[int], b: Sequence[int]) -> float:
    """Jaccard overlap |A cap B| / |A cup B| for two head-index lists."""
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / len(sa | sb))


def mask_jaccard(mask_a: Sequence[Sequence[int]], mask_b: Sequence[Sequence[int]]) -> float:
    """Jaccard overlap of two binary (n_layers, n_kv) KV-budget masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = int(np.sum(a | b))
    if union == 0:
        return 1.0
    return float(np.sum(a & b) / union)


def subspace_overlap(
    u_ref: np.ndarray,
    u_new: np.ndarray,
    r_rot: np.ndarray | None = None,
) -> dict:
    """Principal cosines between `r_rot @ u_ref` (or `u_ref`) and `u_new`."""
    target = (np.asarray(r_rot, dtype=np.float64) @ u_ref) if r_rot is not None else np.asarray(u_ref, dtype=np.float64)
    s = np.linalg.svd(target.T @ np.asarray(u_new, dtype=np.float64), compute_uv=False)
    cos = np.clip(s, 0.0, 1.0)
    return {
        "principal_cosines": [round(float(c), 6) for c in cos],
        "mean_cos": float(np.mean(cos)) if cos.size else None,
        "min_cos": float(np.min(cos)) if cos.size else None,
        "max_cos": float(np.max(cos)) if cos.size else None,
    }


def _top_left_basis_from_factors(mat: np.ndarray, rank: int) -> np.ndarray:
    """Top-`rank` left singular vectors of wide/tall factor matrix `mat` (D, M) in FP64."""
    d, m = mat.shape
    gram = mat.T @ mat if m <= d else mat @ mat.T
    size = len(gram)
    if size >= 512 and rank * 4 < size:
        try:
            vals, vecs = eigsh(gram, k=rank, which="LA", tol=1e-12,
                               v0=np.random.default_rng(0).standard_normal(size))
        except (ArpackNoConvergence, RuntimeError):
            vals, vecs = np.linalg.eigh(gram)
    else:
        vals, vecs = np.linalg.eigh(gram)
    order = np.argsort(vals)[::-1][:rank]
    # Forming a Gram squares singular values. Reject eigenvalues below its resolution.
    order = order[vals[order] > vals.max() * max(d, m) * np.finfo(float).eps]
    if m <= d:
        return np.linalg.qr(mat @ vecs[:, order], mode="reduced")[0]
    return np.ascontiguousarray(vecs[:, order])


def _compress_heads(core, a, b, rank):
    """Use the original head Gram for HOSVD, before truncating either residual axis."""
    heads, groups = len(a), len(b)
    if rank >= heads:
        return core
    width = heads // groups
    gram = np.empty((heads, heads))
    for i in range(heads):
        for g in range(i // width + 1):
            start, stop = g * width, min((g + 1) * width, i + 1)
            cross_b = b[i // width].T @ b[g]
            # <A_i B_i.T, A_j B_j.T> = <A_i (B_i.T B_j), A_j>.
            gram[i, start:stop] = np.einsum("dk,hdk->h", a[i] @ cross_b, a[start:stop])
            gram[start:stop, i] = gram[i, start:stop]
    _, vectors = np.linalg.eigh(gram)
    return np.tensordot(vectors[:, -rank:].T, core, axes=(1, 0))


def _compact_bilinear_hosvd_core(
    a_heads: np.ndarray,
    b_groups: np.ndarray,
    r1: int,
    r2: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact HOSVD core of T[h] = A[h] @ B[g(h)]^T (H, D, D) via compact factor Gram matrices."""
    n_heads, d_model, d_h = a_heads.shape
    n_kv = b_groups.shape[0]
    gs = n_heads // n_kv

    b_sqrt_list = []
    b_gram_list = []
    for g in range(n_kv):
        gb = b_groups[g].T @ b_groups[g]
        gb = 0.5 * (gb + gb.T)
        b_gram_list.append(gb)
        w, v = np.linalg.eigh(gb)
        b_sqrt_list.append(v * np.sqrt(np.maximum(w, 0.0))[None, :])

    a_weighted = np.empty((d_model, n_heads * d_h), dtype=np.float64)
    for h in range(n_heads):
        a_weighted[:, h * d_h : (h + 1) * d_h] = a_heads[h] @ b_sqrt_list[h // gs]
    u1 = _top_left_basis_from_factors(a_weighted, r1)
    del a_weighted

    b_weighted = np.empty((d_model, n_kv * d_h), dtype=np.float64)
    head_full_e = np.empty(n_heads, dtype=np.float64)
    for g in range(n_kv):
        ga_sum = np.zeros((d_h, d_h), dtype=np.float64)
        for r in range(gs):
            h = g * gs + r
            ga = a_heads[h].T @ a_heads[h]
            ga_sum += ga
            norm = product_norm(a_heads[h], b_groups[g], b_gram_list[g])
            noise = np.finfo(float).eps * d_model * np.trace(ga) * np.trace(b_gram_list[g])
            if noise > 0 and noise >= norm**2:
                raise ValueError("Unresolved factor cancellation in composite Grams")
            head_full_e[h] = norm**2
        ga_sum = 0.5 * (ga_sum + ga_sum.T)
        w, v = np.linalg.eigh(ga_sum)
        b_weighted[:, g * d_h : (g + 1) * d_h] = b_groups[g] @ (v * np.sqrt(np.maximum(w, 0.0))[None, :])
    u2 = _top_left_basis_from_factors(b_weighted, r2)
    del b_weighted

    proj_b = [u2.T @ b_groups[g] for g in range(n_kv)]
    core = np.empty((n_heads, u1.shape[1], u2.shape[1]), dtype=np.float64)
    for h in range(n_heads):
        core[h] = (u1.T @ a_heads[h]) @ proj_b[h // gs].T
    return core, u1, u2, head_full_e


def _orient_right(qb, singular, vt):
    """Pair draws across equivalent factorizations in fixed residual coordinates.

    Inside a numerically repeated nonzero singular space, use projections
    of coordinate axes, greedily choosing the largest remaining projection.
    This changes paired samples for repeated values, not the Haar null law
    for exact ties. Numerical clusters introduce backward error at gap scale.
    """
    tol = 64 * np.finfo(float).eps * singular[0]
    right = qb @ vt.T
    start = 0
    while start < len(singular) and singular[start] > tol:
        stop = start + 1
        while stop < len(singular) and singular[start] - singular[stop] <= tol:
            stop += 1
        block = right[:, start:stop]
        if stop == start + 1:
            col = np.abs(block[:, 0])
            pivot = np.flatnonzero(col >= col.max() * (1 - 1e-12))[0]
            if block[pivot, 0] < 0:
                vt[start] *= -1
        else:
            residual = block.copy()
            rows = []
            for _ in range(stop - start):
                norms = np.linalg.norm(residual, axis=1)
                pivot = np.flatnonzero(norms >= norms.max() * (1 - 1e-12))[0]
                axis = residual[pivot] / norms[pivot]
                rows.append(axis)
                residual -= np.outer(residual @ axis, axis)
            vt[start:stop] = np.array(rows) @ vt[start:stop]
        start = stop


def _fit_composite(core, solver):
    if not np.any(core):
        return {"tensor_cond": None, "converged": False, "iterations": 0,
                "stopped_reason": "empty_core", "warning": "zero_projected_energy",
                "objective_stationary": False, "next_step_log_stretch": None}
    return solver.fit(core, core.shape)


def analyze_composite_bilinear(
    a_heads: np.ndarray,
    b_groups: np.ndarray,
    core_shape: tuple[int, int, int] | None = None,
    subspace_k: int = 8,
    seed: int = 2026,
    *,
    orient_right_vectors: bool = False,
    unit_normalize: bool = False,
    min_team_size: int = 3,
    solver: ScalingOptions = ScalingOptions(),
) -> tuple[dict, np.ndarray]:
    """Compact OV or QK scan. When unit_normalize=True, scales each M_h to unit Frobenius norm."""
    a_arr = np.asarray(a_heads, dtype=np.float64)
    b_arr = np.asarray(b_groups, dtype=np.float64)
    n_heads, d_model, d_h = a_arr.shape
    n_kv = b_arr.shape[0]
    if (n_heads < 4 or not n_kv or n_heads % n_kv or b_arr.shape[1:] != (d_model, d_h)
            or d_h > d_model or subspace_k < 0 or (core_shape and min(core_shape) < 1)):
        raise ValueError("Expected >=4 heads, compatible grouped factors, D >= head width and valid ranks")
    gs = n_heads // n_kv
    for factors in (a_arr, b_arr):
        peaks = np.max(np.abs(factors), axis=(1, 2))
        if not np.all((peaks == 0) | ((peaks >= 1e-60) & (peaks <= 1e60))):
            raise ValueError("Expected finite factors within composite Gram scale range")
    # An exactly zero operator contributes no energy to either unfolding.
    # Remove both disjoint-channel and exact cancellation nulls before
    # forming weighted Gram factors, without mutating the supplied arrays.
    nulls = [h for h,a in enumerate(a_arr)
             if not np.any(a.any(axis=0) & b_arr[h//gs].any(axis=0))
             or (d_model <= 64 and product_norm(a,b_arr[h//gs]) == 0.)]
    if nulls and unit_normalize:
        raise ValueError("Cannot normalize a zero operator")
    if nulls:
        a_arr = a_arr.copy()
        a_arr[nulls] = 0.
    if unit_normalize:
        # Exact gauge-invariant scaling: ||A_h B_{g(h)}^T||_F = sqrt(<A_h^T A_h, B_{g(h)}^T B_{g(h)}>).
        b_grams = [b_arr[g].T @ b_arr[g] for g in range(n_kv)]
        a_normed = a_arr.copy()
        for h in range(n_heads):
            nrm = product_norm(a_arr[h], b_arr[h // gs], b_grams[h // gs])
            noise = np.finfo(float).eps * d_model * np.sum(a_arr[h]**2) * np.trace(b_grams[h // gs])
            if noise > 0 and noise >= nrm**2:
                raise ValueError("Cancelling factors cannot define a unit composite")
            if nrm > 0:
                a_normed[h] /= nrm
        a_arr = a_normed
    r0, r1, r2 = core_shape or (min(n_heads, 32), min(d_model, 32), min(d_model, 32))

    core, _, _, head_full_e = _compact_bilinear_hosvd_core(a_arr, b_arr, r1=r1, r2=r2)
    raw_core = _compress_heads(core, a_arr, b_arr, r0)
    raw_res = _fit_composite(raw_core, solver)
    raw_cond = raw_res["tensor_cond"]

    rng = np.random.default_rng(seed)
    a_rot = np.empty_like(a_arr)
    b_rot = np.empty_like(b_arr)
    sv_top1, sv_frob = [], []
    r_b_list = []
    for g in range(n_kv):
        qb, rb = np.linalg.qr(b_arr[g], mode="reduced")
        b_rot[g] = qb
        r_b_list.append(rb)
    for h in range(n_heads):
        g = h // gs
        ra = np.linalg.qr(a_arr[h], mode="r")
        _, s_h, vt_h = np.linalg.svd(ra @ r_b_list[g].T, full_matrices=False)
        sv_top1.append(float(s_h[0]))
        sv_frob.append(float(np.linalg.norm(s_h)))
        q_rand = haar_stiefel(d_model, s_h.size, rng)
        if orient_right_vectors:
            _orient_right(b_rot[g], s_h, vt_h)
        a_rot[h] = (q_rand * s_h[None, :]) @ vt_h
    del r_b_list, qb, q_rand

    rot_core, _, _, _ = _compact_bilinear_hosvd_core(a_rot, b_rot, r1=r1, r2=r2)
    rot_core = _compress_heads(rot_core, a_rot, b_rot, r0)
    del a_rot, b_rot
    rot_res = _fit_composite(rot_core, solver)
    rot_cond = rot_res["tensor_cond"]
    scaling = scaling_status(raw_res, rot_res)

    core_e = np.sum(core ** 2, axis=(1, 2))
    ret = np.divide(core_e, head_full_e, out=np.zeros_like(core_e), where=head_full_e > 0)
    cliff_team, cliff_nonteam, cliff_ratio = static_cliff_team(ret, min_k=min_team_size)

    u_team = np.empty((d_model, 0))
    if subspace_k:
        team_factors = []
        for h in cliff_team:
            g = h // gs
            gb = b_arr[g].T @ b_arr[g]
            w, v = np.linalg.eigh(0.5 * (gb + gb.T))
            team_factors.append(a_arr[h] @ (v * np.sqrt(np.maximum(w, 0.0))[None, :]))
        u_team = _top_left_basis_from_factors(np.concatenate(team_factors, axis=1), subspace_k)

    return {
        "scaling": scaling,
        "rotation_control": "oriented_right" if orient_right_vectors else "legacy",
        "unit_normalized": bool(unit_normalize),
        "raw_cond": raw_cond,
        "rot_m1_cond": rot_cond,
        "m1_collapse": raw_cond / rot_cond if raw_cond and rot_cond else None,
        "retention": [float(x) for x in ret],
        "cliff_team_heads": cliff_team,
        "cliff_nonteam_heads": cliff_nonteam,
        "cliff_ratio": float(cliff_ratio),
        "head_sv_top1": sv_top1,
        "head_frob": sv_frob,
    }, u_team


def ov_factors_from_weights(
    w_v: np.ndarray,
    w_o: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return compact factors (A_heads, B_groups) for M_{OV,h} = W_{O,h} W_{V,g(h)}."""
    wo = np.asarray(w_o, dtype=np.float64)
    wv = np.asarray(w_v, dtype=np.float64)
    d_model = wo.shape[0]
    d_h = wo.shape[1] // n_heads
    a_heads = wo.reshape(d_model, n_heads, d_h).transpose(1, 0, 2)
    b_groups = wv.reshape(n_kv_heads, d_h, d_model).transpose(0, 2, 1)
    return np.ascontiguousarray(a_heads), np.ascontiguousarray(b_groups)


def qk_factors_from_weights(
    w_q: np.ndarray,
    w_k: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return compact factors (A_heads, B_groups) for M_{QK,h} = W_{Q,h}^T W_{K,g(h)}."""
    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    d_model = wq.shape[1]
    d_h = wq.shape[0] // n_heads
    a_heads = wq.reshape(n_heads, d_h, d_model).transpose(0, 2, 1)
    b_groups = wk.reshape(n_kv_heads, d_h, d_model).transpose(0, 2, 1)
    return np.ascontiguousarray(a_heads), np.ascontiguousarray(b_groups)


def composite_bus_enrichment(
    u_src: np.ndarray,
    a_dst_heads: np.ndarray,
    b_dst_groups: np.ndarray,
    side: str = "right",
) -> float | None:
    """Gauge-invariant enrichment of `u_src` into downstream composite M_h = A_h B_{g(h)}^T."""
    u = np.asarray(u_src, dtype=np.float64)
    a_arr = np.asarray(a_dst_heads, dtype=np.float64)
    b_arr = np.asarray(b_dst_groups, dtype=np.float64)
    n_heads, d_model, _ = a_arr.shape
    n_kv = b_arr.shape[0]
    from .diagnostics import require_basis
    if not n_kv or n_heads % n_kv or b_arr.shape[1:] != a_arr.shape[1:]:
        raise ValueError("Incompatible grouped factors")
    require_basis(u)
    gs = n_heads // n_kv
    k = u.shape[1]
    if not k:
        return None

    total = projected = 0.
    for g in range(n_kv):
        b = b_arr[g]
        gb = b.T @ b
        b_u = u.T @ b
        gb_u = b_u.T @ b_u
        for a in a_arr[g*gs:(g+1)*gs]:
            total = math.hypot(total, product_norm(a, b, gb))
            if side == "right":
                norm = product_norm(a, b_u, gb_u)
            elif side == "left":
                norm = product_norm(u.T @ a, b, gb)
            else:
                raise ValueError(f"Unknown side={side!r}")
            projected = math.hypot(projected, norm)
    return (projected / total)**2 * d_model / k if total else None
