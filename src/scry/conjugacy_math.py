# Depends on: math, typing, numpy.
# Provides: bilateral Procrustes operator equivalence, same-basis orthogonal conjugacy alignment (U T1 U^T), and cross-depth attention primitive counting.
"""Basis-free bilateral and orthogonal-conjugacy operator equivalence for attention and Jacobian maps."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def operator_singular_values(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Exact singular values of T = left.T @ right via compact QR without forming D x D matrices."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Expected matching 2D factor shapes (r, D), got {a.shape} and {b.shape}")
    ra = np.linalg.qr(a.T, mode="r")
    rb = np.linalg.qr(b.T, mode="r")
    return np.linalg.svd(ra @ rb.T, compute_uv=False)


def bilateral_singular_cosine(s1: np.ndarray, s2: np.ndarray) -> float | None:
    """Exact supremum of <U_L T1 U_R^T, T2> / (||T1||_F ||T2||_F) via von Neumann trace inequality."""
    a = np.sort(np.asarray(s1, dtype=np.float64))[::-1]
    b = np.sort(np.asarray(s2, dtype=np.float64))[::-1]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-30 or nb <= 1e-30:
        return None
    k = min(a.size, b.size)
    return float(np.clip(np.dot(a[:k], b[:k]) / (na * nb), -1.0, 1.0))


def bilateral_operator_cosine(
    left1: np.ndarray, right1: np.ndarray, left2: np.ndarray, right2: np.ndarray
) -> float | None:
    """Exact bilateral orthogonal Procrustes cosine between T1 = left1.T @ right1 and T2 = left2.T @ right2."""
    return bilateral_singular_cosine(operator_singular_values(left1, right1), operator_singular_values(left2, right2))


def compact_endomorphism(left: np.ndarray, right: np.ndarray, *, max_rank: int | None = None) -> dict:
    """Compress low-rank T = left.T @ right into its exact active-span core M (r x r) and spectral cache."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Incompatible factor shapes {a.shape} vs {b.shape}")
    # Joint span S = span(A^T, B^T) in R^D has dim <= 2 * r_head.
    stacked = np.hstack((a.T, b.T))
    q_basis, r_mat = np.linalg.qr(stacked, mode="reduced")
    h = a.shape[0]
    ra, rb = r_mat[:, :h], r_mat[:, h:]
    core = ra @ rb.T
    if max_rank is not None and core.shape[0] > max_rank:
        # Preserve top energy directions of the joint core when capping very wide heads.
        gram = core @ core.T + core.T @ core
        _, evecs = np.linalg.eigh(gram)
        u_top = evecs[:, -max_rank:]
        core = u_top.T @ core @ u_top
    frob = float(np.linalg.norm(core))
    if frob <= 1e-14 * max(float(np.linalg.norm(ra)) * float(np.linalg.norm(rb)), 1e-30):
        z1 = np.zeros(1, dtype=np.float64)
        z11 = np.zeros((1, 1), dtype=np.float64)
        return dict(core=z11, frob=0.0, svals=z1, u_left=np.eye(1), sym_eigs=z1, sym_vecs=np.eye(1),
                    skew_in_sym=z11, skew_svals=z1, rank=0)
    unit_core = core / frob
    sym, skew = 0.5 * (unit_core + unit_core.T), 0.5 * (unit_core - unit_core.T)
    sym_eigs, sym_vecs = np.linalg.eigh(sym)
    idx = np.argsort(-sym_eigs)
    sym_eigs, sym_vecs = sym_eigs[idx], sym_vecs[:, idx]
    u_left, svals, _ = np.linalg.svd(unit_core, full_matrices=False)
    return dict(
        core=unit_core, frob=frob, svals=svals, u_left=u_left,
        sym_eigs=sym_eigs, sym_vecs=sym_vecs, skew_in_sym=sym_vecs.T @ skew @ sym_vecs,
        skew_svals=np.linalg.svd(skew, compute_uv=False), rank=int(unit_core.shape[0]),
    )


def _pad_sorted(vec: np.ndarray, size: int) -> np.ndarray:
    if vec.size >= size:
        return vec[:size]
    out = np.zeros(size, dtype=np.float64)
    out[: vec.size] = vec
    return out


def conjugacy_upper_bound(core1: dict, core2: dict) -> float | None:
    """Exact upper bound on max_{U in O(D)} <U T1 U^T, T2> / (||T1|| ||T2||) via sym/skew splitting."""
    if core1["frob"] <= 0.0 or core2["frob"] <= 0.0:
        return None
    r = max(core1["rank"], core2["rank"])
    # Symmetric eigenvalues can be negative: sort full length-r spectra descending (including padded zeros).
    e1 = np.sort(np.pad(core1["sym_eigs"], (0, r - core1["sym_eigs"].size)))[::-1]
    e2 = np.sort(np.pad(core2["sym_eigs"], (0, r - core2["sym_eigs"].size)))[::-1]
    k1 = _pad_sorted(core1["skew_svals"], r)
    k2 = _pad_sorted(core2["skew_svals"], r)
    return float(np.clip(np.dot(e1, e2) + np.dot(k1, k2), -1.0, 1.0))


def _polar(mat: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(mat, full_matrices=False)
    return u @ vt


def _refine_orthogonal_conjugacy(
    m1: np.ndarray, m2: np.ndarray, v_init: np.ndarray, *, max_iter: int = 25, tol: float = 1e-8
) -> tuple[np.ndarray, float]:
    """Monotone polar-projection ascent on O(r) for f(V) = <V M1 V^T, M2>."""
    v = v_init.copy()
    score = float(np.sum((v @ m1 @ v.T) * m2))
    step = 1.0
    for _ in range(max_iter):
        grad = m2 @ v @ m1.T + m2.T @ v @ m1
        improved = False
        for alpha in (step, 0.5 * step, 0.2 * step, 0.05 * step):
            cand = _polar(v + alpha * grad)
            cand_score = float(np.sum((cand @ m1 @ cand.T) * m2))
            if cand_score > score + 1e-12:
                delta = cand_score - score
                v, score = cand, cand_score
                step = min(2.0, alpha * 1.25)
                improved = True
                if delta < tol:
                    return v, score
                break
        if not improved:
            # Direct Frank-Wolfe polar jump on gradient as final check
            cand = _polar(grad)
            cand_score = float(np.sum((cand @ m1 @ cand.T) * m2))
            if cand_score > score + tol:
                v, score = cand, cand_score
            else:
                break
    return v, score


def _pad_square(mat: np.ndarray, size: int) -> np.ndarray:
    if mat.shape[0] == size:
        return mat
    out = np.zeros((size, size), dtype=np.float64)
    out[: mat.shape[0], : mat.shape[1]] = mat
    return out


def align_conjugacy_cores(
    core1: dict, core2: dict, *, max_iter: int = 25, tol: float = 1e-8, refine: bool = True, restart: bool = True
) -> dict:
    """Compute bilateral cosine, exact conjugacy upper bound, and realized O(D) conjugacy cosine."""
    if core1["frob"] <= 0.0 or core2["frob"] <= 0.0:
        return {"conjugacy_cosine": None, "bilateral_cosine": None, "upper_bound": None}
    bilat = bilateral_singular_cosine(core1["svals"], core2["svals"])
    ub = conjugacy_upper_bound(core1, core2)
    r = max(core1["rank"], core2["rank"])
    m1 = _pad_square(core1["core"], r)
    m2 = _pad_square(core2["core"], r)

    # Candidate 1: Exact Perron-Frobenius sign synchronization in symmetric eigenbasis.
    if core1["rank"] == core2["rank"]:
        e1, e2 = core1["sym_vecs"], core2["sym_vecs"]
        k1, k2 = core1["skew_in_sym"], core2["skew_in_sym"]
        u1, u2 = core1["u_left"], core2["u_left"]
    else:
        _, e1 = np.linalg.eigh(0.5 * (m1 + m1.T))
        _, e2 = np.linalg.eigh(0.5 * (m2 + m2.T))
        e1, e2 = e1[:, ::-1], e2[:, ::-1]
        k1 = e1.T @ (0.5 * (m1 - m1.T)) @ e1
        k2 = e2.T @ (0.5 * (m2 - m2.T)) @ e2
        u1, _, _ = np.linalg.svd(m1)
        u2, _, _ = np.linalg.svd(m2)

    sync = k1 * k2
    _, s_vecs = np.linalg.eigh(sync)
    signs = np.where(s_vecs[:, -1] >= 0.0, 1.0, -1.0)
    starts = [(e2 * signs[None, :]) @ e1.T, e2 @ e1.T, u2 @ u1.T]

    best_v, best_score = starts[0], -2.0
    for v0 in starts:
        sc = float(np.sum((v0 @ m1 @ v0.T) * m2))
        if sc > best_score:
            best_v, best_score = v0, sc
    if refine and best_score < ub - 1e-6:
        best_v, best_score = _refine_orthogonal_conjugacy(m1, m2, best_v, max_iter=max_iter, tol=tol)
        # Escape saddle points (e.g., pure skew-symmetric 2x2 block flips) with a deterministic restart.
        if restart and best_score < ub - 1e-3:
            rng_s = np.random.default_rng(r * 131 + 17)
            v_alt = _polar(best_v + 0.35 * rng_s.standard_normal((r, r)))
            v_alt, sc_alt = _refine_orthogonal_conjugacy(m1, m2, v_alt, max_iter=max_iter, tol=tol)
            if sc_alt > best_score:
                best_v, best_score = v_alt, sc_alt

    return {
        "conjugacy_cosine": float(np.clip(best_score, -1.0, 1.0)),
        "bilateral_cosine": bilat,
        "upper_bound": ub,
    }


def conjugacy_operator_cosine(
    left1: np.ndarray, right1: np.ndarray, left2: np.ndarray, right2: np.ndarray, *, max_rank: int | None = None
) -> dict:
    """Exact compact-span conjugacy & bilateral equivalence between T1 = left1.T @ right1 and T2 = left2.T @ right2."""
    c1 = compact_endomorphism(left1, right1, max_rank=max_rank)
    c2 = compact_endomorphism(left2, right2, max_rank=max_rank)
    return align_conjugacy_cores(c1, c2)


def alternating_bilateral_procrustes(
    t1: np.ndarray, t2: np.ndarray, *, max_iter: int = 30, tol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Solve max_{U_L, U_R orthogonal} <U_L t2 U_R^T, t1> / (||t1|| ||t2||) via SVD exact alignment."""
    a = np.asarray(t1, dtype=np.float64)
    b = np.asarray(t2, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-30 or nb <= 1e-30:
        return np.eye(a.shape[0]), np.eye(a.shape[1]), None
    # Exact global optimum of bilateral orthogonal Procrustes is given directly by the SVDs!
    ua, sa, vta = np.linalg.svd(a, full_matrices=False)
    ub, sb, vtb = np.linalg.svd(b, full_matrices=False)
    u_l = ua @ ub.T
    u_r = vta.T @ vtb
    score = float(np.clip(np.sum((u_l @ b @ u_r.T) * a) / (na * nb), -1.0, 1.0))
    return u_l, u_r, score


def _connected_components(adj: np.ndarray) -> list[list[int]]:
    n, visited, clusters = adj.shape[0], np.zeros(adj.shape[0], dtype=bool), []
    for i in range(n):
        if visited[i]:
            continue
        stack, comp = [i], []
        visited[i] = True
        while stack:
            node = stack.pop()
            comp.append(node)
            for nb in np.flatnonzero(adj[node] & (~visited)):
                visited[nb] = True
                stack.append(int(nb))
        clusters.append(sorted(comp))
    return clusters


def _average_linkage_clusters(sim: np.ndarray, threshold: float) -> list[list[int]]:
    """Deterministic greedy average-linkage agglomerative clustering stopping at threshold."""
    clusters = [[i] for i in range(sim.shape[0])]
    while len(clusters) > 1:
        best_val, best_pair = -2.0, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                val = float(np.mean(sim[np.ix_(clusters[i], clusters[j])]))
                if val > best_val:
                    best_val, best_pair = val, (i, j)
        if best_pair is None or best_val < threshold:
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters.pop(j))
    return clusters


def random_operator_conjugacy_null(
    d_model: int, head_dim: int, *, n_ops: int = 10, seed: int = 2026, max_rank: int | None = None
) -> list[float]:
    """Calibrated random-operator null distribution of pairwise conjugacy cosines at matched (d_model, head_dim)."""
    rng = np.random.default_rng(seed)
    cores = [compact_endomorphism(rng.standard_normal((head_dim, d_model)),
                                  rng.standard_normal((head_dim, d_model)), max_rank=max_rank)
             for _ in range(n_ops)]
    return [
        res["conjugacy_cosine"]
        for i in range(n_ops) for j in range(i + 1, n_ops)
        if (res := align_conjugacy_cores(cores[i], cores[j], max_iter=15))["conjugacy_cosine"] is not None
    ]


def count_distinct_primitives(
    sim_matrix: np.ndarray,
    *,
    thresholds: Sequence[float] = (0.7, 0.8, 0.9),
    null_scores: Sequence[float] | None = None,
) -> dict:
    """Count distinct basis-aligned primitives across thresholds with optional random-operator null."""
    sim = np.asarray(sim_matrix, dtype=np.float64)
    n = int(sim.shape[0])
    if sim.ndim != 2 or sim.shape != (n, n):
        raise ValueError(f"Expected square similarity matrix, got {sim.shape}")
    tri = sim[np.triu_indices(n, k=1)] if n > 1 else np.array([], dtype=np.float64)
    null_arr = np.asarray(null_scores, dtype=np.float64) if null_scores is not None else np.array([], dtype=np.float64)
    null_p95 = float(np.quantile(null_arr, 0.95)) if null_arr.size else None
    null_max = float(np.max(null_arr)) if null_arr.size else None
    null_mean = float(np.mean(null_arr)) if null_arr.size else None

    curve = []
    for tau in thresholds:
        t = float(tau)
        adj = sim >= (t - 1e-12)
        np.fill_diagonal(adj, True)
        cc = _connected_components(adj)
        avg = _average_linkage_clusters(sim, t) if n <= 256 else cc
        curve.append(dict(
            tau=t, n_primitives_connected=len(cc), n_primitives_avg_linkage=len(avg),
            compression_ratio=round(len(avg) / float(n), 4) if n else 1.0,
            largest_cluster_size=max((len(c) for c in avg), default=0),
            pairs_above_tau=int(np.sum(tri >= t - 1e-12)),
            above_null_p95_pairs=int(np.sum(tri > null_p95)) if null_p95 is not None else None,
        ))
    return dict(
        n_operators=n, total_pairs=int(tri.size),
        pair_mean=round(float(np.mean(tri)), 4) if tri.size else 0.0,
        pair_max=round(float(np.max(tri)), 4) if tri.size else 0.0,
        null_baseline=dict(
            n_null_pairs=int(null_arr.size),
            mean=round(null_mean, 4) if null_mean is not None else None,
            p95=round(null_p95, 4) if null_p95 is not None else None,
            max=round(null_max, 4) if null_max is not None else None,
        ),
        curve=curve,
    )


def analyze_depth_conjugacy(
    layers: Sequence[int],
    head_cores: dict[int, tuple[list[dict], list[dict]]],
    *,
    thresholds: Sequence[float] = (0.7, 0.8, 0.9),
    d_model: int | None = None,
    head_dim: int | None = None,
    seed: int = 2026,
    refine_cutoff: float = 0.65,
    max_rank: int | None = None,
) -> dict:
    """Compute cross-depth conjugacy & bilateral head matches plus primitive counts for QK, OV, and joint."""
    flat_qk, flat_ov, labels = [], [], []
    for layer in layers:
        qk_list, ov_list = head_cores[layer]
        for h in range(len(qk_list)):
            labels.append((int(layer), int(h)))
            flat_qk.append(qk_list[h])
            flat_ov.append(ov_list[h])
    n = len(labels)
    sim_qk, sim_ov = np.eye(n, dtype=np.float64), np.eye(n, dtype=np.float64)
    bilat_qk, bilat_ov = np.eye(n, dtype=np.float64), np.eye(n, dtype=np.float64)
    eff_cutoff = min(refine_cutoff, min(thresholds) - 0.05) if thresholds else refine_cutoff
    iters = 8 if n > 64 else 25
    do_restart = n <= 64

    for i in range(n):
        for j in range(i + 1, n):
            for cores, s_mat, b_mat in ((flat_qk, sim_qk, bilat_qk), (flat_ov, sim_ov, bilat_ov)):
                ub = conjugacy_upper_bound(cores[i], cores[j])
                bc = bilateral_singular_cosine(cores[i]["svals"], cores[j]["svals"])
                b_mat[i, j] = b_mat[j, i] = 0.0 if bc is None else bc
                if ub is None:
                    c_val = 0.0
                else:
                    init_res = align_conjugacy_cores(cores[i], cores[j], refine=False)
                    c_val = init_res["conjugacy_cosine"] or 0.0
                    if ub >= eff_cutoff and c_val < ub - 1e-4 and (n <= 64 or c_val >= 0.45):
                        ref_res = align_conjugacy_cores(
                            cores[i], cores[j], max_iter=iters, refine=True, restart=do_restart
                        )
                        c_val = max(c_val, ref_res["conjugacy_cosine"] or 0.0)
                s_mat[i, j] = s_mat[j, i] = c_val

    sim_joint = np.minimum(sim_qk, sim_ov)
    null_scores = None
    if d_model is not None and head_dim is not None:
        null_scores = random_operator_conjugacy_null(
            d_model, head_dim, n_ops=8, seed=seed + 77, max_rank=max_rank
        )

    # Top cross-layer conjugated pairs (source layer < target layer)
    top_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i][0] == labels[j][0]:
                continue
            top_pairs.append(dict(
                source_layer=labels[i][0], source_head=labels[i][1],
                target_layer=labels[j][0], target_head=labels[j][1],
                joint_conjugacy=round(float(sim_joint[i, j]), 4),
                qk_conjugacy=round(float(sim_qk[i, j]), 4), ov_conjugacy=round(float(sim_ov[i, j]), 4),
                qk_bilateral=round(float(bilat_qk[i, j]), 4), ov_bilateral=round(float(bilat_ov[i, j]), 4),
            ))
    top_pairs.sort(key=lambda x: (-x["joint_conjugacy"], -x["qk_conjugacy"]))

    return dict(
        n_layers=len(layers), n_total_heads=n, thresholds=[float(t) for t in thresholds],
        primitives={
            "joint": count_distinct_primitives(sim_joint, thresholds=thresholds, null_scores=null_scores),
            "qk": count_distinct_primitives(sim_qk, thresholds=thresholds, null_scores=null_scores),
            "ov": count_distinct_primitives(sim_ov, thresholds=thresholds, null_scores=null_scores),
        },
        bilateral_mean={
            "qk": round(float(np.mean(bilat_qk[np.triu_indices(n, 1)])), 4) if n > 1 else 0.0,
            "ov": round(float(np.mean(bilat_ov[np.triu_indices(n, 1)])), 4) if n > 1 else 0.0,
        },
        top_cross_layer_pairs=top_pairs[:25],
    )
