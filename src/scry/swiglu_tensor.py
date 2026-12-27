# Depends on: math, typing, numpy.
# Provides: compact 3-site SwiGLU core projection, [SDW] Algorithm 1 FP64 entropic scaling for F_theta(C), [EUC] triangle bounds, and 3-leg algebraic structure score.
"""3-site trilinear tensor invariant ([SDW] entropic scaling & [EUC] bounds) for gated MLPs."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _leading_right_subspace(mat: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return top `rank` right singular vectors (D, r), singular values (r,), and projected (d_ff, r)."""
    w = np.asarray(mat, dtype=np.float64)
    n_rows, n_cols = w.shape
    r = min(rank, n_rows, n_cols)
    if max(n_rows, n_cols) <= 512 or n_rows <= n_cols:
        _, svals, vt = np.linalg.svd(w, full_matrices=False)
        u_right = vt[:r].T
        s_top = svals[:r]
    else:
        # Exact symmetric Gram eigendecomposition avoids expensive full rectangular SVD on (11008, 2048).
        gram = w.T @ w
        evals, evecs = np.linalg.eigh(gram)
        u_right = evecs[:, -r:][:, ::-1]
        s_top = np.sqrt(np.maximum(evals[-r:][::-1], 0.0))
    return u_right, s_top, w @ u_right


def _weighted_subspace_cosine(u1: np.ndarray, s1: np.ndarray, u2: np.ndarray, s2: np.ndarray) -> float:
    """Frobenius cosine between energy-weighted top-r Gram projectors U diag(s^2) U^T."""
    e1, e2 = s1 * s1, s2 * s2
    n1, n2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if n1 <= 1e-30 or n2 <= 1e-30:
        return 0.0
    # <U1 diag(e1) U1^T, U2 diag(e2) U2^T> = sum_{i,j} e1_i e2_j (u1_i . u2_j)^2
    ov2 = (u1.T @ u2) ** 2
    return float(np.clip(float(e1 @ ov2 @ e2) / (n1 * n2), 0.0, 1.0))


def project_swiglu_core(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    core_rank: int = 24,
    canonical_balance: bool = False,
) -> dict:
    """Project trilinear SwiGLU map T(x,y,z) = sum_j (g_j.x)(u_j.y)(d_j.z) onto top-r subspaces."""
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Incompatible SwiGLU shapes: gate={wg.shape}, up={wu.shape}, down={wd.shape}")
    r = min(int(core_rank), wg.shape[0], wg.shape[1])
    if r < 1:
        raise ValueError("core_rank must be >= 1")
    if canonical_balance:
        # Exact diagonal gauge D_j = sqrt(||d_j||_2 / ||u_j||_2) preserves T(x,y,z) and restores D-invariance under truncation.
        # Neurons with any zero leg contribute identically 0 to T(x,y,z); zero all 3 legs so they cannot contaminate truncated subspaces.
        g_n = np.linalg.norm(wg, axis=1)
        u_n = np.linalg.norm(wu, axis=1)
        d_n = np.linalg.norm(wd, axis=0)
        active = (g_n > 0.0) & (u_n > 0.0) & (d_n > 0.0)
        wg, wu, wd = wg.copy(), wu.copy(), wd.copy()
        if not np.all(active):
            wg[~active, :] = 0.0
            wu[~active, :] = 0.0
            wd[:, ~active] = 0.0
        scale = np.ones_like(u_n)
        scale[active] = np.sqrt(d_n[active] / u_n[active])
        wu *= scale[:, None]
        wd /= scale[None, :]

    u_g, s_g, a_g = _leading_right_subspace(wg, r)
    u_u, s_u, a_u = _leading_right_subspace(wu, r)
    u_d, s_d, a_d = _leading_right_subspace(wd.T, r)

    # Core 3-tensor C_{abc} = sum_j A_g[j,a] A_u[j,b] A_d[j,c]
    core = np.einsum("ja,jb,jc->abc", a_g, a_u, a_d, optimize=True)

    # Energy-weighted pairwise subspace alignment in [0, 1] (insensitive to noise tail dimension).
    align_gu = _weighted_subspace_cosine(u_g, s_g, u_u, s_u)
    align_gd = _weighted_subspace_cosine(u_g, s_g, u_d, s_d)
    align_ud = _weighted_subspace_cosine(u_u, s_u, u_d, s_d)
    unw = float((np.sum((u_g.T @ u_u) ** 2) + np.sum((u_g.T @ u_d) ** 2) + np.sum((u_u.T @ u_d) ** 2)) / (3.0 * r))

    return {
        "core": core,
        "core_rank": r,
        "core_frob": float(np.linalg.norm(core)),
        "subspace_alignment": {
            "gate_up": round(align_gu, 4),
            "gate_down": round(align_gd, 4),
            "up_down": round(align_ud, 4),
            "mean": round((align_gu + align_gd + align_ud) / 3.0, 4),
            "unweighted_mean": round(unw, 4),
        },
    }


def _mode_marginal(t: np.ndarray, mode: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Compute mode-k quantum marginal rho_k = A_k A_k^T (with ||t||_F = 1), entropy (base-2), and num rank."""
    mat = np.moveaxis(t, mode, 0).reshape(t.shape[mode], -1)
    rho = mat @ mat.T
    rho = 0.5 * (rho + rho.T)
    vals, vecs = np.linalg.eigh(rho)
    vals = np.maximum(vals, 0.0)
    total = float(np.sum(vals))
    if total > 0.0:
        vals = vals / total
    pos = vals[vals > 1e-15]
    entropy = float(-np.sum(pos * np.log2(pos))) if pos.size else 0.0
    peak = float(np.max(vals)) if vals.size else 0.0
    num_rank = int(np.sum(vals > max(1e-12, 1e-10 * peak)))
    return vals, vecs, entropy, num_rank


def entropic_scaling_f_theta(
    core: np.ndarray,
    *,
    theta: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    max_iter: int = 150,
    damping: float = 0.7,
    eig_floor: float = 1e-13,
    rel_eig_floor: float = 0.0,
    tol: float = 1e-7,
) -> dict:
    """[SDW] Algorithm 1: damped FP64 entropic scaling for quantum/support functional F^theta(C)."""
    t = np.asarray(core, dtype=np.float64)
    if t.ndim != 3:
        raise ValueError(f"Expected 3-tensor, got shape {t.shape}")
    th = np.asarray(theta, dtype=np.float64)
    if th.shape != (3,) or np.any(th < 0.0) or not math.isclose(float(np.sum(th)), 1.0, abs_tol=1e-9):
        raise ValueError(f"Expected simplex theta of length 3, got {theta}")
    norm0 = float(np.linalg.norm(t))
    if not math.isfinite(norm0) or norm0 <= 1e-30:
        return {
            "f_theta": 0.0,
            "initial_f_theta": 0.0,
            "mode_eranks_initial": [0.0, 0.0, 0.0],
            "mode_num_ranks": [0, 0, 0],
            "mode_entropies_final": [0.0, 0.0, 0.0],
            "converged": True,
            "iterations": 0,
        }
    t = t / norm0

    init_ent, init_num_ranks = [], []
    if rel_eig_floor > 0.0:
        # Project out sub-floor noise eigenmodes once so GL scaling cannot inflate noise tails to rank r.
        projs = []
        for k in range(3):
            vals, vecs, ent, nr = _mode_marginal(t, k)
            init_ent.append(ent)
            peak = float(np.max(vals)) if vals.size else 0.0
            keep = vals > max(eig_floor, rel_eig_floor * peak)
            init_num_ranks.append(int(np.sum(keep)))
            v_keep = vecs[:, keep]
            projs.append(v_keep @ v_keep.T)
        t = np.einsum("ia,jb,kc,abc->ijk", projs[0], projs[1], projs[2], t, optimize=True)
        n_proj = float(np.linalg.norm(t))
        if n_proj > 1e-30:
            t /= n_proj
    else:
        for k in range(3):
            _, _, ent, nr = _mode_marginal(t, k)
            init_ent.append(ent)
            init_num_ranks.append(nr)
    initial_f = float(2.0 ** float(np.dot(th, init_ent)))
    best_f = initial_f
    final_ent = list(init_ent)
    eta = float(damping)
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        m_ops = []
        ents = []
        for k in range(3):
            vals, vecs, ent, _ = _mode_marginal(t, k)
            ents.append(ent)
            peak = float(np.max(vals)) if vals.size else 0.0
            cutoff = max(eig_floor, 1e-13 * peak, rel_eig_floor * peak)
            inv_p = np.where(vals > cutoff, np.power(np.maximum(vals, cutoff), -0.5 * eta * th[k]), 0.0)
            m_ops.append((vecs * inv_p[None, :]) @ vecs.T)

        f_curr = float(2.0 ** float(np.dot(th, ents)))
        best_f = max(best_f, f_curr)
        final_ent = ents

        t_next = np.einsum("ia,jb,kc,abc->ijk", m_ops[0], m_ops[1], m_ops[2], t, optimize=True)
        n_next = float(np.linalg.norm(t_next))
        if not math.isfinite(n_next) or n_next <= 1e-30:
            eta *= 0.5
            if eta < 1e-3:
                break
            continue
        t_next /= n_next
        next_ents = [_mode_marginal(t_next, k)[2] for k in range(3)]
        f_next = float(2.0 ** float(np.dot(th, next_ents)))

        if f_next < f_curr - 1e-9:
            # Backtrack damping if step overshot the Hadamard manifold optimum.
            eta *= 0.5
            if eta < 1e-3:
                break
            continue

        t = t_next
        final_ent = next_ents
        best_f = max(best_f, f_next)
        if abs(f_next - f_curr) / max(f_curr, 1e-12) < tol:
            converged = True
            break

    return {
        "f_theta": round(best_f, 6),
        "initial_f_theta": round(initial_f, 6),
        "mode_eranks_initial": [round(float(2.0 ** e), 4) for e in init_ent],
        "mode_num_ranks": init_num_ranks,
        "mode_entropies_final": [round(float(e), 6) for e in final_ent],
        "converged": converged,
        "iterations": iters,
    }


def euc_triangle_bounds(mode_eranks: Sequence[float], mode_num_ranks: Sequence[int], f_theta: float) -> dict:
    """[EUC] unit-equilateral-triangle cut lower bound, Fermat-Weber upper bound, and [SDW] flat value."""
    h_alt = math.sqrt(3.0) / 2.0
    d_fw = 1.0 / math.sqrt(3.0)
    w_tri = 1.5  # Mean width W(S) = Perim / 2 = 3/2 for unit equilateral triangle.

    def _log2_pos(x: float) -> float:
        return math.log2(x) if x > 1.0 else 0.0

    cut_lower_erank = max(h_alt * _log2_pos(float(r)) for r in mode_eranks)
    fw_upper_erank = sum(d_fw * _log2_pos(float(r)) for r in mode_eranks)
    cut_lower_rank = max(h_alt * _log2_pos(float(r)) for r in mode_num_ranks)
    fw_upper_rank = sum(d_fw * _log2_pos(float(r)) for r in mode_num_ranks)
    sdw_flat = w_tri * _log2_pos(float(f_theta))
    return {
        "triangle_mean_width": w_tri,
        "sdw_spectral_flat": round(sdw_flat, 4),
        "cut_lower_erank": round(cut_lower_erank, 4),
        "fermat_weber_upper_erank": round(fw_upper_erank, 4),
        "cut_lower_num_rank": round(cut_lower_rank, 4),
        "fermat_weber_upper_num_rank": round(fw_upper_rank, 4),
    }


def _slice_concentration(core: np.ndarray) -> float:
    """Mean top-quarter slice energy fraction across the 3 modes of core C."""
    total = float(np.sum(core * core))
    if total <= 1e-30:
        return 0.0
    r = core.shape[0]
    k = max(1, r // 4)
    fracs = []
    for axis in range(3):
        mat = np.moveaxis(core, axis, 0).reshape(core.shape[axis], -1)
        energies = np.sort(np.sum(mat * mat, axis=1))[::-1]
        fracs.append(float(np.sum(energies[:k]) / total))
    return float(np.mean(fracs))


def analyze_swiglu_3tensor(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    core_rank: int = 24,
    max_iter: int = 150,
    rel_eig_floor: float = 1e-3,
    canonical_balance: bool = False,
) -> dict:
    """Compute compact 3-site SwiGLU [SDW] F_theta(C), [EUC] bounds, and 3-leg algebraic structure score."""
    proj = project_swiglu_core(w_gate, w_up, w_down, core_rank=core_rank, canonical_balance=canonical_balance)
    core = proj["core"]
    r = proj["core_rank"]
    sdw = entropic_scaling_f_theta(core, max_iter=max_iter, rel_eig_floor=rel_eig_floor)
    euc = euc_triangle_bounds(sdw["mode_eranks_initial"], sdw["mode_num_ranks"], sdw["f_theta"])

    f_theta = float(sdw["f_theta"])
    min_erank = min(sdw["mode_eranks_initial"]) if sdw["mode_eranks_initial"] else 0.0
    min_num_rank = min(sdw["mode_num_ranks"]) if sdw["mode_num_ranks"] else 0
    f_over_r = f_theta / float(r) if r > 0 else 0.0
    ceiling_gap = max(0.0, 1.0 - f_over_r)
    # Structure gap relative to both generic ceiling r and effective mode rank.
    degeneracy_gap = (1.0 - f_theta / float(min_num_rank)) if min_num_rank > 0 else 0.0
    slice_conc = _slice_concentration(core)

    return {
        "core_rank": r,
        "core_frob": round(proj["core_frob"], 4),
        "f_theta": sdw["f_theta"],
        "initial_f_theta": sdw["initial_f_theta"],
        "f_theta_over_r": round(f_over_r, 4),
        "min_mode_erank": round(min_erank, 4),
        "mode_eranks_initial": sdw["mode_eranks_initial"],
        "mode_num_ranks": sdw["mode_num_ranks"],
        "ceiling_gap": round(ceiling_gap, 4),
        "structure_gap": round(ceiling_gap, 4),
        "degeneracy_gap": round(degeneracy_gap, 4),
        "slice_concentration": round(slice_conc, 4),
        "trilinear_subspace_alignment": proj["subspace_alignment"],
        "euc_bounds": euc,
        "converged": sdw["converged"],
        "iterations": sdw["iterations"],
    }
