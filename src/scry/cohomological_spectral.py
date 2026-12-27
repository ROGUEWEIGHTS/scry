# Depends on: __future__, math, typing, numpy, scry.quiver_invariants.
# Provides: Pure-FP64 spectral/cohomological primitives for `scry` (`resolvent_holomorphy_audit`, `layer_euler_logdet_spectrum`, `canonical_loop_height`, `equivariant_bus_decompose`, `positive_laplace_depth_kernel`) covering loop resolvent stability, full-depth log-det Euler spectra, canonical loop convergence heights, multi-bus irrep dissection, and positive-definite Laplace depth kernels.
"""Cohomological and equivariant spectral diagnostics for looped and multi-bus weights."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .quiver_invariants import quiver_path_core


def _loop_core_from_input(
    operator: np.ndarray | Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return `(eig_core, kreiss_core, has_zero_complement)` preserving eigenvalues and singular geometry."""
    if isinstance(operator, np.ndarray):
        mat = np.asarray(operator, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Expected square 2D matrix, got shape {mat.shape}")
        return mat, mat, False
    q_left, core, q_right = quiver_path_core(operator)
    overlap = q_right.T @ q_left
    eig_core = overlap @ core if overlap.shape[0] <= core.shape[0] else core @ overlap
    # Common orthonormal basis Q = orth([Q_L, Q_R]) so P is orthogonally similar to B (+) 0_{D-r}.
    u_c, s_c, _ = np.linalg.svd(np.concatenate([q_left, q_right], axis=1), full_matrices=False)
    keep = s_c > (1e-12 * float(s_c[0])) if s_c.size and s_c[0] > 0.0 else np.zeros(0, dtype=bool)
    q_comm = u_c[:, keep]
    b_op = (q_comm.T @ q_left) @ core @ (q_comm.T @ q_right).T
    return eig_core, b_op, bool(q_comm.shape[1] < q_left.shape[0])


def _kreiss_lower_bound(
    mat: np.ndarray, *, has_zero_comp: bool = False, rho: float = 0.0, n_angles: int = 24,
) -> float | None:
    """Lower bound on the Kreiss constant sup_{|z|>1} (|z|-1) ||(zI - M)^{-1}||_2 (None if rho > 1)."""
    if rho > 1.0 + 1e-9:
        return None
    n = mat.shape[0]
    if n == 0:
        return 1.0 if has_zero_comp else 0.0
    eye = np.eye(n, dtype=np.complex128)
    best = 1.0
    for r in (1.02, 1.08, 1.25):
        for k in range(int(n_angles)):
            z = r * np.exp(2j * math.pi * k / float(n_angles))
            try:
                svs = np.linalg.svd(z * eye - mat, compute_uv=False)
                s_min = float(svs[-1]) if svs.size else float(r)
                if has_zero_comp:
                    s_min = min(s_min, float(r))
                if s_min > 1e-12:
                    best = max(best, (r - 1.0) / s_min)
            except np.linalg.LinAlgError:
                continue
    return float(best)


def resolvent_holomorphy_audit(
    operator: np.ndarray | Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    perturbations: Sequence[np.ndarray] | None = None,
    z_eval: Sequence[float] = (0.5, 0.8, 0.95),
) -> dict[str, Any]:
    """Audit holomorphy of the resolvent (I - z T)^{-1} on the closed unit disk |z| <= 1.

    Strictly GL(d_h)- and O(D)-invariant when passed factored quiver hops `(O_k, V_k)`.
    `pole_margin = 1 - rho(T) > 0` guarantees `(I - z T)^{-1}` is holomorphic on `|z| <= 1`
    (no runaway loop or feedback poles at arbitrary recurrence depth `k`).
    """
    m, k_op, has_zero_comp = _loop_core_from_input(operator)
    eigs = np.linalg.eigvals(m) if m.size else np.zeros(0, dtype=np.complex128)
    mags = np.abs(eigs)
    rho = float(np.max(mags)) if mags.size else 0.0
    pole_margin = 1.0 - rho

    log_zeta: dict[str, float | None] = {}
    for z in z_eval:
        zf = float(z)
        factors = np.abs(1.0 - zf * eigs)
        if np.any(factors <= 1e-15):
            log_zeta[f"z_{zf:.2f}"] = None
        else:
            log_zeta[f"z_{zf:.2f}"] = float(-np.sum(np.log(factors)))

    out: dict[str, Any] = {
        "dim": int(m.shape[0]),
        "spectral_radius": rho,
        "pole_margin": pole_margin,
        "holomorphic_unit_disk": bool(rho < 1.0 - 1e-9),
        "n_unstable_poles": int(np.sum(mags >= 1.0 - 1e-9)),
        "kreiss_lower_bound": _kreiss_lower_bound(k_op, has_zero_comp=has_zero_comp, rho=rho),
        "top_eig_mags": [float(x) for x in np.sort(mags)[::-1][:8]],
        "log_dynamical_zeta": log_zeta,
    }

    if perturbations:
        per_p: list[dict[str, Any]] = []
        stacked = m.copy()
        for idx, delta in enumerate(perturbations):
            d_arr = np.asarray(delta, dtype=np.float64)
            if d_arr.shape != m.shape:
                raise ValueError(f"Perturbation {idx} shape {d_arr.shape} != operator shape {m.shape}")
            rho_p = float(np.max(np.abs(np.linalg.eigvals(m + d_arr)))) if m.size else 0.0
            per_p.append({
                "index": idx,
                "perturbed_radius": rho_p,
                "pole_margin": 1.0 - rho_p,
                "holomorphic_unit_disk": bool(rho_p < 1.0 - 1e-9),
                "radius_shift": rho_p - rho,
            })
            stacked = stacked + d_arr
        rho_all = float(np.max(np.abs(np.linalg.eigvals(stacked)))) if m.size else 0.0
        out["perturbations"] = per_p
        out["stacked_spectral_radius"] = rho_all
        out["stacked_pole_margin"] = 1.0 - rho_all
        out["stacked_holomorphic_unit_disk"] = bool(rho_all < 1.0 - 1e-9)
    return out


def layer_euler_logdet_spectrum(
    layer_ops: Sequence[np.ndarray],
    *,
    z_grid: Sequence[float] = (0.5, 0.8, 0.95),
    subspace_basis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full-depth log-determinant Euler product across layer operators without product underflow.

    Computes `E(z) = sum_l -log |det(I - z * M_l_proj)|` and flags bottleneck ("bad-reduction")
    layers whose local effective rank or spectral volume drops sharply relative to the depth median.
    """
    if not layer_ops:
        raise ValueError("layer_euler_logdet_spectrum requires at least one layer operator")
    q_sub = None
    if subspace_basis is not None:
        q_sub, _ = np.linalg.qr(np.asarray(subspace_basis, dtype=np.float64), mode="reduced")

    z_vals = [float(z) for z in z_grid]
    euler_totals: dict[float, float | None] = {z: 0.0 for z in z_vals}
    layer_rows: list[dict[str, Any]] = []
    log_vols: list[float] = []
    eranks: list[float] = []
    has_pole = False

    for li, raw_op in enumerate(layer_ops):
        op = np.asarray(raw_op, dtype=np.float64)
        if op.ndim != 2 or op.shape[0] != op.shape[1]:
            raise ValueError(f"Layer {li} operator must be square 2D, got {op.shape}")
        m = (q_sub.T @ op @ q_sub) if q_sub is not None else op
        svs = np.linalg.svd(m, compute_uv=False)
        e_sq = svs ** 2
        tot_e = float(np.sum(e_sq))
        p = e_sq / max(tot_e, 1e-30)
        erank = float(math.exp(-float(np.sum(p[p > 1e-15] * np.log(p[p > 1e-15]))))) if tot_e > 1e-30 else 0.0
        log_vol = 0.5 * float(np.sum(np.log1p(e_sq)))
        log_vols.append(log_vol)
        eranks.append(erank)

        eigs = np.linalg.eigvals(m)
        rho = float(np.max(np.abs(eigs))) if eigs.size else 0.0
        eye_m = np.eye(m.shape[0], dtype=np.float64)
        local_z: dict[str, float | None] = {}
        for z in z_vals:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                sign, ld = np.linalg.slogdet(eye_m - z * m)
            if sign == 0.0 or not math.isfinite(float(ld)):
                local_z[f"z_{z:.2f}"] = None
                euler_totals[z] = None
                has_pole = True
            else:
                val = float(-ld)
                local_z[f"z_{z:.2f}"] = round(val, 6)
                if euler_totals[z] is not None:
                    euler_totals[z] += val
        layer_rows.append({
            "layer_idx": li,
            "spectral_radius": round(rho, 6),
            "erank": round(erank, 4),
            "log_volume": round(log_vol, 6),
            "local_euler": local_z,
        })

    med_vol = float(np.median(log_vols)) if log_vols else 0.0
    med_erank = float(np.median(eranks)) if eranks else 0.0
    bottleneck_layers = [
        li for li in range(len(layer_rows))
        if (med_vol > 1e-12 and log_vols[li] < 0.65 * med_vol)
        or (med_erank > 1e-12 and eranks[li] < 0.65 * med_erank)
    ]
    return {
        "n_layers": len(layer_rows),
        "has_pole": has_pole,
        "euler_logdet": {f"z_{z:.2f}": (round(euler_totals[z], 6) if euler_totals[z] is not None else None) for z in z_vals},
        "median_log_volume": round(med_vol, 6),
        "median_erank": round(med_erank, 4),
        "bottleneck_layers": bottleneck_layers,
        "layers": layer_rows,
    }


def canonical_loop_height(
    trajectory: np.ndarray,
    *,
    gamma: float | None = None,
    halt_rel_tol: float = 0.05,
) -> dict[str, Any]:
    """Compute a loop-invariant Neron-Tate-style quadratic convergence height on state iterates.

    Given `trajectory` of shape `(K+1, D)`, estimates signed contraction `a_k = <d_k, d_{k-1}> / ||d_{k-1}||^2`,
    extrapolates `h* = h_K + (a / (1 - a)) d_K` when reliably contractive, and returns `recommended_halt_step=None`
    with an explicit `halt_reason` whenever convergence or threshold crossing is unestablished.
    """
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[0] < 3:
        raise ValueError(f"Expected trajectory of shape (K+1, D) with K>=2, got {traj.shape}")
    diffs = traj[1:] - traj[:-1]
    step_norms = np.linalg.norm(diffs, axis=1)
    if float(np.max(step_norms)) <= 1e-15:
        return {
            "n_steps": int(traj.shape[0] - 1), "estimated_gamma": 0.0, "contractive": True,
            "step_norms": [0.0] * len(step_norms), "canonical_heights": [0.0] * (traj.shape[0] - 1),
            "canonical_height_mean": 0.0, "canonical_height_cv": 0.0,
            "rel_fixed_point_dists": [0.0] * traj.shape[0],
            "recommended_halt_step": 0, "halt_reason": "already_fixed",
        }
    ratios = [float(step_norms[k] / step_norms[k - 1]) for k in range(1, len(step_norms)) if step_norms[k - 1] > 1e-15]
    signed_a = [float(np.dot(diffs[k], diffs[k - 1]) / (step_norms[k - 1] ** 2)) for k in range(1, len(step_norms)) if step_norms[k - 1] > 1e-15]
    aligns = [abs(float(np.dot(diffs[k], diffs[k - 1]))) / (step_norms[k] * step_norms[k - 1]) for k in range(1, len(step_norms)) if step_norms[k - 1] > 1e-15 and step_norms[k] > 1e-15]
    raw_g = float(np.median(ratios)) if ratios else (abs(float(gamma)) if gamma is not None else 0.5)
    contractive = bool(raw_g < 1.0)
    a_est = float(gamma) if gamma is not None else (float(np.median(signed_a)) if signed_a else raw_g)
    g_est = abs(a_est) if gamma is not None else raw_g
    extrap_ok = contractive and (abs(a_est) < 0.98) and (not aligns or float(np.median(aligns)) >= 0.85)

    if not contractive or not extrap_ok:
        return {
            "n_steps": int(traj.shape[0] - 1), "estimated_gamma": round(g_est, 6), "contractive": contractive,
            "step_norms": [round(float(x), 6) for x in step_norms], "canonical_heights": [],
            "canonical_height_mean": None, "canonical_height_cv": None, "rel_fixed_point_dists": [],
            "recommended_halt_step": None,
            "halt_reason": "non_contractive" if not contractive else "unreliable_extrapolation",
        }

    h_star = traj[-1] + (a_est / (1.0 - a_est)) * diffs[-1]
    dist_sq = np.sum((traj - h_star[None, :]) ** 2, axis=1)
    n_eval = traj.shape[0] - 1
    ks = np.arange(n_eval, dtype=np.float64)
    h_hat = dist_sq[:n_eval] * np.power(max(abs(a_est), 1e-12), -2.0 * ks)
    h_mean = float(np.mean(h_hat)) if h_hat.size else 0.0
    h_cv = float(np.std(h_hat) / max(h_mean, 1e-30)) if h_hat.size else 0.0
    d0 = math.sqrt(max(float(dist_sq[0]), 1e-30))
    rel_dists = [math.sqrt(max(float(d), 0.0)) / d0 for d in dist_sq]
    halt_step = next((k for k, rd in enumerate(rel_dists) if rd <= float(halt_rel_tol)), None)
    return {
        "n_steps": int(traj.shape[0] - 1), "estimated_gamma": round(g_est, 6), "contractive": True,
        "step_norms": [round(float(x), 6) for x in step_norms],
        "canonical_heights": [round(float(x), 6) for x in h_hat],
        "canonical_height_mean": round(h_mean, 6), "canonical_height_cv": round(h_cv, 6),
        "rel_fixed_point_dists": [round(float(x), 6) for x in rel_dists],
        "recommended_halt_step": int(halt_step) if halt_step is not None else None,
        "halt_reason": "tolerance_reached" if halt_step is not None else "tolerance_not_reached",
    }


def equivariant_bus_decompose(
    bus_matrix: np.ndarray,
    *,
    group: str = "cyclic",
) -> dict[str, Any]:
    """Decompose a B x B multi-bus mixing operator into symmetry irreducible representations.

    - `group='cyclic'` (Z_B Fourier characters): separates trivial broadcast (`rho_0`), alternating
      Nyquist (`rho_{B/2}`), and rotating conjugate pairs — tailored to rotating `mHC` and loops.
    - `group='symmetric'` (S_B): separates 1D trivial broadcast (`1 1^T / B`) from the `(B-1)`D
      standard difference irrep (`I - 1 1^T / B`) — tailored to 4-bus Split-RAM (`s0..s3`).
    """
    m = np.asarray(bus_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 2:
        raise ValueError(f"Expected square B x B matrix with B>=2, got {m.shape}")
    b = m.shape[0]
    tot_sq = max(float(np.sum(m * m)), 1e-30)

    if group == "cyclic":
        idx = np.arange(b, dtype=np.float64)
        # Unitary DFT basis F_{j,k} = exp(-2pi i j k / B) / sqrt(B)
        f_mat = np.exp(-2j * math.pi * np.outer(idx, idx) / float(b)) / math.sqrt(float(b))
        m_hat = f_mat @ m.astype(np.complex128) @ f_mat.conj().T
        diag_sq = np.abs(np.diag(m_hat)) ** 2
        off_sq = max(0.0, float(np.sum(np.abs(m_hat) ** 2) - np.sum(diag_sq)))
        # Group conjugate frequency pairs k and (B - k) mod B
        irrep_energy: dict[str, float] = {}
        irrep_eigs: dict[str, float] = {}
        visited: set[int] = set()
        for k in range(b):
            if k in visited:
                continue
            conj = (-k) % b
            if conj == k:
                label = "rho_triv" if k == 0 else f"rho_alt_{k}"
                irrep_energy[label] = round(float(diag_sq[k] / tot_sq), 6)
                irrep_eigs[label] = round(float(np.abs(m_hat[k, k])), 6)
                visited.add(k)
            else:
                label = f"rho_rot_{k}"
                blk = m_hat[np.ix_([k, conj], [k, conj])]
                irrep_energy[label] = round(float((diag_sq[k] + diag_sq[conj]) / tot_sq), 6)
                irrep_eigs[label] = round(float(np.max(np.abs(np.linalg.eigvals(blk)))), 6)
                visited.add(k)
                visited.add(conj)
        return {
            "group": "cyclic",
            "n_buses": b,
            "irrep_energy_fracs": irrep_energy,
            "irrep_spectral_mags": irrep_eigs,
            "trivial_energy_frac": irrep_energy.get("rho_triv", 0.0),
            "nontrivial_energy_frac": round(1.0 - irrep_energy.get("rho_triv", 0.0), 6),
            "equivariance_defect": round(math.sqrt(off_sq / tot_sq), 6),
        }

    if group == "symmetric":
        # Orthonormal basis: col 0 = 1/sqrt(B), cols 1..B-1 = orthogonal complement (Helmert basis)
        u_triv = np.ones((b, 1), dtype=np.float64) / math.sqrt(float(b))
        # Build orthonormal complement via QR on [u_triv, I]
        q_full, _ = np.linalg.qr(np.concatenate([u_triv, np.eye(b, dtype=np.float64)], axis=1))
        # Ensure col 0 is exactly +u_triv
        if float(q_full[:, 0] @ u_triv[:, 0]) < 0:
            q_full[:, 0] = -q_full[:, 0]
        m_blk = q_full.T @ m @ q_full
        m_std = m_blk[1:, 1:]
        e_triv = float(m_blk[0, 0] ** 2)
        e_std = float(np.sum(m_std ** 2))
        e_cross = float(np.sum(m_blk[0, 1:] ** 2) + np.sum(m_blk[1:, 0] ** 2))
        # By Schur's Lemma, S_B-equivariance requires BOTH e_cross == 0 AND M_std == c * I_{B-1}.
        c_std = float(np.trace(m_std)) / float(b - 1)
        e_std_nonscalar = float(np.sum((m_std - c_std * np.eye(b - 1, dtype=np.float64)) ** 2))
        rho_std = float(np.max(np.abs(np.linalg.eigvals(m_std))))
        return {
            "group": "symmetric",
            "n_buses": b,
            "irrep_energy_fracs": {
                "rho_triv": round(e_triv / tot_sq, 6),
                "rho_std": round(e_std / tot_sq, 6),
                "cross_coupling": round(e_cross / tot_sq, 6),
            },
            "irrep_spectral_mags": {
                "rho_triv": round(abs(float(m_blk[0, 0])), 6),
                "rho_std": round(rho_std, 6),
            },
            "trivial_energy_frac": round(e_triv / tot_sq, 6),
            "nontrivial_energy_frac": round(e_std / tot_sq, 6),
            "subspace_split_defect": round(math.sqrt(max(e_cross, 0.0) / tot_sq), 6),
            "equivariance_defect": round(math.sqrt(max(e_cross + e_std_nonscalar, 0.0) / tot_sq), 6),
        }

    raise ValueError(f"Unsupported group {group!r}; expected 'cyclic' or 'symmetric'")


def positive_laplace_depth_kernel(
    lags: np.ndarray | Sequence[float],
    *,
    rates: Sequence[float] = (0.15, 0.45, 1.2),
    weights: Sequence[float] = (0.50, 0.35, 0.15),
) -> np.ndarray:
    """Completely monotone positive-definite Laplace depth kernel K(dt) = sum_m w_m exp(-r_m |dt|).

    Guaranteed positive-definite (zero negative sidelobes, SPD Gram matrix for any depth layout)
    by Bernstein's theorem when `weights >= 0` and `rates > 0`.
    """
    r = np.asarray(rates, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if r.ndim != 1 or w.ndim != 1 or r.size != w.size or r.size == 0:
        raise ValueError("rates and weights must be non-empty 1D sequences of equal length")
    if np.any(r <= 0.0) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("rates must be > 0 and weights must be >= 0 with positive sum")
    w = w / float(np.sum(w))
    dt = np.abs(np.asarray(lags, dtype=np.float64))
    out = np.zeros_like(dt, dtype=np.float64)
    for wm, rm in zip(w, r):
        out += wm * np.exp(-rm * dt)
    return out
