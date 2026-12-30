# Depends on: __future__, math, typing, numpy, fejer_resonance.
# Provides: Pure-CPU FP64 static and trajectory loop-dynamics invariants (`analyze_householder_gate_subspaces`, `analyze_rope_distance_coherence`, `analyze_activation_rank`, `decompose_rotation_mixing_step`) separating rotation subspace geometry, rotary distance coherence M(d)=W_Q^T R(d) W_K, centered vs uncentered effective rank, and rotation-vs-mixing cancellation.
"""Pure-CPU FP64 static & trajectory loop-dynamics invariants for looped Transformers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .fejer_resonance import analyze_so2_fejer_resonance, angles_from_v14_w_chan


def _shannon_erank(svals: np.ndarray) -> float:
    s2 = np.asarray(svals, dtype=np.float64) ** 2
    tot = float(np.sum(s2))
    if tot <= 1e-30:
        return 0.0
    p = s2[s2 > 1e-30] / tot
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _principal_angles_overlap(u_a: np.ndarray, u_b: np.ndarray) -> dict[str, float]:
    """Compute principal cosines and normalized Grassmann projection overlap between orthonormal bases."""
    k = min(u_a.shape[1], u_b.shape[1])
    if k == 0:
        return {"k": 0, "cos_max": 0.0, "cos_mean": 0.0, "cos_median": 0.0, "proj_overlap": 0.0}
    sv = np.linalg.svd(u_a.T @ u_b, compute_uv=False)
    sv = np.clip(sv[:k], 0.0, 1.0)
    return {
        "k": int(k),
        "cos_max": round(float(sv[0]), 6),
        "cos_mean": round(float(np.mean(sv)), 6),
        "cos_median": round(float(np.median(sv)), 6),
        "proj_overlap": round(float(np.sum(sv * sv) / k), 6),
    }


def _random_subspace_overlap_baseline(
    dim: int, k_a: int, k_b: int, *, n_trials: int = 8, seed: int = 0
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    c_max, c_mean, ov = [], [], []
    for _ in range(max(1, int(n_trials))):
        qa, _ = np.linalg.qr(rng.standard_normal((dim, k_a)))
        qb, _ = np.linalg.qr(rng.standard_normal((dim, k_b)))
        st = _principal_angles_overlap(qa[:, :k_a], qb[:, :k_b])
        c_max.append(st["cos_max"])
        c_mean.append(st["cos_mean"])
        ov.append(st["proj_overlap"])
    return {
        "cos_max_rand": round(float(np.mean(c_max)), 6),
        "cos_mean_rand": round(float(np.mean(c_mean)), 6),
        "proj_overlap_rand": round(float(np.mean(ov)), 6),
    }


def analyze_householder_gate_subspaces(
    u1_w: np.ndarray,
    du_w: np.ndarray,
    *,
    n_blocks: int = 2,
    w_chan: np.ndarray | None = None,
    readout_basis: np.ndarray | None = None,
    top_k: int = 32,
    n_rand_trials: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Static zero-data audit of block-Householder `u1_proj` / `du_proj` spans and readout overlap.

    Note: Static column spans provide an architectural envelope; runtime reflections are input-conditioned.
    """
    u1 = np.asarray(u1_w, dtype=np.float64)
    du = np.asarray(du_w, dtype=np.float64)
    if u1.ndim != 2 or du.ndim != 2 or u1.shape != du.shape:
        raise ValueError(f"Expected matching 2D weights, got {u1.shape} vs {du.shape}")
    d_model = u1.shape[0]
    nb = max(1, int(n_blocks))
    if d_model % nb != 0:
        raise ValueError(f"d_model={d_model} not divisible by n_blocks={nb}")
    bdim = d_model // nb

    rb = None
    if readout_basis is not None:
        rb = np.asarray(readout_basis, dtype=np.float64)
        if rb.ndim != 2 or rb.shape[0] != d_model:
            raise ValueError(f"readout_basis must have shape ({d_model}, k), got {rb.shape}")

    blocks: list[dict[str, Any]] = []
    for bi in range(nb):
        sl = slice(bi * bdim, (bi + 1) * bdim)
        b_u1, b_du = u1[sl, :], du[sl, :]
        uu1, su1, _ = np.linalg.svd(b_u1, full_matrices=False)
        udu, sdu, _ = np.linalg.svd(b_du, full_matrices=False)
        k_eff = min(int(top_k), uu1.shape[1], udu.shape[1], bdim)
        ov = _principal_angles_overlap(uu1[:, :k_eff], udu[:, :k_eff])
        rnd = _random_subspace_overlap_baseline(bdim, k_eff, k_eff, n_trials=n_rand_trials, seed=seed + bi * 17)
        row: dict[str, Any] = {
            "block": bi,
            "block_dim": bdim,
            "u1_erank": round(_shannon_erank(su1), 3),
            "du_erank": round(_shannon_erank(sdu), 3),
            "u1_frob": round(float(np.linalg.norm(b_u1)), 6),
            "du_frob": round(float(np.linalg.norm(b_du)), 6),
            "du_over_u1_frob": round(float(np.linalg.norm(b_du) / max(float(np.linalg.norm(b_u1)), 1e-12)), 6),
            "u1_top1_energy": round(float((su1[0] ** 2) / max(float(np.sum(su1 ** 2)), 1e-30)), 6),
            "du_top1_energy": round(float((sdu[0] ** 2) / max(float(np.sum(sdu ** 2)), 1e-30)), 6),
            "u1_du_angles": ov,
            "u1_du_rand_ctrl": rnd,
            "u1_du_excess_overlap": round(ov["proj_overlap"] - rnd["proj_overlap_rand"], 6),
        }
        blocks.append(row)

    out: dict[str, Any] = {
        "caveat": "static_column_span_envelope_only",
        "d_model": int(d_model),
        "n_blocks": nb,
        "blocks": blocks,
    }
    if rb is not None:
        u1_full, _, _ = np.linalg.svd(u1, full_matrices=False)
        du_full, _, _ = np.linalg.svd(du, full_matrices=False)
        k_r = min(int(top_k), rb.shape[1], u1_full.shape[1])
        q_rb, _ = np.linalg.qr(rb[:, :k_r])
        ov_u1 = _principal_angles_overlap(u1_full[:, :k_r], q_rb)
        ov_du = _principal_angles_overlap(du_full[:, :k_r], q_rb)
        rnd_r = _random_subspace_overlap_baseline(d_model, k_r, k_r, n_trials=n_rand_trials, seed=seed + 99)
        out["readout_overlap"] = {
            "u1_vs_readout": ov_u1,
            "du_vs_readout": ov_du,
            "rand_ctrl": rnd_r,
            "u1_excess": round(ov_u1["proj_overlap"] - rnd_r["proj_overlap_rand"], 6),
            "du_excess": round(ov_du["proj_overlap"] - rnd_r["proj_overlap_rand"], 6),
        }
    if w_chan is not None:
        out["fejer_w_chan"] = analyze_so2_fejer_resonance(angles_from_v14_w_chan(w_chan))
    return out


def _rope_matrix(head_dim: int, rope_dim: int, inv_freq: np.ndarray, dist: float, perm: np.ndarray | None = None) -> np.ndarray:
    """Build exact orthogonal `(head_dim, head_dim)` partial-RoPE rotation matrix R(dist) using split-half pairing."""
    r_mat = np.eye(head_dim, dtype=np.float64)
    half = rope_dim // 2
    if half <= 0:
        return r_mat
    freqs = inv_freq[perm] if perm is not None else inv_freq
    ang = float(dist) * freqs
    c, s = np.cos(ang), np.sin(ang)
    idx0 = np.arange(half)
    idx1 = idx0 + half
    r_mat[idx0, idx0] = c
    r_mat[idx1, idx1] = c
    r_mat[idx0, idx1] = -s
    r_mat[idx1, idx0] = s
    return r_mat


def analyze_rope_distance_coherence(
    wq: np.ndarray,
    wk: np.ndarray,
    *,
    rope_dim: int | None = None,
    rope_base: float = 100_000.0,
    distances: Sequence[int] = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
    n_perm: int = 8,
    seed: int = 0,
    qk_norm_present: bool = True,
) -> dict[str, Any]:
    """Static O(D)-gauge-invariant rotary attention coherence for M(d) = W_Q^T R(d) W_K.

    Uses exact Gram identities:
      ||M_h(d)||_F^2 = tr(A_h R(d) B_h R(d)^T),  <M_h(0), M_h(d)>_F = tr(A_h R(d) B_h)
    where A_h = W_{Q,h} W_{Q,h}^T and B_h = W_{K,h} W_{K,h}^T in R^{d_h x d_h}.
    """
    q_arr = np.asarray(wq, dtype=np.float64)
    k_arr = np.asarray(wk, dtype=np.float64)
    if q_arr.ndim != 3 or k_arr.ndim != 3 or q_arr.shape[1:] != k_arr.shape[1:]:
        raise ValueError(f"Expected (n_q, d_h, D) and (n_kv, d_h, D), got {q_arr.shape}, {k_arr.shape}")
    n_q, d_h, _ = q_arr.shape
    n_kv = k_arr.shape[0]
    if n_q % n_kv != 0:
        raise ValueError(f"n_q={n_q} not divisible by n_kv={n_kv}")
    n_rep = n_q // n_kv
    r_dim = d_h if rope_dim is None else int(rope_dim)
    if r_dim < 0 or r_dim > d_h or (r_dim % 2 != 0):
        raise ValueError(f"Invalid rope_dim={r_dim} for head_dim={d_h}")

    half = r_dim // 2
    inv_freq = 1.0 / (float(rope_base) ** (np.arange(0, r_dim, 2, dtype=np.float64) / max(1, r_dim))) if half > 0 else np.zeros(0)

    # Precompute tiny (d_h, d_h) head Gram matrices A_h, B_h
    a_mats = np.einsum("hid,hjd->hij", q_arr, q_arr)
    b_mats_kv = np.einsum("kid,kjd->kij", k_arr, k_arr)
    b_mats = np.repeat(b_mats_kv, n_rep, axis=0)

    # Exact baseline energy at d=0: ||M_h(0)||_F^2 = tr(A_h B_h)
    e0 = np.einsum("hij,hji->h", a_mats, b_mats)
    norm0 = np.sqrt(np.maximum(e0, 1e-30))

    # Static band energy shares (RoPE vs NoPE halves at d=0)
    rope_idx = np.arange(r_dim)
    nope_idx = np.arange(r_dim, d_h)
    e_rope = np.einsum("hij,hji->h", a_mats[:, rope_idx][:, :, rope_idx], b_mats[:, rope_idx][:, :, rope_idx]) if r_dim > 0 else np.zeros(n_q)
    e_nope = np.einsum("hij,hji->h", a_mats[:, nope_idx][:, :, nope_idx], b_mats[:, nope_idx][:, :, nope_idx]) if len(nope_idx) > 0 else np.zeros(n_q)

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(half) for _ in range(max(1, int(n_perm)))] if half > 1 else []

    by_dist: dict[str, dict[str, float]] = {}
    for d in distances:
        r_mat = _rope_matrix(d_h, r_dim, inv_freq, float(d))
        # Exact <M(0), M(d)>_F = tr(A_h R B_h) and ||M(d)||_F^2 = tr(A_h R B_h R^T)
        rb = np.einsum("ij,hjk->hik", r_mat, b_mats)
        ip = np.einsum("hij,hji->h", a_mats, rb)
        ed = np.einsum("hij,hjk,ik->h", a_mats, rb, r_mat)  # tr(A (R B) R^T)
        nd = np.sqrt(np.maximum(ed, 1e-30))
        coh = ip / np.maximum(norm0 * nd, 1e-30)
        eratio = ed / np.maximum(e0, 1e-30)

        p_coh_vals = []
        for pm in perms:
            rp = _rope_matrix(d_h, r_dim, inv_freq, float(d), perm=pm)
            rbp = np.einsum("ij,hjk->hik", rp, b_mats)
            ipp = np.einsum("hij,hji->h", a_mats, rbp)
            edp = np.einsum("hij,hjk,ik->h", a_mats, rbp, rp)
            p_coh_vals.append(float(np.mean(ipp / np.maximum(norm0 * np.sqrt(np.maximum(edp, 1e-30)), 1e-30))))

        by_dist[str(int(d))] = {
            "mean_coherence": round(float(np.mean(coh)), 6),
            "min_coherence": round(float(np.min(coh)), 6),
            "max_coherence": round(float(np.max(coh)), 6),
            "mean_energy_ratio": round(float(np.mean(eratio)), 6),
            "perm_ctrl_coherence": round(float(np.mean(p_coh_vals)), 6) if p_coh_vals else round(float(np.mean(coh)), 6),
            "excess_over_perm": round(float(np.mean(coh) - (float(np.mean(p_coh_vals)) if p_coh_vals else float(np.mean(coh)))), 6),
        }

    return {
        "caveat": "static_pre_qk_norm_envelope" if qk_norm_present else "exact_static_bilinear_operator",
        "n_q_heads": int(n_q),
        "n_kv_heads": int(n_kv),
        "head_dim": int(d_h),
        "rope_dim": int(r_dim),
        "nope_dim": int(d_h - r_dim),
        "rope_base": float(rope_base),
        "mean_d0_rope_energy_share": round(float(np.mean(e_rope / np.maximum(e0, 1e-30))), 6),
        "mean_d0_nope_energy_share": round(float(np.mean(e_nope / np.maximum(e0, 1e-30))), 6),
        "by_distance": by_dist,
    }


def analyze_activation_rank(states: np.ndarray) -> dict[str, float]:
    """Compute BOTH centered and uncentered effective rank, mean-energy share, and top-1 share on `(N, D)` states."""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim == 3:
        x = x.reshape(-1, x.shape[-1])
    if x.ndim != 2 or x.shape[0] < 2 or not np.all(np.isfinite(x)):
        raise ValueError(f"Expected finite 2D/3D states with >=2 tokens, got {x.shape}")
    mean_v = np.mean(x, axis=0, keepdims=True)
    xc = x - mean_v
    su = np.linalg.svd(x, compute_uv=False)
    sc = np.linalg.svd(xc, compute_uv=False)
    tot_e = float(np.mean(np.sum(x * x, axis=-1)))
    mean_e = float(np.sum(mean_v * mean_v))
    return {
        "n_tokens": int(x.shape[0]),
        "d_model": int(x.shape[1]),
        "uncentered_erank": round(_shannon_erank(su), 4),
        "centered_erank": round(_shannon_erank(sc), 4),
        "mean_energy_share": round(mean_e / max(tot_e, 1e-30), 6),
        "uncentered_top1_share": round(float((su[0] ** 2) / max(float(np.sum(su ** 2)), 1e-30)), 6),
        "centered_top1_share": round(float((sc[0] ** 2) / max(float(np.sum(sc ** 2)), 1e-30)), 6),
        "mean_token_norm": round(float(np.mean(np.linalg.norm(x, axis=-1))), 6),
    }


def decompose_rotation_mixing_step(
    x_in: np.ndarray,
    x_rot: np.ndarray,
    x_out: np.ndarray,
) -> dict[str, float]:
    """Exact per-token rotation (a) vs mixing (b) decomposition: ||dx||^2 = ||a||^2 + ||b||^2 + 2 a^T b."""
    xi = np.asarray(x_in, dtype=np.float64).reshape(-1, x_in.shape[-1])
    xr = np.asarray(x_rot, dtype=np.float64).reshape(-1, x_rot.shape[-1])
    xo = np.asarray(x_out, dtype=np.float64).reshape(-1, x_out.shape[-1])
    if xi.shape != xr.shape or xi.shape != xo.shape:
        raise ValueError(f"Mismatched shapes: {xi.shape}, {xr.shape}, {xo.shape}")

    a = xr - xi
    b = xo - xr
    dx = xo - xi
    n_in = np.maximum(np.linalg.norm(xi, axis=-1), 1e-12)
    n_out = np.maximum(np.linalg.norm(xo, axis=-1), 1e-12)
    a2 = np.sum(a * a, axis=-1)
    b2 = np.sum(b * b, axis=-1)
    dx2 = np.sum(dx * dx, axis=-1)
    ab2 = 2.0 * np.sum(a * b, axis=-1)
    ident_err = float(np.max(np.abs(dx2 - (a2 + b2 + ab2)) / np.maximum(a2 + b2, 1e-12)))

    na = np.sqrt(np.maximum(a2, 0.0))
    nb = np.sqrt(np.maximum(b2, 0.0))
    ndx = np.sqrt(np.maximum(dx2, 0.0))
    cos_ab = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)
    cancel_frac = ab2 / np.maximum(a2 + b2, 1e-12)

    cos_step = np.clip(np.sum(xi * xo, axis=-1) / (n_in * n_out), -1.0, 1.0)
    ang_rad = np.arccos(cos_step)
    rad_log = np.log(n_out / n_in)

    return {
        "rel_rot_a": round(float(np.mean(na / n_in)), 6),
        "rel_mix_b": round(float(np.mean(nb / n_in)), 6),
        "rel_net_dx": round(float(np.mean(ndx / n_in)), 6),
        "mean_cos_ab": round(float(np.mean(cos_ab)), 6),
        "mean_cancel_frac": round(float(np.mean(cancel_frac)), 6),
        "frac_cancelling_tokens": round(float(np.mean(ab2 < 0.0)), 6),
        "mean_angular_step_rad": round(float(np.mean(ang_rad)), 6),
        "mean_abs_radial_log": round(float(np.mean(np.abs(rad_log))), 6),
        "mean_signed_radial_log": round(float(np.mean(rad_log)), 6),
        "identity_max_rel_err": round(ident_err, 12),
    }
