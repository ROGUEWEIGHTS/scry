# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 Training-Clock & Trajectory Profiler invariants (`analyze_radial_diffusion`, `analyze_angular_path_efficiency`, `analyze_innovation_rank`, `analyze_displacement_prediction_skill`) measuring Pythagorean diffusion, angular path efficiency P_m, temporal innovation rank r_innov, and out-of-sample tangent prediction skill across periodic weight snapshots.
"""Pure-CPU FP64 Three-Clock Training Trajectory Profiler for `scry`."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _r2_linear(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.var(y)) <= 1e-30:
        return 0.0
    c = np.corrcoef(x, y)[0, 1]
    return float(c * c) if np.isfinite(c) else 0.0


def analyze_radial_diffusion(
    o_frames: Sequence[np.ndarray],
    v_frames: Sequence[np.ndarray],
    steps: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Decompose ||O V||_F = ||O||_F ||V||_F * align and test if ||O||_F^2, ||V||_F^2 scale linearly in step t."""
    n = len(o_frames)
    if n < 2 or len(v_frames) != n:
        raise ValueError("Need >= 2 paired (O, V) snapshots of equal length")
    t_arr = np.arange(n, dtype=np.float64) if steps is None else np.asarray(steps, dtype=np.float64)
    o_f2, v_f2, ov_f, align = [], [], [], []
    o_cum_d2, v_cum_d2 = [0.0], [0.0]
    for i in range(n):
        om = np.asarray(o_frames[i], dtype=np.float64)
        vm = np.asarray(v_frames[i], dtype=np.float64)
        no = float(np.linalg.norm(om))
        nv = float(np.linalg.norm(vm))
        # Handle either (D, D_v) @ (D_v, D) or matched shapes
        ov = om @ vm
        nov = float(np.linalg.norm(ov))
        o_f2.append(no * no)
        v_f2.append(nv * nv)
        ov_f.append(nov)
        align.append(nov / max(no * nv, 1e-30))
        if i > 0:
            o_prev = np.asarray(o_frames[i - 1], dtype=np.float64)
            v_prev = np.asarray(v_frames[i - 1], dtype=np.float64)
            o_cum_d2.append(o_cum_d2[-1] + float(np.sum((om - o_prev) ** 2)))
            v_cum_d2.append(v_cum_d2[-1] + float(np.sum((vm - v_prev) ** 2)))
    o_f2_a, v_f2_a, ov_a, al_a = map(np.asarray, (o_f2, v_f2, ov_f, align))
    o_d2_a, v_d2_a = np.asarray(o_cum_d2), np.asarray(v_cum_d2)
    return {
        "n_frames": n,
        "o_fro2_start_end": [round(float(o_f2_a[0]), 4), round(float(o_f2_a[-1]), 4)],
        "v_fro2_start_end": [round(float(v_f2_a[0]), 4), round(float(v_f2_a[-1]), 4)],
        "ov_fro_start_end": [round(float(ov_a[0]), 4), round(float(ov_a[-1]), 4)],
        "align_start_end": [round(float(al_a[0]), 6), round(float(al_a[-1]), 6)],
        "r2_o_fro2_vs_step": round(_r2_linear(t_arr, o_f2_a), 6),
        "r2_v_fro2_vs_step": round(_r2_linear(t_arr, v_f2_a), 6),
        "r2_ov_fro_vs_step": round(_r2_linear(t_arr, ov_a), 6),
        "r2_o_fro2_vs_cum_d2": round(_r2_linear(o_d2_a, o_f2_a), 6),
        "r2_v_fro2_vs_cum_d2": round(_r2_linear(v_d2_a, v_f2_a), 6),
    }


def _unit_vecs(frames: Sequence[np.ndarray]) -> np.ndarray:
    rows = []
    for w in frames:
        v = np.asarray(w, dtype=np.float64).reshape(-1)
        rows.append(v / max(float(np.linalg.norm(v)), 1e-30))
    return np.stack(rows, axis=0)


def analyze_angular_path_efficiency(frames: Sequence[np.ndarray]) -> dict[str, Any]:
    """Compute geodesic angular path efficiency P_m = d(U_0, U_m) / sum_j d(U_j, U_{j+1}) on the unit sphere."""
    if len(frames) < 2:
        raise ValueError("Need >= 2 snapshots")
    u = _unit_vecs(frames)
    step_cos = np.clip(np.sum(u[:-1] * u[1:], axis=-1), -1.0, 1.0)
    step_ang = np.arccos(step_cos)
    tot_len = float(np.sum(step_ang))
    net_ang = float(np.arccos(np.clip(float(np.sum(u[0] * u[-1])), -1.0, 1.0)))
    m = len(frames) - 1
    p_m = net_ang / max(tot_len, 1e-30)
    rw_ref = 1.0 / math.sqrt(max(1, m))
    return {
        "n_steps": m,
        "net_angle_rad": round(net_ang, 6),
        "total_path_rad": round(tot_len, 6),
        "path_efficiency_Pm": round(p_m, 6),
        "random_walk_ref_1_over_sqrt_m": round(rw_ref, 6),
        "efficiency_over_rw": round(p_m / max(rw_ref, 1e-12), 4),
    }


def _tangent_diffs(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Radius-removed tangent displacements D_i = U_{i+1} - (U_i . U_{i+1}) U_i."""
    u = _unit_vecs(frames)
    dots = np.sum(u[:-1] * u[1:], axis=-1, keepdims=True)
    return u[1:] - dots * u[:-1]


def analyze_innovation_rank(frames: Sequence[np.ndarray], *, remove_radius: bool = True) -> dict[str, Any]:
    """Compute temporal innovation rank r_innov = tr(K)^2 / tr(K^2) and consecutive cosine persistence."""
    if len(frames) < 3:
        raise ValueError("Need >= 3 snapshots for temporal innovation rank")
    if remove_radius:
        diffs = _tangent_diffs(frames)
    else:
        arr = np.stack([np.asarray(w, dtype=np.float64).reshape(-1) for w in frames], axis=0)
        diffs = arr[1:] - arr[:-1]
    k_mat = diffs @ diffs.T
    tr1 = float(np.trace(k_mat))
    tr2 = float(np.sum(k_mat * k_mat))
    r_innov = (tr1 * tr1) / max(tr2, 1e-30)
    # Consecutive signed cosine persistence c_j = <D_j, D_{j+1}> / (||D_j|| ||D_{j+1}||)
    norms = np.maximum(np.linalg.norm(diffs, axis=-1), 1e-30)
    consec = np.sum(diffs[:-1] * diffs[1:], axis=-1) / (norms[:-1] * norms[1:])
    eig = np.linalg.eigvalsh(k_mat)[::-1]
    top1_share = float(max(eig[0], 0.0) / max(tr1, 1e-30))
    return {
        "n_diffs": int(diffs.shape[0]),
        "remove_radius": bool(remove_radius),
        "r_innov": round(float(r_innov), 4),
        "top1_mode_energy": round(top1_share, 6),
        "mean_consecutive_cos": round(float(np.mean(consec)), 6),
        "min_consecutive_cos": round(float(np.min(consec)), 6),
        "max_consecutive_cos": round(float(np.max(consec)), 6),
    }


def analyze_displacement_prediction_skill(
    frames: Sequence[np.ndarray],
    *,
    ema_alpha: float = 0.5,
    n_rand_trials: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Out-of-sample Skill = 1 - ||D_{t+1} - D_hat||^2 / ||D_{t+1}||^2 on radius-removed tangents vs random control."""
    if len(frames) < 4:
        raise ValueError("Need >= 4 snapshots for out-of-sample displacement prediction skill")
    diffs = _tangent_diffs(frames)
    pers_skills, ema_skills, rand_skills = [], [], []
    rng = np.random.default_rng(seed)
    ema = diffs[0].copy()
    for t in range(1, diffs.shape[0]):
        target = diffs[t]
        t_e = max(float(np.sum(target * target)), 1e-30)
        # 1. Last-step persistence predictor (matched norm to previous step)
        pred_p = diffs[t - 1]
        pers_skills.append(1.0 - float(np.sum((target - pred_p) ** 2)) / t_e)
        # 2. EMA predictor
        pred_e = ema
        ema_skills.append(1.0 - float(np.sum((target - pred_e) ** 2)) / t_e)
        # 3. Matched-norm random tangent control
        p_norm = float(np.linalg.norm(pred_p))
        r_vals = []
        for _ in range(max(1, int(n_rand_trials))):
            z = rng.standard_normal(target.shape)
            z = z * (p_norm / max(float(np.linalg.norm(z)), 1e-30))
            r_vals.append(1.0 - float(np.sum((target - z) ** 2)) / t_e)
        rand_skills.append(float(np.mean(r_vals)))
        ema = (1.0 - float(ema_alpha)) * ema + float(ema_alpha) * target
    return {
        "n_eval_steps": int(diffs.shape[0] - 1),
        "persistence_skill_mean": round(float(np.mean(pers_skills)), 6),
        "ema_skill_mean": round(float(np.mean(ema_skills)), 6),
        "rand_ctrl_skill_mean": round(float(np.mean(rand_skills)), 6),
        "ema_excess_over_rand": round(float(np.mean(ema_skills) - np.mean(rand_skills)), 6),
        "positive_ema_frac": round(float(np.mean([s > 0.0 for s in ema_skills])), 4),
    }
