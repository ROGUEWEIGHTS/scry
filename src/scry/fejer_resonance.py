# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 Fejér angular resonance diagnostics (`fejer_dirichlet_power`, `angles_from_v14_w_chan`, `analyze_so2_fejer_resonance`, `analyze_trajectory_phase_resonance`) distinguishing near-identity freeze from period-2/3/4 rotational resonance in norm-preserving SO(2) looped gates.
"""Pure-CPU FP64 Fejér kernel angular resonance diagnostics for SO(2) looped gates."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def fejer_dirichlet_power(turns: np.ndarray | Sequence[float], order: int = 12) -> np.ndarray:
    """Compute normalized Fejér power R^-2 |sum_{j=0}^{R-1} exp(2 pi i j x)|^2 in FP64."""
    r = int(order)
    if r < 1:
        raise ValueError(f"Expected order >= 1, got {r}")
    x = np.asarray(turns, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("turns must be finite")
    # Reduce modulo 1 to [-0.5, 0.5] to keep sin(pi x) numerically sharp.
    x_mod = x - np.round(x)
    denom = np.sin(math.pi * x_mod)
    near_int = np.abs(denom) < 1e-12
    safe_denom = np.where(near_int, 1.0, denom)
    num = np.sin(math.pi * r * x_mod)
    ratio = np.where(near_int, 1.0, (num / (r * safe_denom)) ** 2)
    return np.clip(ratio, 0.0, 1.0)


def angles_from_v14_w_chan(w_chan: np.ndarray | Sequence[float], g_max: float = 0.92) -> np.ndarray:
    """Convert raw Pythagorean v1.4 gate logits `w_chan` into nominal SO(2) angles (radians)."""
    w = np.asarray(w_chan, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(w)):
        raise ValueError("w_chan must be finite")
    sig = 1.0 / (1.0 + np.exp(-np.clip(w, -60.0, 60.0)))
    return (0.5 * math.pi * float(g_max)) * sig


def analyze_so2_fejer_resonance(
    angles_rad: np.ndarray | Sequence[float],
    *,
    periods: Sequence[int] = (1, 2, 3, 4),
    order: int = 12,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Fejér harmonic resonance F_p = R^-2 |D_R(p * theta / (2 pi))|^2 across channels.

    Classifies each channel into:
      - `identity_freeze`: F_1 >= threshold (and hence F_2, F_3 >= threshold)
      - `period2_resonant`: F_1 < threshold and F_2 >= threshold (near pi)
      - `period3_resonant`: F_1, F_2 < threshold and F_3 >= threshold (near 2 pi / 3)
      - `period4_resonant`: F_1, F_2, F_3 < threshold and F_4 >= threshold (near pi / 2)
      - `nonresonant`: otherwise
    """
    ang = np.asarray(angles_rad, dtype=np.float64).reshape(-1)
    if ang.size == 0 or not np.all(np.isfinite(ang)):
        raise ValueError("angles_rad must be non-empty and finite")
    p_list = tuple(int(p) for p in periods)
    if not p_list or any(p < 1 for p in p_list):
        raise ValueError("periods must be positive integers")

    turns = ang / (2.0 * math.pi)
    power_by_p: dict[int, np.ndarray] = {p: fejer_dirichlet_power(p * turns, order=order) for p in p_list}

    # Ensure standard periods 1..4 are available for regime classification.
    cls_p = {p: power_by_p[p] if p in power_by_p else fejer_dirichlet_power(p * turns, order=order) for p in (1, 2, 3, 4)}
    thr = float(threshold)
    m_id = cls_p[1] >= thr
    m_p2 = (~m_id) & (cls_p[2] >= thr)
    m_p3 = (~m_id) & (~m_p2) & (cls_p[3] >= thr)
    m_p4 = (~m_id) & (~m_p2) & (~m_p3) & (cls_p[4] >= thr)
    m_nr = (~m_id) & (~m_p2) & (~m_p3) & (~m_p4)

    n = float(ang.size)
    # Also compute nominal amplitude half-life -ln(2)/ln(cos(theta)) for direct comparison with Split-RAM.
    c_val = np.clip(np.abs(np.cos(ang)), 1e-12, 1.0 - 1e-12)
    half_lives = -math.log(2.0) / np.log(c_val)

    return {
        "n_channels": int(ang.size),
        "order": int(order),
        "threshold": round(thr, 4),
        "angle_rad_quantiles": {
            "min": round(float(np.min(ang)), 6),
            "p25": round(float(np.percentile(ang, 25)), 6),
            "median": round(float(np.median(ang)), 6),
            "p75": round(float(np.percentile(ang, 75)), 6),
            "max": round(float(np.max(ang)), 6),
            "mean": round(float(np.mean(ang)), 6),
        },
        "half_life_quantiles": {
            "min": round(float(np.min(half_lives)), 4),
            "median": round(float(np.median(half_lives)), 4),
            "max": round(float(np.max(half_lives)), 4),
        },
        "mean_fejer_power": {f"F{p}": round(float(np.mean(power_by_p[p])), 6) for p in p_list},
        "max_fejer_power": {f"F{p}": round(float(np.max(power_by_p[p])), 6) for p in p_list},
        "regime_fractions": {
            "identity_freeze": round(float(np.sum(m_id)) / n, 6),
            "period2_resonant": round(float(np.sum(m_p2)) / n, 6),
            "period3_resonant": round(float(np.sum(m_p3)) / n, 6),
            "period4_resonant": round(float(np.sum(m_p4)) / n, 6),
            "nonresonant": round(float(np.sum(m_nr)) / n, 6),
        },
    }


def analyze_trajectory_phase_resonance(
    phases_rad: np.ndarray | Sequence[Sequence[float]],
    *,
    periods: Sequence[int] = (1, 2, 3, 4),
    order: int = 12,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Analyze circular coherence and Fejér resonance across successive loop phase steps `(steps, channels)`."""
    arr = np.asarray(phases_rad, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("phases_rad must be finite 1D or 2D array with >= 1 step")
    z = np.exp(1j * arr)
    mean_z = np.mean(z, axis=0)
    coherence = np.abs(mean_z)
    mean_ang = np.angle(mean_z)
    spec = analyze_so2_fejer_resonance(mean_ang, periods=periods, order=order, threshold=threshold)
    spec["n_steps"] = int(arr.shape[0])
    spec["mean_circular_coherence"] = round(float(np.mean(coherence)), 6)
    spec["min_circular_coherence"] = round(float(np.min(coherence)), 6)
    return spec
