# Depends on: __future__, typing, numpy.
# Provides: Pure-FP64 O(D)- and neuron-permutation-invariant SwiGLU regime MRI (`analyze_swiglu_regime`, `classify_swiglu_regime`, `summarize_swiglu_depth_profile`) separating body positive-metric amplification (`du_cos >> 0, gu_cos ~ 0`), exit inhibition (`du_cos < 0`), and compiled specialist cartridges (`gu_cos >> 0`).
"""Pure-FP64 zero-data scry SwiGLU du_cos vs gu_cos regime diagnostic."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def classify_swiglu_regime(
    gu_cos_mean: float,
    du_cos_mean: float,
    du_pos_frac: float,
    du_strong_neg_frac: float,
    *,
    gu_abs_cos_mean: float | None = None,
) -> str:
    """Classify a SwiGLU block into its functional geometric regime from gauge-invariant (|gu_cos|, du_cos)."""
    gu_mag = abs(gu_cos_mean) if gu_abs_cos_mean is None else float(gu_abs_cos_mean)
    if gu_mag >= 0.40:
        return "compiled_cartridge"
    if gu_mag < 0.25 and du_cos_mean >= 0.15 and du_pos_frac >= 0.70:
        return "positive_metric_amplifier"
    if du_cos_mean <= -0.02 or (du_strong_neg_frac >= 0.20 and du_cos_mean < 0.05):
        return "exit_inhibitor"
    return "neutral_mixed"


def analyze_swiglu_regime(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    pre_norm: np.ndarray | None = None,
    post_norm: np.ndarray | None = None,
    strong_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute O(D) x P_neuron-invariant (du_cos, gu_cos, dg_cos) SwiGLU regime stats."""
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Incompatible SwiGLU shapes: gate={wg.shape}, up={wu.shape}, down={wd.shape}")
    d_ff, d_model = wg.shape

    if pre_norm is not None:
        g_pre = np.asarray(pre_norm, dtype=np.float64).reshape(-1)
        if g_pre.shape != (d_model,):
            raise ValueError(f"pre_norm shape {g_pre.shape} != ({d_model},)")
        wg = wg * g_pre[None, :]
        wu = wu * g_pre[None, :]
    if post_norm is not None:
        g_post = np.asarray(post_norm, dtype=np.float64).reshape(-1)
        if g_post.shape != (d_model,):
            raise ValueError(f"post_norm shape {g_post.shape} != ({d_model},)")
        wd = g_post[:, None] * wd

    ng = np.linalg.norm(wg, axis=1)
    nu = np.linalg.norm(wu, axis=1)
    nd = np.linalg.norm(wd, axis=0)
    # Guarded exact normalization preserves arbitrary nonzero (u -> a*u, d -> d/a) gauges (P1-R3)
    p_gu, p_du, p_dg = ng * nu, nd * nu, nd * ng
    gu = np.where(p_gu > 0.0, np.clip(np.sum(wg * wu, axis=1) / np.where(p_gu > 0.0, p_gu, 1.0), -1.0, 1.0), 0.0)
    du = np.where(p_du > 0.0, np.clip(np.sum(wd.T * wu, axis=1) / np.where(p_du > 0.0, p_du, 1.0), -1.0, 1.0), 0.0)
    dg = np.where(p_dg > 0.0, np.clip(np.sum(wd.T * wg, axis=1) / np.where(p_dg > 0.0, p_dg, 1.0), -1.0, 1.0), 0.0)

    # Trilinear energy weight ||g_i|| * ||u_i|| * ||d_i|| is invariant to (u_i -> a*u_i, d_i -> d_i/a)
    energy = ng * p_du
    e_sum = float(np.sum(energy))
    du_w = float(np.sum(energy * du) / e_sum) if e_sum > 0.0 else 0.0
    gu_w = float(np.sum(energy * gu) / e_sum) if e_sum > 0.0 else 0.0

    du_mean = float(np.mean(du))
    gu_mean = float(np.mean(gu))
    gu_abs_mean = float(np.mean(np.abs(gu)))
    dg_mean = float(np.mean(dg))
    du_pos_frac = float(np.mean(du > 0.0))
    du_strong_pos = float(np.mean(du > strong_threshold))
    du_strong_neg = float(np.mean(du < -strong_threshold))
    regime = classify_swiglu_regime(gu_mean, du_mean, du_pos_frac, du_strong_neg, gu_abs_cos_mean=gu_abs_mean)

    return {
        "d_model": int(d_model),
        "d_ff": int(d_ff),
        "regime": regime,
        "du_cos_mean": round(du_mean, 5),
        "du_cos_weighted": round(du_w, 5),
        "du_cos_median": round(float(np.median(du)), 5),
        "du_cos_p10": round(float(np.percentile(du, 10)), 5),
        "du_cos_p90": round(float(np.percentile(du, 90)), 5),
        "du_pos_frac": round(du_pos_frac, 5),
        "du_strong_pos_frac": round(du_strong_pos, 5),
        "du_strong_neg_frac": round(du_strong_neg, 5),
        "gu_cos_mean": round(gu_mean, 5),
        "gu_abs_cos_mean": round(gu_abs_mean, 5),
        "gu_cos_weighted": round(gu_w, 5),
        "gu_pos_frac": round(float(np.mean(gu > 0.0)), 5),
        "dg_cos_mean": round(dg_mean, 5),
        "wd_wu_ratio_median": round(float(np.median(nd / np.maximum(nu, 1e-300))), 4),
        "wg_wu_ratio_median": round(float(np.median(ng / np.maximum(nu, 1e-300))), 4),
    }


def summarize_swiglu_depth_profile(layer_profiles: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize body-amplifier vs exit-flip trajectory and wd/wu depth tilt across ordered layers."""
    if not layer_profiles:
        return {"n_layers": 0, "exit_flip_detected": False, "regime_counts": {}}
    dus = [float(p["du_cos_mean"]) for p in layer_profiles]
    gus = [float(p["gu_cos_mean"]) for p in layer_profiles]
    ratios = [float(p["wd_wu_ratio_median"]) for p in layer_profiles]
    n = len(dus)
    body_dus = dus[:-1] if n >= 2 else dus
    body_mean = float(np.mean(body_dus))
    exit_du = dus[-1]
    peak_idx = int(np.argmax(dus))

    counts: dict[str, int] = {}
    for p in layer_profiles:
        reg = str(p.get("regime", "unknown"))
        counts[reg] = counts.get(reg, 0) + 1

    depth_tilt = ratios[-1] / max(ratios[0], 1e-12)
    tilt_kind = "post_norm_ramp" if depth_tilt >= 1.5 else ("pre_norm_decay" if depth_tilt <= 0.6 else "balanced_flat")
    return {
        "n_layers": n,
        "body_du_cos_mean": round(body_mean, 5),
        "peak_du_cos": round(dus[peak_idx], 5),
        "peak_du_layer_idx": peak_idx,
        "exit_du_cos": round(exit_du, 5),
        "exit_du_drop": round(body_mean - exit_du, 5),
        "exit_flip_detected": bool(body_mean >= 0.15 and exit_du < 0.05),
        "mean_gu_cos": round(float(np.mean(gus)), 5),
        "wd_wu_first": round(ratios[0], 4),
        "wd_wu_last": round(ratios[-1], 4),
        "wd_wu_depth_ratio": round(depth_tilt, 4),
        "wd_wu_tilt_kind": tilt_kind,
        "regime_counts": counts,
    }
