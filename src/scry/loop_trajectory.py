# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 recurrent-loop trajectory geometry invariants (`partition_so2_channels_from_w_chan`, `compute_trajectory_geometry`, `compute_channel_split_trajectory`, `classify_trajectory_behavior`, `spearman_corr`) measuring total variation travel L_K, net displacement D_K, trajectory efficiency eta_K = D_K / (L_K + eps), spherical geodesic travel/efficiency, successive update alignment, and intrinsic SO(2) Slow-Highway vs Fast-Workspace decomposition.
"""Pure-CPU FP64 recurrent-loop trajectory geometry invariants for looped Transformers."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


def partition_so2_channels_from_w_chan(
    w_chan: np.ndarray,
    *,
    g_max: float = 0.92,
) -> dict[str, Any]:
    """Derive exact static SO(2) memory half-lives and Slow-Highway vs Fast-Workspace masks from `gate.w_chan`.

    Uses zero-input mixing angle `theta_c = (pi/2) * g_max * sigmoid(w_chan_c)`, retention
    `rho_c = cos(theta_c)`, and nominal amplitude half-life `tau_c = -1 / log2(rho_c)`.
    """
    w = np.asarray(w_chan, dtype=np.float64).reshape(-1)
    d = int(w.size)
    if d < 4 or not np.all(np.isfinite(w)):
        raise ValueError(f"Expected finite 1D w_chan with d >= 4, got shape {w.shape}")
    sig = 1.0 / (1.0 + np.exp(-np.clip(w, -40.0, 40.0)))
    theta = (0.5 * math.pi * float(g_max)) * sig
    rho = np.clip(np.cos(theta), 1e-12, 1.0 - 1e-12)
    tau = -1.0 / np.log2(rho)

    order = np.argsort(-tau, kind="mergesort")  # descending half-life (slowest first)
    half = d // 2
    q25 = max(1, d // 4)
    slow_half = np.sort(order[:half])
    fast_half = np.sort(order[half:])
    slow_q25 = np.sort(order[:q25])
    fast_q25 = np.sort(order[d - q25 :])
    block0_overlap = float(np.mean(slow_half < half))

    return {
        "d_model": d,
        "g_max": float(g_max),
        "theta_rad": theta,
        "rho": rho,
        "tau": tau,
        "indices": {
            "slow_half": slow_half,
            "fast_half": fast_half,
            "slow_q25": slow_q25,
            "fast_q25": fast_q25,
            "block0": np.arange(0, half, dtype=np.int64),
            "block1": np.arange(half, d, dtype=np.int64),
        },
        "summary": {
            "tau_min": round(float(np.min(tau)), 4),
            "tau_p10": round(float(np.percentile(tau, 10)), 4),
            "tau_p25": round(float(np.percentile(tau, 25)), 4),
            "tau_median": round(float(np.median(tau)), 4),
            "tau_p75": round(float(np.percentile(tau, 75)), 4),
            "tau_p90": round(float(np.percentile(tau, 90)), 4),
            "tau_max": round(float(np.max(tau)), 4),
            "slow_half_mean_tau": round(float(np.mean(tau[slow_half])), 4),
            "fast_half_mean_tau": round(float(np.mean(tau[fast_half])), 4),
            "slow_q25_mean_tau": round(float(np.mean(tau[slow_q25])), 4),
            "fast_q25_mean_tau": round(float(np.mean(tau[fast_q25])), 4),
            "slow_half_block0_overlap": round(block0_overlap, 4),
            "tau_ratio_p90_over_p10": round(
                float(np.percentile(tau, 90)) / max(float(np.percentile(tau, 10)), 1e-12), 4
            ),
        },
    }


def _agg(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    valid = a[np.isfinite(a)]
    if valid.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p10": float("nan"), "p90": float("nan")}
    return {
        "mean": round(float(np.mean(valid)), 6),
        "median": round(float(np.median(valid)), 6),
        "p10": round(float(np.percentile(valid, 10)), 6),
        "p90": round(float(np.percentile(valid, 90)), 6),
    }


def compute_trajectory_geometry(
    states: np.ndarray,
    *,
    start: int = 0,
    end: int | None = None,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute exact O(D)-gauge-invariant Euclidean and geodesic trajectory geometry on `(K+1, N, D)` states.

    Over loop window `[start, end]` (inclusive endpoints, `end - start >= 1`):
      - Total variation travel `L = sum_{k=start+1..end} ||h_k - h_{k-1}||_2`
      - Net displacement `D = ||h_end - h_start||_2`
      - Trajectory efficiency `eta = D / (L + eps)` in `[0, 1]`
      - Hyperspherical geodesic path `Theta_path`, net angle `Theta_disp`, angular efficiency `eta_ang`
      - Successive update alignment `cos(dh_k, dh_{k-1})` (unweighted & step-weighted), turning angle, oscillation frac
    """
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3 or arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite (K+1, N, D) states with K >= 1, got {arr.shape}")
    k_tot = arr.shape[0] - 1
    s_idx = int(start)
    e_idx = k_tot if end is None else int(end)
    if not (0 <= s_idx < e_idx <= k_tot):
        raise ValueError(f"Invalid window [{s_idx}, {e_idx}] for K={k_tot}")

    sub = arr[s_idx : e_idx + 1]  # (W+1, N, D)
    w_steps, n_tok, _ = sub.shape[0] - 1, sub.shape[1], sub.shape[2]
    diffs = sub[1:] - sub[:-1]  # (W, N, D)
    step_lens = np.linalg.norm(diffs, axis=-1)  # (W, N)
    state_norms = np.linalg.norm(sub, axis=-1)  # (W+1, N)
    start_norm = np.maximum(state_norms[0], eps)

    travel_l = np.sum(step_lens, axis=0)  # (N,)
    disp_d = np.linalg.norm(sub[-1] - sub[0], axis=-1)  # (N,)
    rel_travel = travel_l / start_norm
    rel_disp = disp_d / start_norm
    eta = disp_d / (travel_l + eps)

    # Hyperspherical geodesic path length & angular efficiency
    unit = sub / np.maximum(state_norms[..., None], eps)
    step_cos = np.clip(np.sum(unit[1:] * unit[:-1], axis=-1), -1.0, 1.0)
    step_ang = np.arccos(step_cos)  # (W, N)
    ang_travel = np.sum(step_ang, axis=0)
    ang_disp = np.arccos(np.clip(np.sum(unit[-1] * unit[0], axis=-1), -1.0, 1.0))
    ang_eta = ang_disp / (ang_travel + eps)

    # Radial drift ratio (0 on exact SO(2) sphere)
    rad_log_span = np.abs(np.log(np.maximum(state_norms[-1], eps) / start_norm))

    # Step decay ratio & per-step normalized travel
    step_decay = step_lens[-1] / (step_lens[0] + eps)
    per_step_rel = step_lens / np.maximum(state_norms[:-1], eps)

    # Successive update alignment cos(dh_k, dh_{k-1}) and discrete turning angle
    if w_steps >= 2:
        prev_d, curr_d = diffs[:-1], diffs[1:]
        prev_n, curr_n = step_lens[:-1], step_lens[1:]
        geom_w = np.sqrt(prev_n * curr_n)
        valid = geom_w > eps
        dots = np.sum(prev_d * curr_d, axis=-1)
        align = np.where(valid, np.clip(dots / np.where(valid, prev_n * curr_n, 1.0), -1.0, 1.0), np.nan)
        turn_ang = np.arccos(np.clip(align, -1.0, 1.0))
        has_any = np.any(valid, axis=0)
        align_mean = np.full(n_tok, np.nan, dtype=np.float64)
        align_w = np.full(n_tok, np.nan, dtype=np.float64)
        turn_mean = np.full(n_tok, np.nan, dtype=np.float64)
        osc_frac = np.full(n_tok, np.nan, dtype=np.float64)
        if np.any(has_any):
            align_mean[has_any] = np.nanmean(align[:, has_any], axis=0)
            turn_mean[has_any] = np.nanmean(turn_ang[:, has_any], axis=0)
            osc_frac[has_any] = np.nanmean((align[:, has_any] < 0.0).astype(np.float64), axis=0)
            w_sum = np.sum(np.where(valid[:, has_any], geom_w[:, has_any], 0.0), axis=0)
            align_w[has_any] = np.sum(np.where(valid[:, has_any], geom_w[:, has_any] * np.nan_to_num(align[:, has_any]), 0.0), axis=0) / np.maximum(w_sum, eps)
    else:
        align = np.zeros((0, n_tok), dtype=np.float64)
        align_mean = np.full(n_tok, np.nan, dtype=np.float64)
        align_w = np.full(n_tok, np.nan, dtype=np.float64)
        turn_mean = np.full(n_tok, np.nan, dtype=np.float64)
        osc_frac = np.full(n_tok, np.nan, dtype=np.float64)

    per_token = {
        "travel_L": travel_l,
        "disp_D": disp_d,
        "rel_travel": rel_travel,
        "rel_disp": rel_disp,
        "efficiency_eta": eta,
        "ang_travel_rad": ang_travel,
        "ang_disp_rad": ang_disp,
        "ang_efficiency": ang_eta,
        "rad_log_span": rad_log_span,
        "step_align_mean": align_mean,
        "step_align_weighted": align_w,
        "turning_angle_rad": turn_mean,
        "oscillation_frac": osc_frac,
        "step_decay_ratio": step_decay,
    }
    summary = {k: _agg(v) for k, v in per_token.items()}
    summary["window"] = [s_idx, e_idx]
    summary["n_steps"] = w_steps
    summary["n_tokens"] = n_tok
    summary["per_step_rel_len_median"] = [round(float(np.median(per_step_rel[t])), 6) for t in range(w_steps)]
    summary["per_step_ang_rad_median"] = [round(float(np.median(step_ang[t])), 6) for t in range(w_steps)]
    summary["per_step_align_median"] = [
        round(float(np.nanmedian(align[t])), 6) if np.any(np.isfinite(align[t])) else float("nan")
        for t in range(align.shape[0])
    ]
    return {"summary": summary, "per_token": per_token}


def compute_channel_split_trajectory(
    states: np.ndarray,
    w_chan: np.ndarray | None = None,
    *,
    g_max: float = 0.92,
    start: int = 0,
    end: int | None = None,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute trajectory geometry on full states and (when `w_chan` given) Slow-Highway vs Fast-Workspace channels."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    out: dict[str, Any] = {
        "full": compute_trajectory_geometry(arr, start=start, end=end, eps=eps),
    }
    if w_chan is None:
        return out

    part = partition_so2_channels_from_w_chan(w_chan, g_max=g_max)
    if part["d_model"] != arr.shape[-1]:
        raise ValueError(f"w_chan dim {part['d_model']} != state dim {arr.shape[-1]}")
    out["w_chan_summary"] = part["summary"]
    for name in ("slow_half", "fast_half", "slow_q25", "fast_q25"):
        idx = part["indices"][name]
        out[name] = compute_trajectory_geometry(arr[:, :, idx], start=start, end=end, eps=eps)

    sh_pt = out["slow_half"]["per_token"]
    fh_pt = out["fast_half"]["per_token"]
    sq_pt = out["slow_q25"]["per_token"]
    fq_pt = out["fast_q25"]["per_token"]
    out["slow_vs_fast_contrast"] = {
        "slow_over_fast_rel_travel": _agg(sh_pt["rel_travel"] / np.maximum(fh_pt["rel_travel"], eps)),
        "slow_over_fast_ang_travel": _agg(sh_pt["ang_travel_rad"] / np.maximum(fh_pt["ang_travel_rad"], eps)),
        "slow_minus_fast_eta": _agg(sh_pt["efficiency_eta"] - fh_pt["efficiency_eta"]),
        "slow_minus_fast_ang_eta": _agg(sh_pt["ang_efficiency"] - fh_pt["ang_efficiency"]),
        "slow_minus_fast_align_w": _agg(sh_pt["step_align_weighted"] - fh_pt["step_align_weighted"]),
        "q25_slow_over_fast_rel_travel": _agg(sq_pt["rel_travel"] / np.maximum(fq_pt["rel_travel"], eps)),
        "q25_slow_minus_fast_eta": _agg(sq_pt["efficiency_eta"] - fq_pt["efficiency_eta"]),
    }
    return out


def classify_trajectory_behavior(
    per_token: Mapping[str, np.ndarray],
    *,
    frozen_rel_travel: float = 0.05,
    high_eta: float = 0.65,
    low_eta: float = 0.35,
    osc_align_thr: float = -0.2,
    converge_decay_thr: float = 0.15,
) -> dict[str, Any]:
    """Tag each token trajectory as frozen / directional / curved / oscillating / wandering / converged."""
    rt = np.asarray(per_token["rel_travel"], dtype=np.float64).reshape(-1)
    eta = np.asarray(per_token["efficiency_eta"], dtype=np.float64).reshape(-1)
    aw = np.asarray(per_token["step_align_weighted"], dtype=np.float64).reshape(-1)
    dec = np.asarray(per_token["step_decay_ratio"], dtype=np.float64).reshape(-1)
    n = rt.size
    labels: list[str] = []
    for i in range(n):
        if rt[i] <= frozen_rel_travel:
            labels.append("frozen")
        elif np.isfinite(aw[i]) and aw[i] <= osc_align_thr and eta[i] <= low_eta:
            labels.append("oscillating")
        elif eta[i] <= low_eta:
            labels.append("wandering")
        elif eta[i] >= high_eta:
            labels.append("directional")
        elif dec[i] <= converge_decay_thr:
            labels.append("curved_converging")
        else:
            labels.append("curved_active")
    counts: dict[str, int] = {}
    for lb in labels:
        counts[lb] = counts.get(lb, 0) + 1
    fracs = {k: round(v / max(1, n), 4) for k, v in sorted(counts.items())}
    return {"n_tokens": n, "counts": counts, "fractions": fracs, "labels": labels}


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and xs[j] == xs[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Exact tie-aware Spearman rank correlation over finite pairs (pure NumPy FP64)."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"Mismatched lengths {a.size} vs {b.size}")
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if a.size < 3:
        return float("nan")
    ra, rb = _average_ranks(a), _average_ranks(b)
    va, vb = float(np.var(ra)), float(np.var(rb))
    if va <= 1e-30 or vb <= 1e-30:
        return 0.0
    return round(float(np.corrcoef(ra, rb)[0, 1]), 6)


def analyze_late_drift_coherence(
    states: np.ndarray,
    *,
    k_split: int = 4,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Measure whether late drift `(h_K - h_split)` is shared common-mode collapse vs token-specific continuation.

    Returns exact O(D)-invariant:
      - `continuation_cos`: per-token `cos(h_K - h_split, h_split - h_0)` (continuing early direction vs turning)
      - `common_mode_cos`: per-token cosine between unit late drift and population mean unit late drift
      - `common_mode_energy_share`: `||mean(unit_drift)||^2` in `[0, 1]` (`1.0` = all tokens drift identically!)
    """
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] <= k_split + 1 or arr.shape[1] < 2:
        raise ValueError(f"Need (K+1, N>=2, D) with K > {k_split}, got {arr.shape}")
    early_v = arr[k_split] - arr[0]  # (N, D)
    late_v = arr[-1] - arr[k_split]  # (N, D)
    en = np.maximum(np.linalg.norm(early_v, axis=-1), eps)
    ln = np.maximum(np.linalg.norm(late_v, axis=-1), eps)
    cont_cos = np.clip(np.sum(early_v * late_v, axis=-1) / (en * ln), -1.0, 1.0)

    u_late = late_v / ln[:, None]
    mean_u = np.mean(u_late, axis=0)
    cm_energy = float(np.sum(mean_u * mean_u))  # == mean pairwise cosine across all (i, j) pairs!
    mean_u_hat = mean_u / max(math.sqrt(cm_energy), eps)
    cm_cos = np.clip(u_late @ mean_u_hat, -1.0, 1.0)

    return {
        "k_split": int(k_split),
        "k_end": int(arr.shape[0] - 1),
        "common_mode_energy_share": round(cm_energy, 6),
        "continuation_cos": _agg(cont_cos),
        "common_mode_cos": _agg(cm_cos),
        "per_token": {"continuation_cos": cont_cos, "common_mode_cos": cm_cos},
    }

