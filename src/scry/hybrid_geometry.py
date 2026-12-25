# Depends on: math, pathlib, sys, numpy, xray_core.py, circuit_extras.py, gauge_invariance/gauge_invariants.py, hybrid_coupling.py.
# Provides: pure FP64 zero-data Gated DeltaNet weight-geometry analysis and unified public exports for hybrid architecture X-ray.
"""Pure NumPy/FP64 Gated DeltaNet geometry core (re-exports coupling, indexer, readout, and prediction APIs)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np


from .circuit_extras import product_norm, ov_spectrum_sign  # noqa: E402
from .gauge_invariants import analyze_composite_bilinear, ov_factors_from_weights  # noqa: E402
from .hybrid_coupling import (  # noqa: E402, F401
    analyze_full_attn_extras,
    analyze_readout_alignment,
    orthonormal_row_basis,
    prepare_indexer_readers,
    scan_hybrid_bus_coupling,
    select_head_predictions,
)
from .xray_core import ScalingOptions, _mode2_collapse, _writer_basis  # noqa: E402


def _decay_profile(a_log: np.ndarray, dt_bias: np.ndarray) -> tuple[dict, np.ndarray]:
    """Compute exact baseline decay g0 = -exp(A_log) * softplus(dt_bias) and 6-token survival."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        decay_rate_0 = np.exp(np.asarray(a_log, float)) * np.logaddexp(0.0, np.asarray(dt_bias, float))
        half_life = math.log(2.0) / decay_rate_0
    if not np.all(np.isfinite(half_life) & (half_life > 0)):
        raise ValueError("Unresolved baseline decay rate or half-life")
    alpha_0 = np.exp(-decay_rate_0)
    surv_6 = alpha_0 ** 6
    return {
        "decay_rate_0": [float(x) for x in decay_rate_0],
        "alpha_0": [float(x) for x in alpha_0],
        "half_life_tokens": [float(x) for x in half_life],
        "survival_6tok": [float(x) for x in surv_6],
        "half_life_median": float(np.median(half_life)),
        "half_life_max": float(np.max(half_life)),
        "survival_6tok_mean": float(np.mean(surv_6)),
        "n_heads_hl_ge_6": int(np.sum(half_life >= 6.0)),
    }, surv_6


def _conv1d_profile(conv_weight: np.ndarray, key_dim: int, n_v_heads: int, d_v: int) -> dict:
    """Compute depthwise causal conv1d tap-energy profile (taps 0..K-2 = history, K-1 = current)."""
    cw = np.asarray(conv_weight, dtype=np.float64)
    if cw.ndim == 3 and cw.shape[1] == 1:
        cw = cw[:, 0, :]
    total_c = 2 * key_dim + n_v_heads * d_v
    if cw.ndim != 2 or cw.shape[0] != total_c or cw.shape[1] < 1:
        raise ValueError(f"Expected conv1d shape ({total_c}, [1,] K), got {conv_weight.shape}")
    k_len = cw.shape[1]
    e = cw * cw

    def _agg(block: np.ndarray) -> tuple[list[float], float]:
        taps = np.sum(block, axis=0)
        tot = float(np.sum(taps))
        if tot <= 0.0:
            return [0.0] * k_len, 0.0
        fracs = taps / tot
        hist = float(np.sum(fracs[:-1])) if k_len > 1 else 0.0
        return [round(float(x), 6) for x in fracs], round(hist, 6)

    q_taps, q_hist = _agg(e[:key_dim])
    k_taps, k_hist = _agg(e[key_dim : 2 * key_dim])
    v_e = e[2 * key_dim :].reshape(n_v_heads, d_v, k_len).sum(axis=1)
    v_tot = np.sum(v_e, axis=1)
    v_frac = np.divide(v_e, v_tot[:, None], out=np.zeros_like(v_e), where=v_tot[:, None] > 0.0)
    v_hist = np.sum(v_frac[:, :-1], axis=1) if k_len > 1 else np.zeros(n_v_heads, dtype=np.float64)
    return {
        "kernel_size": int(k_len),
        "q_tap_energy_frac": q_taps, "q_history_energy_frac": q_hist,
        "k_tap_energy_frac": k_taps, "k_history_energy_frac": k_hist,
        "v_tap_energy_frac": [[round(float(x), 6) for x in row] for row in v_frac],
        "v_history_energy_frac": [float(x) for x in v_hist],
        "v_history_energy_frac_mean": round(float(np.mean(v_hist)), 6),
    }


def _rank_pct(values: np.ndarray, *, rel_tol: float = 1e-10, abs_tol: float = 1e-12) -> np.ndarray:
    """Tie-aware average percentile rank in (0, 1] with numerical tolerance for exact ties."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        base = float(arr[order[i]])
        while j < n and math.isclose(float(arr[order[j]]), base, rel_tol=rel_tol, abs_tol=abs_tol):
            j += 1
        avg_rank = 0.5 * (i + j + 1) / float(n)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _ov_head_frobs(a_ov: np.ndarray, b_ov: np.ndarray) -> np.ndarray:
    """Exact O(D)/GL(d_v)-invariant Frobenius norms ||W_{O,h} W_{V,h}||_F per value head."""
    return np.array([
        product_norm(a_ov[h], b_ov[h])
        for h in range(a_ov.shape[0])
    ], dtype=np.float64)


def _gate_steer_norms(
    w_z: np.ndarray | None, w_a: np.ndarray | None, w_b: np.ndarray | None,
    n_v_heads: int, d_v: int, d_model: int,
) -> dict[str, list[float] | None]:
    """Compute per-value-head Frobenius norms of output (z), decay (a), and write (b) gates."""
    out: dict[str, list[float] | None] = {"z_frob": None, "a_frob": None, "b_frob": None}
    val_dim = n_v_heads * d_v
    if w_z is not None:
        wz = np.asarray(w_z, dtype=np.float64)
        if wz.shape != (val_dim, d_model):
            raise ValueError(f"Expected w_z shape {(val_dim, d_model)}, got {wz.shape}")
        out["z_frob"] = [float(x) for x in np.linalg.norm(wz.reshape(n_v_heads, d_v, d_model), axis=(1, 2))]
    for name, mat in (("a_frob", w_a), ("b_frob", w_b)):
        if mat is not None:
            arr = np.asarray(mat, dtype=np.float64)
            if arr.shape != (n_v_heads, d_model):
                raise ValueError(f"Expected {name} shape {(n_v_heads, d_model)}, got {arr.shape}")
            out[name] = [float(x) for x in np.linalg.norm(arr, axis=1)]
    return out


def analyze_gated_deltanet_layer(
    w_qkv: np.ndarray, w_o: np.ndarray, a_log: np.ndarray, dt_bias: np.ndarray, *,
    n_k_heads: int, d_k: int, n_v_heads: int, d_v: int,
    conv_weight: np.ndarray | None = None,
    w_z: np.ndarray | None = None, w_a: np.ndarray | None = None, w_b: np.ndarray | None = None,
    core_shape: tuple[int, int, int] | None = None, subspace_k: int = 16,
    seed: int = 2026, min_team_size: int = 3, solver: ScalingOptions = ScalingOptions(),
) -> tuple[dict, dict]:
    """Run exact zero-data weight-geometry analysis on one Gated DeltaNet linear-attention layer."""
    wqkv, wo = np.asarray(w_qkv, dtype=np.float64), np.asarray(w_o, dtype=np.float64)
    al, dt = np.asarray(a_log, dtype=np.float64).ravel(), np.asarray(dt_bias, dtype=np.float64).ravel()
    key_dim, val_dim, d_model = int(n_k_heads) * int(d_k), int(n_v_heads) * int(d_v), wo.shape[0]
    if (n_k_heads < 1 or n_v_heads < 4 or d_k < 1 or d_v < 1 or subspace_k < 0
            or wqkv.shape != (2 * key_dim + val_dim, d_model) or wo.shape != (d_model, val_dim)
            or al.shape != (n_v_heads,) or dt.shape != (n_v_heads,)):
        raise ValueError("Incompatible Gated DeltaNet tensor shapes or head counts")

    w_q, w_v = wqkv[:key_dim], wqkv[2 * key_dim :]
    decay_info, surv_6 = _decay_profile(al, dt)
    conv_info = _conv1d_profile(conv_weight, key_dim, n_v_heads, d_v) if conv_weight is not None else None
    hist_frac = np.asarray(conv_info["v_history_energy_frac"], dtype=np.float64) if conv_info else np.zeros(n_v_heads)

    t_o = wo.T.reshape(n_v_heads, d_v, d_model)
    t_v = w_v.reshape(n_v_heads, d_v, d_model)
    t_q = w_q.reshape(n_k_heads, d_k, d_model)
    eff_v = core_shape or (min(n_v_heads, 32), min(d_v, 32), min(d_model, 32))
    eff_q = (
        (min(core_shape[0], n_k_heads), min(core_shape[1], d_k), min(core_shape[2], d_model))
        if core_shape is not None
        else (min(n_k_heads, 32), min(d_k, 32), min(d_model, 32))
    )
    o_raw, o_rot, o_m2, o_ret, o_fit = _mode2_collapse(t_o, eff_v, seed, solver)
    v_raw, v_rot, v_m2, v_ret, v_fit = _mode2_collapse(t_v, eff_v, seed + 1, solver)
    q_raw, q_rot, q_m2, q_ret, q_fit = _mode2_collapse(t_q, eff_q, seed + 2, solver)

    a_ov, b_ov = ov_factors_from_weights(w_v, wo, n_v_heads, n_v_heads)
    ov_frob = _ov_head_frobs(a_ov, b_ov)
    ov_core = (min(eff_v[0], n_v_heads), min(eff_v[2], d_model), min(eff_v[2], d_model))
    unit_ov, _ = analyze_composite_bilinear(
        a_ov, b_ov, core_shape=ov_core, subspace_k=0, seed=seed + 500,
        orient_right_vectors=True, unit_normalize=True, min_team_size=min_team_size, solver=solver,
    )
    ov_sign = ov_spectrum_sign(w_v, wo, n_v_heads, n_v_heads)

    o_frob, v_frob = np.linalg.norm(t_o, axis=(1, 2)), np.linalg.norm(t_v, axis=(1, 2))
    uov_ret = np.asarray(unit_ov["retention"], dtype=np.float64)
    bus_score = uov_ret * surv_6
    unified_ov_score = _rank_pct(ov_frob) * _rank_pct(uov_ret) * _rank_pct(surv_6)
    mem_write_score, conv_score = ov_frob * surv_6, hist_frac * ov_frob

    half = max(1, n_v_heads // 2)
    long_heads = sorted(int(h) for h in np.argsort(-bus_score, kind="mergesort")[:half])
    if subspace_k > 0:
        u_all, u_all_meta = _writer_basis(wo, list(range(n_v_heads)), n_v_heads, subspace_k)
        u_long, u_long_meta = _writer_basis(wo, long_heads, n_v_heads, subspace_k)
    else:
        empty = np.empty((d_model, 0), dtype=np.float64)
        u_all, u_all_meta = empty, {"k": 0, "requested_rank": 0, "skipped": True}
        u_long, u_long_meta = empty.copy(), {"k": 0, "requested_rank": 0, "skipped": True}

    gate_norms = _gate_steer_norms(w_z, w_a, w_b, n_v_heads, d_v, d_model)
    fits = {"o": o_fit, "v": v_fit, "q": q_fit, "unit_ov": unit_ov["scaling"]}
    unfinished = [f"{k}.{side}" for k, pair in fits.items() for side, f in pair.items() if not f["converged"]]
    top_n = min(8, n_v_heads)
    row = {
        "layer_type": "linear_attention",
        "n_k_heads": int(n_k_heads), "d_k": int(d_k),
        "n_v_heads": int(n_v_heads), "d_v": int(d_v), "d_model": int(d_model),
        "decay": decay_info, "conv1d": conv_info,
        "o_raw_cond": o_raw, "o_rot_m2_cond": o_rot, "o_m2": o_m2,
        "v_raw_cond": v_raw, "v_rot_m2_cond": v_rot, "v_m2": v_m2,
        "q_raw_cond": q_raw, "q_rot_m2_cond": q_rot, "q_m2": q_m2,
        "o_retention": [float(x) for x in o_ret],
        "v_retention": [float(x) for x in v_ret],
        "q_retention": [float(x) for x in q_ret],
        "unit_ov": unit_ov, "ov_sign": ov_sign,
        "o_frob": [float(x) for x in o_frob],
        "v_frob": [float(x) for x in v_frob],
        "ov_frob": [float(x) for x in ov_frob],
        **gate_norms,
        "head_bus_score": [float(x) for x in bus_score],
        "head_unified_ov_score": [float(x) for x in unified_ov_score],
        "head_memory_write_score": [float(x) for x in mem_write_score],
        "head_conv_score": [float(x) for x in conv_score],
        "summary": {
            "bus_score_mean": float(np.mean(bus_score)),
            "bus_score_max": float(np.max(bus_score)),
            "bus_score_top8_mean": float(np.mean(np.sort(bus_score)[-top_n:])),
            "unified_ov_score_top8_mean": float(np.mean(np.sort(unified_ov_score)[-top_n:])),
            "memory_write_score_top8_mean": float(np.mean(np.sort(mem_write_score)[-top_n:])),
            "conv_score_mean": float(np.mean(conv_score)),
        },
        "long_memory_heads": long_heads,
        "writer_subspaces": {"u_all": u_all_meta, "u_long": u_long_meta},
        "scaling": fits, "unfinished_solves": unfinished,
    }
    return row, {"u_all": u_all, "u_long": u_long, "long_memory_heads": long_heads}
