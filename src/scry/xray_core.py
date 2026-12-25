# Depends on: math, pathlib, sys, typing, numpy, stretch_radar/metrics.py, arch_law/interventions.py, circuit_teams/anatomy.py, round3a_retrieval/eval_helpers.py, kv_compress/kv_scoring.py, bus_hijack/interchange.py.
# Provides: pure zero-data 3D X-ray API (layer O_M2+Q_M2 scan, static-cliff teams, KV budget masks, and static bus coupling).
"""Pure numerical core for the Tensor Geometry zero-data 3D LLM X-ray toolkit."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np


from .anatomy import extract_team_subspace, head_core_retention  # noqa: E402
from .diagnostics import prepare_readers, reader_diagnostics, scaling_status  # noqa: E402
from .eval_helpers import static_cliff_team  # noqa: E402
from .interchange import principal_subspace  # noqa: E402
from .interventions import rotate_mode2_independent  # noqa: E402
from .kv_scoring import effective_kv_memory_frac, select_full_kv_groups  # noqa: E402
from .metrics import ScalingOptions, analyze_3way_tensor, hosvd_core  # noqa: E402


def _mode2_collapse(tens, core_shape, seed, solver=ScalingOptions()):
    """Reuse the original core for retention only when its first axis still indexes heads."""
    core, _ = hosvd_core(tens, core_shape)
    raw = solver.fit(core, core.shape)
    if core.shape[0] == tens.shape[0]:
        full = np.sum(tens ** 2, axis=(1, 2))
        kept = np.sum(core ** 2, axis=(1, 2))
        retention = np.divide(kept, full, out=np.zeros_like(full), where=full > 0)
    else:
        retention = np.asarray(head_core_retention(tens, core_shape=core_shape)["retention"])
    rot_t = rotate_mode2_independent(tens, np.random.default_rng(seed))
    rot = solver.fit(rot_t, core_shape)
    status = scaling_status(raw, rot)
    a, b = raw["tensor_cond"], rot["tensor_cond"]
    return a, b, a / max(b, 1e-12), retention, status


def _writer_basis(wo, team, heads, requested):
    """Discard arbitrary left singular vectors that do not carry writer energy."""
    basis, meta = extract_team_subspace(wo, team, n_heads=heads, k=requested)
    s = np.asarray(meta["top_singular_values"])
    tolerance = s[0] * max(wo.shape[0], len(team)*(wo.shape[1]//heads)) * np.finfo(float).eps
    rank = int(np.count_nonzero(s > tolerance))
    if rank < basis.shape[1]:
        basis = basis[:, :rank].copy()
        energy = np.sum((basis.T @ wo)**2)
        total = np.sum(wo**2)
        fraction = float(energy / total) if total else 0.
        meta.update(k=rank, top_singular_values=s[:rank].tolist(),
                    full_oproj_energy_in_subspace_frac=fraction,
                    full_oproj_enrichment=fraction * wo.shape[0] / rank if rank else 0.)
    meta["requested_rank"] = requested
    return basis, meta


def analyze_layer_qo(
    w_o: np.ndarray,
    w_q: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    core_shape: tuple[int, int, int] | None = None,
    subspace_k: int = 8,
    seed: int = 2026,
    split_gated_q: bool = False,
    min_team_size: int = 3,
    solver: ScalingOptions = ScalingOptions(),
) -> tuple[dict, np.ndarray]:
    """Run zero-data 3D write+read X-ray on one attention layer; return (metrics_dict, U_team)."""
    wo = np.asarray(w_o, dtype=np.float64)
    wq = np.asarray(w_q, dtype=np.float64)
    if n_heads < 4 or n_kv_heads < 1 or subspace_k < 0:
        raise ValueError("Require at least four heads, positive KV count and nonnegative writer rank")
    if wo.ndim != 2 or not wo.size or wo.shape[1] % n_heads:
        raise ValueError("Expected O shaped (D, H*d)")
    d_model = wo.shape[0]
    head_dim = wo.shape[1] // n_heads
    if wq.shape != (wo.shape[1] * (2 if split_gated_q else 1), d_model):
        raise ValueError("Expected query rows per head and residual columns")
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}")
    gs = n_heads // n_kv_heads

    t_o = wo.T.reshape(n_heads, head_dim, d_model)
    if split_gated_q:
        t_q = wq.reshape(n_heads, head_dim * 2, d_model)[:, :head_dim, :]
    else:
        t_q = wq.reshape(n_heads, head_dim, d_model)

    eff_core = core_shape or (min(n_heads, 32), min(head_dim, 32), min(d_model, 32))
    o_raw, o_rot, o_m2, o_ret, o_fit = _mode2_collapse(t_o, eff_core, seed, solver)
    q_raw, q_rot, q_m2, q_ret, q_fit = _mode2_collapse(t_q, eff_core, seed + 1, solver)
    cliff_team, cliff_nonteam, cliff_ratio = static_cliff_team(o_ret, min_k=min_team_size)
    if subspace_k:
        u_team, u_meta = _writer_basis(wo, cliff_team, n_heads, subspace_k)
    else:
        u_team, u_meta = np.empty((d_model, 0)), {"k": 0, "requested_rank": 0, "skipped": True}

    o_grp_mean = [float(np.mean(o_ret[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)]
    o_grp_max = [float(np.max(o_ret[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)]
    q_grp_mean = [float(np.mean(q_ret[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)]
    q_grp_max = [float(np.max(q_ret[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)]

    row = {
        "n_heads": int(n_heads),
        "n_kv_heads": int(n_kv_heads),
        "head_dim": int(head_dim),
        "d_model": int(d_model),
        "core_shape": list(eff_core),
        "scaling": {"o": o_fit, "q": q_fit},
        "o_raw_cond": o_raw,
        "o_rot_m2_cond": o_rot,
        "o_m2": o_m2,
        "q_raw_cond": q_raw,
        "q_rot_m2_cond": q_rot,
        "q_m2": q_m2,
        "o_retention": [float(x) for x in o_ret],
        "q_retention": [float(x) for x in q_ret],
        "cliff_team_heads": cliff_team,
        "cliff_nonteam_heads": cliff_nonteam,
        "cliff_ratio": float(cliff_ratio),
        "team_subspace_meta": u_meta,
        "kv_groups": {
            "o_mean_ret": o_grp_mean,
            "o_max_ret": o_grp_max,
            "q_mean_ret": q_grp_mean,
            "q_max_ret": q_grp_max,
        },
    }
    return row, u_team


def build_kv_budget_mask(
    layer_rows: Sequence[dict],
    full_frac: float = 0.35,
    policy: str = "bidir_group",
    sink_size: int = 4,
    window_size: int = 128,
) -> dict:
    """Compute a (num_layers, n_kv_heads) Full-vs-Streaming KV mask using zero-data 3D geometry."""
    n_layers = len(layer_rows)
    if not n_layers or sink_size < 0 or window_size < 1:
        raise ValueError("Expected at least one layer, a nonnegative sink and a positive window")
    ids = [row.get("layer") for row in layer_rows]
    if any(i is not None for i in ids):
        if any(type(i) is not int or i < 0 for i in ids) or ids != sorted(set(ids)):
            raise ValueError("Layer IDs must be distinct and in depth order")
    if len({r.get("n_heads") for r in layer_rows}) != 1:
        raise ValueError("Inconsistent query head count")
    n_kv = int(layer_rows[0]["n_kv_heads"])
    if n_kv < 1 or any(row["n_kv_heads"] != n_kv for row in layer_rows):
        raise ValueError("Inconsistent KV group count")
    o_m2 = np.array([float(r["o_m2"]) for r in layer_rows], dtype=np.float64)
    q_m2 = np.array([float(r["q_m2"]) for r in layer_rows], dtype=np.float64)
    if any(not np.isfinite(a).all() or (a <= 0).any() for a in (o_m2,q_m2)):
        raise ValueError("Expected positive finite O/Q scores")
    o_log = np.log(np.maximum(o_m2, 1.0))
    q_log = np.log(np.maximum(q_m2, 1.0))

    o_max = np.array([r["kv_groups"]["o_max_ret"] for r in layer_rows], dtype=np.float64)
    o_mean = np.array([r["kv_groups"]["o_mean_ret"] for r in layer_rows], dtype=np.float64)
    q_mean = np.array([r["kv_groups"]["q_mean_ret"] for r in layer_rows], dtype=np.float64)
    for retention in (o_max,o_mean,q_mean):
        if (retention.shape != (n_layers,n_kv) or not np.isfinite(retention).all()
                or np.any(retention < 0) or np.any(retention > 1 + 1e-9)):
            raise ValueError("Invalid KV retention shape or value")

    if policy == "o_max":
        scores = o_log[:, None] * o_max
    elif policy == "o_prod":
        scores = o_log[:, None] * o_mean
    elif policy == "layer_qo":
        scores = np.repeat((o_log + q_log)[:, None], n_kv, axis=1) + 1e-3 * o_mean
    elif policy == "bidir_group":
        scores = np.maximum(o_log[:, None] * o_max, q_log[:, None] * q_mean)
    elif policy in ("composite_ov_qk", "unit_ov_qk", "early_hybrid"):
        from .circuit_extras import composite_kv_scores
        scores = composite_kv_scores(layer_rows, policy)
    else:
        raise ValueError(
            f"Unknown policy {policy!r}; expected o_max, o_prod, layer_qo, bidir_group, "
            "composite_ov_qk, unit_ov_qk, or early_hybrid"
        )

    if scores.shape != (n_layers, n_kv) or not np.isfinite(scores).all():
        raise ValueError("Expected a finite KV score for every layer and group")
    mask = select_full_kv_groups(scores, full_frac)
    realized = float(mask.mean())
    def _is_provisional(row):
        if policy in ("composite_ov_qk", "unit_ov_qk"):
            pairs = [row.get(k, {}).get("scaling", {}) for k in ("ov", "qk")]
        elif policy == "early_hybrid":
            pairs = [row.get("scaling", {}).get(k, {}) for k in ("o", "q")] + [
                row.get(k, {}).get("scaling", {}) for k in ("ov", "qk")
            ]
        else:
            pairs = [row.get("scaling", {}).get(k, {}) for k in ("o", "q")]
        return any(not pair.get(side, {}).get("converged", False) for pair in pairs for side in ("raw", "rotated"))

    return {
        "provisional_layers": [row.get("layer", idx) for idx, row in enumerate(layer_rows) if _is_provisional(row)],
        "policy": policy,
        "requested_full_frac": float(full_frac),
        "realized_full_frac": realized,
        "n_full_groups": int(mask.sum()),
        "total_groups": int(n_layers * n_kv),
        "mem_frac_4k": effective_kv_memory_frac(4096, realized, sink_size, window_size),
        "mem_frac_16k": effective_kv_memory_frac(16384, realized, sink_size, window_size),
        "score_matrix": scores.tolist(),
        "full_kv_mask": mask.astype(int).tolist(),
    }


def scan_bus_coupling(
    u_src: np.ndarray,
    w_q_dst: np.ndarray,
    w_k_dst: np.ndarray,
    w_v_dst: np.ndarray,
    u_dst: np.ndarray | None = None,
    pullback_k: int = 8,
    *,
    prepared_readers=None,
) -> tuple[dict, np.ndarray]:
    """Score the leading writer directions and select a Q pullback inside the wider source."""
    readers = prepared_readers or prepare_readers(w_q_dst, w_k_dst, w_v_dst)
    scores, u_pull, comparison = reader_diagnostics(u_src, readers, pullback_k)
    rank = comparison["selected_rank"]
    q_enr, k_enr, v_enr = scores["q"], scores["k"], scores["v"]
    pull_enr = comparison["q_selected"]
    write_cos: list[float] = []
    if u_dst is not None and u_dst.shape[1]:
        from .diagnostics import require_basis
        require_basis(u_dst)
        _, cosines = principal_subspace(u_src[:, :rank], u_dst[:, :pullback_k], k=min(4, rank, u_dst.shape[1]))
        write_cos = [float(c) for c in cosines[:4]]

    signals = [key for key, val in scores.items() if val >= 3.0]
    if write_cos and write_cos[0] >= 0.55:
        signals.append("write_overlap")

    if q_enr >= 3.0:
        bus_class = "serial_address_bus"
    elif v_enr >= 3.0:
        bus_class = "serial_value_bus"
    elif write_cos and write_cos[0] >= 0.55:
        bus_class = "parallel_write_bus"
    elif k_enr >= 3.0:
        bus_class = "key_reader"
    else:
        bus_class = "uncoupled"

    return {
        "signals": signals,
        "pullback": comparison,
        "causal_evidence": "untested",
        "coordinate_dependence": "raw_projections",
        "threshold_calibration": "untested",
        "q_enrichment": round(q_enr, 3),
        "k_enrichment": round(k_enr, 3),
        "v_enrichment": round(v_enr, 3),
        "q_pullback_enrichment": round(pull_enr, 3),
        "top4_write_cosines": write_cos,
        "classification": bus_class,
    }, u_pull
