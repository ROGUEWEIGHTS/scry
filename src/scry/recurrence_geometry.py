# Depends on: __future__, math, typing, numpy, scry.cohomological_spectral, scry.recurrence_ops.
# Provides: Pure-CPU FP64 noncommutative recurrence geometry (`analyze_noncommutative_core`, `analyze_schedule_geometry`, `analyze_spatiotemporal_knockout`, `discover_recurrent_windows`) plus re-exported operator builders from `scry.recurrence_ops`.
"""Pure-CPU FP64 static noncommutative recurrence, 2D spatiotemporal knockout, and window geometry."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .cohomological_spectral import resolvent_holomorphy_audit
from .recurrence_ops import (
    compose_knockout_schedule,
    compose_recurrence_schedule,
    project_ov_operator,
    suffix_operator,
    swiglu_stein_jacobian,
    validate_layer_ops,
)

__all__ = [
    "analyze_noncommutative_core",
    "analyze_schedule_geometry",
    "analyze_spatiotemporal_knockout",
    "compose_knockout_schedule",
    "compose_recurrence_schedule",
    "discover_recurrent_windows",
    "project_ov_operator",
    "swiglu_stein_jacobian",
]


def _shannon_erank(svs: np.ndarray) -> float:
    e = np.maximum(np.asarray(svs, dtype=np.float64) ** 2, 0.0)
    tot = float(np.sum(e))
    if tot <= 1e-30:
        return 0.0
    p = e / tot
    pos = p[p > 1e-15]
    return float(math.exp(-float(np.sum(pos * np.log(pos)))))


def _frob_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a, "fro"))
    nb = float(np.linalg.norm(b, "fro"))
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0
    return float(np.clip(np.sum(a * b) / (na * nb), -1.0, 1.0))


def _nonnormality(mat: np.ndarray) -> float:
    e2 = float(np.sum(mat * mat))
    if e2 <= 1e-30:
        return 0.0
    comm = mat @ mat.T - mat.T @ mat
    return float(np.linalg.norm(comm, "fro") / e2)


def analyze_noncommutative_core(layer_ops: Sequence[np.ndarray]) -> dict[str, Any]:
    """Quantify Lie commutators [F, S_w], nested brackets, and operator-splitting symmetry."""
    ops = validate_layer_ops(layer_ops)
    n = len(ops)
    d = ops[0].shape[0]
    eye = np.eye(d, dtype=np.float64)
    f_op = suffix_operator(ops, n)
    df = f_op - eye
    f_norm = max(float(np.linalg.norm(f_op, "fro")), 1e-30)
    df_norm = max(float(np.linalg.norm(df, "fro")), 1e-30)

    pair_comm = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        di = ops[i] - eye
        ni = max(float(np.linalg.norm(di, "fro")), 1e-30)
        for j in range(i + 1, n):
            dj = ops[j] - eye
            nj = max(float(np.linalg.norm(dj, "fro")), 1e-30)
            c = ops[i] @ ops[j] - ops[j] @ ops[i]
            pair_comm[i, j] = pair_comm[j, i] = float(np.linalg.norm(c, "fro") / (ni * nj))

    suffix_rows: list[dict[str, Any]] = []
    for w in range(1, n):
        s_op = suffix_operator(ops, w)
        ds = s_op - eye
        s_norm = max(float(np.linalg.norm(s_op, "fro")), 1e-30)
        ds_norm = max(float(np.linalg.norm(ds, "fro")), 1e-30)

        comm = f_op @ s_op - s_op @ f_op
        comm_frob = float(np.linalg.norm(comm, "fro"))
        sv_c = np.linalg.svd(comm, compute_uv=False)
        nested_f = f_op @ comm - comm @ f_op
        nested_s = s_op @ comm - comm @ s_op

        fsf = f_op @ s_op @ f_op
        ffs = f_op @ f_op @ s_op
        sff = s_op @ f_op @ f_op
        d_ffs_sff = float(np.linalg.norm(ffs - sff, "fro"))
        midpoint_def = float(np.linalg.norm(fsf - 0.5 * (ffs + sff), "fro"))
        sym_part = 0.5 * (f_op @ s_op + s_op @ f_op)

        suffix_rows.append({
            "suffix_width": w,
            "comm_frob": round(comm_frob, 6),
            "comm_rel_total": round(comm_frob / (f_norm * s_norm), 6),
            "comm_rel_delta": round(comm_frob / (df_norm * ds_norm), 6),
            "comm_erank": round(_shannon_erank(sv_c), 4),
            "comm_top1_share": round(float((sv_c[0] ** 2) / max(float(np.sum(sv_c ** 2)), 1e-30)), 6) if sv_c.size else 0.0,
            "nested_f_rel_delta": round(float(np.linalg.norm(nested_f, "fro")) / (df_norm * df_norm * ds_norm), 6),
            "nested_s_rel_delta": round(float(np.linalg.norm(nested_s, "fro")) / (df_norm * ds_norm * ds_norm), 6),
            "comm_sym_cos": round(_frob_cos(comm, sym_part), 6),
            "splitting_fsf_vs_ffs": round(float(np.linalg.norm(fsf - ffs, "fro")) / max(float(np.linalg.norm(fsf, "fro")), 1e-30), 6),
            "splitting_fsf_vs_sff": round(float(np.linalg.norm(fsf - sff, "fro")) / max(float(np.linalg.norm(fsf, "fro")), 1e-30), 6),
            "splitting_midpoint_ratio": round(midpoint_def / d_ffs_sff, 6) if d_ffs_sff > 1e-12 else 0.0,
            "suffix_nonnormality": round(_nonnormality(s_op), 6),
        })

    return {
        "n_layers": n,
        "dim": d,
        "full_core_nonnormality": round(_nonnormality(f_op), 6),
        "full_core_delta_frob": round(float(np.linalg.norm(df, "fro")), 6),
        "pairwise_comm_rel_delta": [[round(float(x), 6) for x in row] for row in pair_comm],
        "mean_pairwise_comm_rel_delta": round(float(np.mean(pair_comm[np.triu_indices(n, 1)])), 6) if n > 1 else 0.0,
        "suffixes": suffix_rows,
    }


def analyze_schedule_geometry(
    layer_ops: Sequence[np.ndarray],
    schedules: Mapping[str, Sequence[int]],
    *,
    mode: str = "anchored",
    eta: float | None = None,
    exit_average: bool = False,
    input_basis: np.ndarray | None = None,
    readout_basis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare candidate schedules via O(r)-invariant singular, boundary, and step-trajectory metrics."""
    ops = validate_layer_ops(layer_ops)
    d = ops[0].shape[0]
    e_in = np.eye(d, dtype=np.float64) if input_basis is None else np.asarray(input_basis, dtype=np.float64)
    r_out = np.eye(d, dtype=np.float64) if readout_basis is None else np.asarray(readout_basis, dtype=np.float64)
    if e_in.shape[0] != d or r_out.shape[0] != d:
        raise ValueError(f"Boundary basis dim mismatch: op dim {d}, in={e_in.shape}, out={r_out.shape}")

    rows: dict[str, dict[str, Any]] = {}
    final_ops: dict[str, np.ndarray] = {}
    for name, sched in schedules.items():
        comp = compose_recurrence_schedule(ops, sched, mode=mode, eta=eta, exit_average=exit_average)
        m_fin = comp["final_operator"]
        f_op = comp["full_core"]
        net_upd = m_fin - f_op
        final_ops[name] = m_fin

        sv_m = np.linalg.svd(m_fin, compute_uv=False)
        sv_u = np.linalg.svd(net_upd, compute_uv=False)
        eigs = np.linalg.eigvals(m_fin)
        holo = resolvent_holomorphy_audit(m_fin)

        base_io = r_out.T @ f_op @ e_in
        fin_io = r_out.T @ m_fin @ e_in
        upd_io = fin_io - base_io
        sv_upd_io = np.linalg.svd(upd_io, compute_uv=False)
        base_io_frob = max(float(np.linalg.norm(base_io, "fro")), 1e-30)

        deltas = comp["deltas"]
        step_norms = [float(np.linalg.norm(dm, "fro")) for dm in deltas]
        total_travel = float(sum(step_norms))
        net_disp = float(np.linalg.norm(comp["passes"][-1] - f_op, "fro"))
        op_eta = net_disp / max(total_travel, 1e-30)
        step_aligns = [_frob_cos(deltas[i], deltas[i - 1]) for i in range(1, len(deltas))]

        rows[name] = {
            "schedule": [int(w) for w in sched],
            "extra_layer_calls": int(sum(sched)),
            "layer_inventory": [sum(1 for w in sched if len(ops) - w <= li) for li in range(len(ops))],
            "spectral_radius": round(float(np.max(np.abs(eigs))) if eigs.size else 0.0, 6),
            "trace": round(float(np.trace(m_fin)), 6),
            "op_norm": round(float(sv_m[0]) if sv_m.size else 0.0, 6),
            "frob_norm": round(float(np.linalg.norm(sv_m)), 6),
            "erank": round(_shannon_erank(sv_m), 4),
            "update_frob": round(float(np.linalg.norm(sv_u)), 6),
            "update_erank": round(_shannon_erank(sv_u), 4),
            "update_rel_to_core": round(float(np.linalg.norm(sv_u)) / max(float(np.linalg.norm(f_op, "fro")), 1e-30), 6),
            "nonnormality": round(_nonnormality(m_fin), 6),
            "kreiss_lower_bound": holo["kreiss_lower_bound"],
            "readout_transport_gain": round(float(np.linalg.norm(fin_io, "fro")) / base_io_frob, 6),
            "readout_update_rel": round(float(np.linalg.norm(upd_io, "fro")) / base_io_frob, 6),
            "readout_update_cos": round(_frob_cos(upd_io, base_io), 6),
            "readout_update_erank": round(_shannon_erank(sv_upd_io), 4),
            "op_traj_efficiency": round(op_eta, 6),
            "op_step_norms": [round(x, 6) for x in step_norms],
            "op_step_aligns": [round(x, 6) for x in step_aligns],
            "mean_op_step_align": round(float(np.mean(step_aligns)), 6) if step_aligns else 0.0,
        }

    names = list(schedules.keys())
    pairwise_diff: dict[str, float] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            num = float(np.linalg.norm(final_ops[a] - final_ops[b], "fro"))
            den = max(0.5 * (float(np.linalg.norm(final_ops[a], "fro")) + float(np.linalg.norm(final_ops[b], "fro"))), 1e-30)
            pairwise_diff[f"{a}_vs_{b}"] = round(num / den, 6)

    return {
        "mode": mode,
        "eta": (1.0 if mode == "unanchored" else eta),
        "exit_average": bool(exit_average),
        "schedules": rows,
        "pairwise_operator_rel_diff": pairwise_diff,
    }


def analyze_spatiotemporal_knockout(
    layer_ops: Sequence[np.ndarray],
    k_passes: int = 4,
    *,
    mode: str = "prelude",
    eta: float = 0.85,
    input_basis: np.ndarray | None = None,
    readout_basis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact O(r)-invariant 2D (layer, pass) knockout operator sensitivity matrix."""
    ops = validate_layer_ops(layer_ops)
    n_layers = len(ops)
    d = ops[0].shape[0]
    e_in = np.eye(d, dtype=np.float64) if input_basis is None else np.asarray(input_basis, dtype=np.float64)
    r_out = np.eye(d, dtype=np.float64) if readout_basis is None else np.asarray(readout_basis, dtype=np.float64)

    m_base = compose_knockout_schedule(ops, k_passes, mode=mode, eta=eta)
    base_frob = max(float(np.linalg.norm(m_base, "fro")), 1e-30)
    base_io = r_out.T @ m_base @ e_in
    base_io_frob = max(float(np.linalg.norm(base_io, "fro")), 1e-30)

    rel_mat = np.zeros((n_layers, k_passes), dtype=np.float64)
    rd_mat = np.zeros((n_layers, k_passes), dtype=np.float64)
    for li in range(n_layers):
        for pi in range(k_passes):
            m_ko = compose_knockout_schedule(ops, k_passes, omit_layer=li, omit_pass=pi, mode=mode, eta=eta)
            diff = m_ko - m_base
            rel_mat[li, pi] = float(np.linalg.norm(diff, "fro") / base_frob)
            rd_mat[li, pi] = float(np.linalg.norm(r_out.T @ diff @ e_in, "fro") / base_io_frob)

    return {
        "n_layers": n_layers,
        "k_passes": int(k_passes),
        "mode": mode,
        "eta": float(eta),
        "rel_frob_sensitivity": [[round(float(x), 6) for x in row] for row in rel_mat],
        "readout_sensitivity": [[round(float(x), 6) for x in row] for row in rd_mat],
        "layer_mean_sensitivity": [round(float(x), 6) for x in np.mean(rel_mat, axis=1)],
        "pass_mean_sensitivity": [round(float(x), 6) for x in np.mean(rel_mat, axis=0)],
    }


def discover_recurrent_windows(
    layer_deltas: Sequence[np.ndarray],
    *,
    window_size: int = 4,
    readout_basis: np.ndarray | None = None,
    eta_eval: float = 0.25,
) -> dict[str, Any]:
    """Zero-data scan of all contiguous windows [a, a+W-1] over projected layer perturbations Delta_l.

    Reports raw interpretable geometric axes alongside structural baselines (middle-layer distance,
    layer Frobenius norm, effective rank) so every hypothesis can be independently falsified.
    """
    deltas = validate_layer_ops(layer_deltas)
    n_total = len(deltas)
    w = int(window_size)
    if not (2 <= w <= n_total):
        raise ValueError(f"window_size={w} invalid for n_layers={n_total}")
    d = deltas[0].shape[0]
    eye = np.eye(d, dtype=np.float64)
    r_out = None if readout_basis is None else np.asarray(readout_basis, dtype=np.float64)
    if r_out is not None and r_out.shape[0] != d:
        raise ValueError(f"readout_basis shape {r_out.shape} incompatible with op dim {d}")

    layer_norms = [float(np.linalg.norm(dm, "fro")) for dm in deltas]
    layer_eranks = [_shannon_erank(np.linalg.svd(dm, compute_uv=False)) for dm in deltas]
    mid_center = 0.5 * float(n_total - 1)

    windows: list[dict[str, Any]] = []
    for a in range(n_total - w + 1):
        b = a + w - 1
        win_deltas = deltas[a : b + 1]
        win_ops = [eye + dm for dm in win_deltas]
        f_win = suffix_operator(win_ops, w)
        df_win = f_win - eye

        na, nb = max(layer_norms[a], 1e-30), max(layer_norms[b], 1e-30)
        term_entry_coupling = float(np.linalg.norm(deltas[a] @ deltas[b], "fro") / (na * nb))
        term_entry_cos = _frob_cos(deltas[a], deltas[b])

        adj_cos = [_frob_cos(win_deltas[i + 1], win_deltas[i]) for i in range(w - 1)]
        mean_adj_cos = float(np.mean(adj_cos))
        mean_adj_orth = float(np.mean([1.0 - abs(c) for c in adj_cos]))

        rho_f = float(np.max(np.abs(np.linalg.eigvals(f_win))))
        rho_df = float(np.max(np.abs(np.linalg.eigvals(df_win))))
        m_anch = (1.0 - eta_eval) * eye + eta_eval * f_win
        holo_anch = resolvent_holomorphy_audit(m_anch)
        sv_f = np.linalg.svd(f_win, compute_uv=False)
        sv_df = np.linalg.svd(df_win, compute_uv=False)
        cond_f = float(sv_f[0] / max(sv_f[-1], 1e-12)) if sv_f.size else 1.0

        nc = analyze_noncommutative_core(win_ops)
        comm_t1 = nc["suffixes"][0]["comm_rel_delta"] if nc["suffixes"] else 0.0

        readout_align = None
        if r_out is not None:
            proj = r_out.T @ df_win
            df_n = max(float(np.linalg.norm(df_win, "fro")), 1e-30)
            readout_align = round(float(np.linalg.norm(proj, "fro") / df_n) * math.sqrt(d / float(r_out.shape[1])), 6)

        center = 0.5 * float(a + b)
        windows.append({
            "window": [a, b],
            "depth_frac": round(center / max(float(n_total - 1), 1.0), 4),
            "middle_distance": round(abs(center - mid_center) / float(n_total), 6),
            "mean_layer_frob": round(float(np.mean(layer_norms[a : b + 1])), 6),
            "mean_layer_erank": round(float(np.mean(layer_eranks[a : b + 1])), 4),
            "terminal_entry_coupling": round(term_entry_coupling, 6),
            "terminal_entry_cos": round(term_entry_cos, 6),
            "mean_adj_cos": round(mean_adj_cos, 6),
            "mean_adj_orth": round(mean_adj_orth, 6),
            "core_spectral_radius": round(rho_f, 6),
            "delta_spectral_radius": round(rho_df, 6),
            "anchored_spectral_radius": round(float(holo_anch["spectral_radius"]), 6),
            "anchored_kreiss_lb": holo_anch["kreiss_lower_bound"],
            "core_cond": round(cond_f, 4),
            "core_erank": round(_shannon_erank(sv_f), 4),
            "delta_erank": round(_shannon_erank(sv_df), 4),
            "core_nonnormality": round(_nonnormality(f_win), 6),
            "comm_full_vs_last_rel": round(comm_t1, 6),
            "mean_pairwise_comm_rel": nc["mean_pairwise_comm_rel_delta"],
            "readout_alignment": readout_align,
        })

    return {
        "n_layers": n_total,
        "window_size": w,
        "op_dim": d,
        "eta_eval": float(eta_eval),
        "windows": windows,
    }
