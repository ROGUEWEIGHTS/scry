# Depends on: math, pathlib, sys, typing, numpy, hybrid_coupling.py, gauge_invariance/gauge_invariants.py, xray_core.py.
# Provides: O(D)-invariant cross-layer routing subspaces, directed edge enrichments (Full/Lin all 4 families), and bridge/highway graph summaries.
"""Pure NumPy/FP64 cross-layer routing primitives for hybrid Gated DeltaNet + Full-Attention models."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np


from .gauge_invariants import analyze_composite_bilinear, ov_factors_from_weights  # noqa: E402
from .hybrid_coupling import select_head_predictions  # noqa: E402
from .xray_core import ScalingOptions  # noqa: E402


def _effective_rank(svs: np.ndarray) -> float:
    from .circuit_extras import energy_rank
    return energy_rank(np.asarray(svs, dtype=np.float64))


def _left_basis_and_svs(mat: np.ndarray, max_rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Return trimmed top left singular vectors (D, r) and full singular values of `mat` (D, M)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0 or max_rank <= 0:
        return np.empty((arr.shape[0] if arr.ndim == 2 else 0, 0), dtype=np.float64), np.empty(0, dtype=np.float64)
    u, s, _ = np.linalg.svd(arr, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.empty((arr.shape[0], 0), dtype=np.float64), s
    tol = s[0] * max(arr.shape) * np.finfo(float).eps
    rank = min(int(max_rank), int(np.count_nonzero(s > tol)))
    return np.ascontiguousarray(u[:, :rank]), s


def _top_row_basis(mat: np.ndarray, max_rank: int) -> np.ndarray:
    """Fast O(D)-covariant leading right singular vectors (D, r) of `mat` (M, D) via compact Gram."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0 or max_rank <= 0:
        return np.empty((arr.shape[1] if arr.ndim == 2 else 0, 0), dtype=np.float64)
    m, d = arr.shape
    gram = (arr @ arr.T) if m <= d else (arr.T @ arr)
    vals, vecs = np.linalg.eigh(0.5 * (gram + gram.T))
    order = np.argsort(vals)[::-1]
    if vals[order[0]] <= 0.0:
        return np.empty((d, 0), dtype=np.float64)
    keep = order[vals[order] > vals[order[0]] * max(m, d) * np.finfo(float).eps][: int(max_rank)]
    if keep.size == 0:
        return np.empty((d, 0), dtype=np.float64)
    return np.ascontiguousarray(np.linalg.qr(arr.T @ vecs[:, keep], mode="reduced")[0]) if m <= d else np.ascontiguousarray(vecs[:, keep])


def prepare_reader_matrix(w: np.ndarray, basis_k: int = 16) -> tuple[np.ndarray, float, np.ndarray]:
    """Precompute FP64 reader matrix, squared Frobenius norm, and top right singular basis."""
    arr = np.asarray(w, dtype=np.float64)
    w_sq = float(np.einsum("ij,ij->", arr, arr))
    v_top = _top_row_basis(arr, min(basis_k, arr.shape[0], arr.shape[1])) if w_sq > 0.0 else np.empty((arr.shape[1], 0))
    return arr, w_sq, v_top


def _principal_cosines(u_a: np.ndarray, u_b: np.ndarray, eval_k: int) -> list[float]:
    """Exact O(D)-invariant top-4 principal cosines between leading `eval_k` columns of U_a, U_b."""
    if u_a.ndim != 2 or u_b.ndim != 2 or u_a.shape[1] == 0 or u_b.shape[1] == 0:
        return []
    ka, kb = min(eval_k, u_a.shape[1]), min(eval_k, u_b.shape[1])
    cos = np.clip(np.linalg.svd(u_a[:, :ka].T @ u_b[:, :kb], compute_uv=False), 0.0, 1.0)
    return [float(c) for c in cos[:4]]


def subspace_enrichment(
    u_src: np.ndarray, w_dst: np.ndarray, eval_k: int = 8, *,
    w_sq: float | None = None, v_dst: np.ndarray | None = None,
) -> dict:
    """Exact O(D)-invariant enrichment (||W U||_F^2 / ||W||_F^2) / (r / D) and top-4 principal cosines."""
    if int(eval_k) <= 0:
        raise ValueError(f"eval_k must be positive, got {eval_k}")
    u, w = np.asarray(u_src, dtype=np.float64), np.asarray(w_dst, dtype=np.float64)
    if u.ndim != 2 or w.ndim != 2 or u.shape[0] != w.shape[1]:
        raise ValueError(f"Incompatible shapes u_src={u.shape}, w_dst={w.shape}")
    d_model, rank = u.shape[0], min(int(eval_k), u.shape[1])
    denom = float(np.einsum("ij,ij->", w, w)) if w_sq is None else float(w_sq)
    if rank <= 0 or w.shape[0] == 0 or denom <= 0.0:
        return {"enrichment": 0.0, "top4_cosines": [], "eval_rank": 0}
    u_eval = u[:, :rank]
    from .diagnostics import require_basis
    require_basis(u_eval)
    proj = w @ u_eval
    enr = float(np.einsum("ij,ij->", proj, proj) * d_model / (denom * rank))
    v_basis = _top_row_basis(w, min(rank, w.shape[0], d_model)) if v_dst is None else v_dst
    require_basis(v_basis)
    return {"enrichment": enr, "top4_cosines": _principal_cosines(u_eval, v_basis, rank), "eval_rank": int(rank)}


def _ov_frobs_from_wo_wv(w_v: np.ndarray, w_o: np.ndarray, n_v_heads: int) -> np.ndarray:
    """Exact O(D)/GL(d_v)-invariant Frobenius norms ||W_{O,h} W_{V,h}||_F per value head."""
    a_ov, b_ov = ov_factors_from_weights(w_v, w_o, n_v_heads, n_v_heads)
    from .circuit_extras import product_norm
    return np.array([product_norm(a,b) for a,b in zip(a_ov,b_ov)])


def extract_linear_bus_subspaces(
    w_o: np.ndarray, w_v: np.ndarray | None, head_bus_score: Sequence[float], o_frob: Sequence[float] | None,
    survival_6tok: Sequence[float], ov_frob: Sequence[float] | None, n_v_heads: int,
    top_k: int = 8, subspace_k: int = 16, *, n_k_heads: int | None = None,
    half_life_tokens: Sequence[float] | None = None, conv_v_hist: Sequence[float] | None = None,
    a_frob: Sequence[float] | None = None, b_frob: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract active-k working-memory writer subspace U_bus8, norm-matched U_ctrl8, and capacity metrics."""
    wo = np.asarray(w_o, dtype=np.float64)
    if wo.ndim != 2 or n_v_heads < 2 or wo.shape[1] % n_v_heads != 0:
        raise ValueError(f"Invalid w_o shape {wo.shape} for n_v_heads={n_v_heads}")
    d_model, d_v = wo.shape[0], wo.shape[1] // n_v_heads
    wo_h = wo.reshape(d_model, n_v_heads, d_v)

    scores, surv = np.asarray(head_bus_score, dtype=np.float64), np.asarray(survival_6tok, dtype=np.float64)
    ofrob = np.linalg.norm(wo_h, axis=(0, 2)) if o_frob is None else np.asarray(o_frob, dtype=np.float64)
    if ov_frob is not None:
        ovf = np.asarray(ov_frob, dtype=np.float64)
    elif w_v is not None:
        ovf = _ov_frobs_from_wo_wv(w_v, wo, n_v_heads)
    else:
        raise ValueError("Provide either ov_frob or w_v to compute bus8_ov_frob")
    if any(arr.shape != (n_v_heads,) for arr in (scores, surv, ofrob, ovf)):
        raise ValueError("Per-head vectors must all have length n_v_heads")

    eff_k = min(int(top_k), n_v_heads // 2)
    pred = select_head_predictions({"head_bus_score": scores, "o_frob": ofrob}, top_k=eff_k, score_key="head_bus_score", control_strategy="norm_matched")
    h_bus, h_ctrl = pred["candidate_heads"], pred["control_heads"]
    k_bus = sorted({(h * int(n_k_heads)) // n_v_heads for h in h_bus}) if n_k_heads else None

    u_bus, s_bus = _left_basis_and_svs(wo_h[:, h_bus, :].reshape(d_model, eff_k * d_v), subspace_k)
    u_ctrl, s_ctrl = _left_basis_and_svs(wo_h[:, h_ctrl, :].reshape(d_model, eff_k * d_v), subspace_k)
    mean_opt = lambda seq: float(np.mean(np.asarray(seq, dtype=np.float64)[h_bus])) if seq is not None else None
    hl_arr = np.asarray(half_life_tokens, dtype=np.float64) if half_life_tokens is not None else None
    metrics = {
        "top_k": int(eff_k), "bus_heads": h_bus, "ctrl_heads": h_ctrl, "k_bus_heads": k_bus,
        "bus8_rank": int(u_bus.shape[1]), "ctrl8_rank": int(u_ctrl.shape[1]),
        "bus8_o_frob": float(np.linalg.norm(s_bus)), "ctrl8_o_frob": float(np.linalg.norm(s_ctrl)),
        "bus8_ov_frob": math.hypot(*ovf[h_bus]),
        "bus8_weighted_ov": float(np.sum(ovf[h_bus] * surv[h_bus])),
        "bus8_spectral_norm": float(s_bus[0]) if s_bus.size else 0.0,
        "bus8_eff_rank": _effective_rank(s_bus), "bus8_score_mean": float(np.mean(scores[h_bus])),
        "hl_max": float(np.max(hl_arr)) if hl_arr is not None else None,
        "hl_top8_mean": float(np.mean(hl_arr[h_bus])) if hl_arr is not None else None,
        "surv6_top8_mean": float(np.mean(surv[h_bus])), "conv_v_top8_mean": mean_opt(conv_v_hist),
        "a_frob_top8_mean": mean_opt(a_frob), "b_frob_top8_mean": mean_opt(b_frob),
    }
    return u_bus, u_ctrl, metrics


def extract_full_attn_subspace(
    w_o: np.ndarray, w_v: np.ndarray, n_heads: int, n_kv_heads: int,
    subspace_k: int = 16, seed: int = 2026, *, solver: ScalingOptions = ScalingOptions(),
) -> tuple[np.ndarray, np.ndarray, list[int], dict]:
    """Extract O(D)-covariant full-attention writer subspace for top unit_OV heads plus full W_O."""
    wo, wv = np.asarray(w_o, dtype=np.float64), np.asarray(w_v, dtype=np.float64)
    if n_heads < 4 or n_kv_heads < 1 or n_heads % n_kv_heads or wo.shape[1] % n_heads != 0:
        raise ValueError("Incompatible full-attention head dimensions")
    d_model, head_dim = wo.shape[0], wo.shape[1] // n_heads
    if wv.shape != (n_kv_heads * head_dim, d_model):
        raise ValueError(f"Expected w_v shape {(n_kv_heads * head_dim, d_model)}, got {wv.shape}")

    a_ov, b_ov = ov_factors_from_weights(wv, wo, n_heads, n_kv_heads)
    ov_core = (min(n_heads, 32), min(d_model, 32), min(d_model, 32))
    unit_ov, _ = analyze_composite_bilinear(
        a_ov, b_ov, core_shape=ov_core, subspace_k=0, seed=seed,
        orient_right_vectors=True, unit_normalize=True, min_team_size=min(3, n_heads), solver=solver,
    )
    ret = np.asarray(unit_ov["retention"], dtype=np.float64)
    raw_conv, cliff_ratio = bool(unit_ov["scaling"]["raw"]["converged"]), float(unit_ov["cliff_ratio"])
    if raw_conv and math.isfinite(cliff_ratio) and cliff_ratio > 1.0 + 1e-10 and unit_ov["cliff_team_heads"]:
        team_heads, team_source = sorted(int(h) for h in unit_ov["cliff_team_heads"]), "static_cliff_team"
    else:
        k_team = min(n_heads, max(4, n_heads // 4))
        team_heads, team_source = sorted(int(h) for h in np.argsort(-ret, kind="mergesort")[:k_team]), "top_unit_ov_retention"

    wo_team = wo.reshape(d_model, n_heads, head_dim)[:, team_heads, :].reshape(d_model, len(team_heads) * head_dim)
    u_team, s_team = _left_basis_and_svs(wo_team, subspace_k)
    u_all, s_all = _left_basis_and_svs(wo, subspace_k)
    meta = {
        "n_heads": int(n_heads), "n_kv_heads": int(n_kv_heads), "head_dim": int(head_dim),
        "team_heads": team_heads, "team_source": team_source,
        "unit_ov_raw_converged": raw_conv, "unit_ov_cliff_ratio": cliff_ratio,
        "unit_ov_retention": [float(x) for x in ret],
        "team_rank": int(u_team.shape[1]), "all_rank": int(u_all.shape[1]),
        "team_o_frob": float(np.linalg.norm(s_team)), "all_o_frob": float(np.linalg.norm(s_all)),
        "team_spectral_norm": float(s_team[0]) if s_team.size else 0.0, "team_eff_rank": _effective_rank(s_team),
    }
    return u_team, u_all, team_heads, meta


def _ratio(num: float, den: float) -> float:
    return float(num / max(den, 1e-12)) if num > 0.0 else 0.0


def score_edges_into_linear_dst(
    dst_layer: int, sources: Sequence[Mapping[str, object]], w_qkv: np.ndarray, *,
    n_k_heads: int, d_k: int, n_v_heads: int, d_v: int, bus_heads: Sequence[int],
    k_bus_heads: Sequence[int] | None = None, w_z: np.ndarray | None = None,
    w_a: np.ndarray | None = None, w_b: np.ndarray | None = None,
    u_dst_write: np.ndarray | None = None, eval_k: int = 8,
) -> list[dict]:
    """Score all upstream Full->Lin and Lin->Lin edges entering one Gated DeltaNet destination layer."""
    wqkv = np.asarray(w_qkv, dtype=np.float64)
    key_dim, val_dim, d_model = int(n_k_heads) * int(d_k), int(n_v_heads) * int(d_v), wqkv.shape[1]
    if wqkv.shape != (2 * key_dim + val_dim, d_model):
        raise ValueError(f"Expected w_qkv shape {(2 * key_dim + val_dim, d_model)}, got {wqkv.shape}")
    h_bus = [int(h) for h in bus_heads]
    k_bus = [int(h) for h in k_bus_heads] if k_bus_heads is not None else sorted({(h * n_k_heads) // n_v_heads for h in h_bus})
    wq_all, wk_all, wv_all = wqkv[:key_dim], wqkv[key_dim : 2 * key_dim], wqkv[2 * key_dim :]

    mats = {
        "v_bus8": prepare_reader_matrix(wv_all.reshape(n_v_heads, d_v, d_model)[h_bus].reshape(-1, d_model), eval_k),
        "k_bus8": prepare_reader_matrix(wk_all.reshape(n_k_heads, d_k, d_model)[k_bus].reshape(-1, d_model), eval_k),
        "q_bus8": prepare_reader_matrix(wq_all.reshape(n_k_heads, d_k, d_model)[k_bus].reshape(-1, d_model), eval_k),
        "v_all": prepare_reader_matrix(wv_all, eval_k), "k_all": prepare_reader_matrix(wk_all, eval_k),
        "q_all": prepare_reader_matrix(wq_all, eval_k),
    }
    if w_z is not None:
        mats["z_bus8"] = prepare_reader_matrix(np.asarray(w_z, dtype=np.float64).reshape(n_v_heads, d_v, d_model)[h_bus].reshape(-1, d_model), eval_k)
    if w_a is not None:
        mats["a_bus8"] = prepare_reader_matrix(np.asarray(w_a, dtype=np.float64)[h_bus], eval_k)
    if w_b is not None:
        mats["b_bus8"] = prepare_reader_matrix(np.asarray(w_b, dtype=np.float64)[h_bus], eval_k)

    edges: list[dict] = []
    for src in sources:
        src_layer = int(src["layer"])
        if src_layer >= dst_layer:
            continue
        u_p = src["u_primary"]
        ev = {name: subspace_enrichment(u_p, w, eval_k, w_sq=wsq, v_dst=vb) for name, (w, wsq, vb) in mats.items()}
        w_cos = _principal_cosines(u_p, u_dst_write, eval_k) if u_dst_write is not None else []
        u_ctrl = src.get("u_ctrl")
        ctrl_v = subspace_enrichment(u_ctrl, mats["v_bus8"][0], eval_k, w_sq=mats["v_bus8"][1], v_dst=mats["v_bus8"][2])["enrichment"] if u_ctrl is not None else None
        edges.append({
            "family": "Full->Lin" if src["layer_type"] == "full_attention" else "Lin->Lin",
            "src_layer": src_layer, "dst_layer": int(dst_layer),
            "v_bus8_enr": ev["v_bus8"]["enrichment"], "k_bus8_enr": ev["k_bus8"]["enrichment"], "q_bus8_enr": ev["q_bus8"]["enrichment"],
            "z_bus8_enr": ev["z_bus8"]["enrichment"] if "z_bus8" in ev else None,
            "a_bus8_enr": ev["a_bus8"]["enrichment"] if "a_bus8" in ev else None,
            "b_bus8_enr": ev["b_bus8"]["enrichment"] if "b_bus8" in ev else None,
            "v_all_enr": ev["v_all"]["enrichment"], "k_all_enr": ev["k_all"]["enrichment"], "q_all_enr": ev["q_all"]["enrichment"],
            "v_bus8_ctrl_enr": ctrl_v, "v_bus8_vs_ctrl": _ratio(ev["v_bus8"]["enrichment"], ctrl_v) if ctrl_v is not None else None,
            "v_bus8_top4_cos": ev["v_bus8"]["top4_cosines"], "write_top4_cosines": w_cos, "write_cos_max": w_cos[0] if w_cos else 0.0,
        })
    return edges


def score_edges_into_full_dst(
    dst_layer: int, sources: Sequence[Mapping[str, object]], w_q_full: np.ndarray, w_k: np.ndarray, w_v: np.ndarray, *,
    n_heads: int, n_kv_heads: int, head_dim: int, split_gated_q: bool = True,
    dst_team_heads: Sequence[int] | None = None, w_index_qk: np.ndarray | None = None,
    indexer_n_heads: int | None = None, indexer_kv_heads: int | None = None, indexer_head_dim: int | None = None,
    u_dst_write: np.ndarray | None = None, eval_k: int = 8,
) -> list[dict]:
    """Score all upstream Lin->Full and Full->Full edges entering one Full-Attention destination layer."""
    wq_f, wk, wv = np.asarray(w_q_full, dtype=np.float64), np.asarray(w_k, dtype=np.float64), np.asarray(w_v, dtype=np.float64)
    d_model = wk.shape[1]
    if split_gated_q:
        qg = wq_f.reshape(n_heads, 2 * head_dim, d_model)
        q_h, w_q, w_gate = qg[:, :head_dim, :], qg[:, :head_dim, :].reshape(n_heads * head_dim, d_model), qg[:, head_dim:, :].reshape(n_heads * head_dim, d_model)
    else:
        q_h, w_q, w_gate = wq_f.reshape(n_heads, head_dim, d_model), wq_f, None

    mats = {"q": prepare_reader_matrix(w_q, eval_k), "k": prepare_reader_matrix(wk, eval_k), "v": prepare_reader_matrix(wv, eval_k)}
    if w_gate is not None:
        mats["gate"] = prepare_reader_matrix(w_gate, eval_k)
    if dst_team_heads:
        mats["q_top"] = prepare_reader_matrix(q_h[[int(h) for h in dst_team_heads]].reshape(-1, d_model), eval_k)
    if w_index_qk is not None:
        wi, iq_rows = np.asarray(w_index_qk, dtype=np.float64), int(indexer_n_heads) * int(indexer_head_dim)
        mats["indexer_q"], mats["indexer_k"] = prepare_reader_matrix(wi[:iq_rows], eval_k), prepare_reader_matrix(wi[iq_rows:], eval_k)

    edges: list[dict] = []
    for src in sources:
        src_layer = int(src["layer"])
        if src_layer >= dst_layer:
            continue
        u_p = src["u_primary"]
        ev = {name: subspace_enrichment(u_p, w, eval_k, w_sq=wsq, v_dst=vb) for name, (w, wsq, vb) in mats.items()}
        w_cos = _principal_cosines(u_p, u_dst_write, eval_k) if u_dst_write is not None else []
        u_ctrl = src.get("u_ctrl")
        cq = subspace_enrichment(u_ctrl, mats["q"][0], eval_k, w_sq=mats["q"][1], v_dst=mats["q"][2])["enrichment"] if u_ctrl is not None else None
        cv = subspace_enrichment(u_ctrl, mats["v"][0], eval_k, w_sq=mats["v"][1], v_dst=mats["v"][2])["enrichment"] if u_ctrl is not None else None
        edges.append({
            "family": "Lin->Full" if src["layer_type"] == "linear_attention" else "Full->Full",
            "src_layer": src_layer, "dst_layer": int(dst_layer),
            "q_enr": ev["q"]["enrichment"], "k_enr": ev["k"]["enrichment"], "v_enr": ev["v"]["enrichment"],
            "gate_enr": ev["gate"]["enrichment"] if "gate" in ev else None,
            "q_top_enr": ev["q_top"]["enrichment"] if "q_top" in ev else None,
            "indexer_q_enr": ev["indexer_q"]["enrichment"] if "indexer_q" in ev else None,
            "indexer_k_enr": ev["indexer_k"]["enrichment"] if "indexer_k" in ev else None,
            "q_ctrl_enr": cq, "v_ctrl_enr": cv,
            "q_bus_vs_ctrl_ratio": _ratio(ev["q"]["enrichment"], cq) if cq is not None else None,
            "v_bus_vs_ctrl_ratio": _ratio(ev["v"]["enrichment"], cv) if cv is not None else None,
            "q_top4_cos": ev["q"]["top4_cosines"], "write_top4_cosines": w_cos, "write_cos_max": w_cos[0] if w_cos else 0.0,
        })
    return edges


def _edge_primary_score(edge: Mapping[str, object]) -> float:
    return float(edge["v_bus8_enr"]) if edge["family"] in ("Full->Lin", "Lin->Lin") else float(edge["q_enr"])


def _linear_layer_routing_row(
    node: Mapping[str, object], f_in: Sequence[Mapping[str, object]], f_out: Sequence[Mapping[str, object]],
    l_in: Sequence[Mapping[str, object]], l_out: Sequence[Mapping[str, object]], full_layers: Sequence[int],
) -> dict:
    """Aggregate inbound/outbound routing statistics and composite bridge/highway scores for one linear layer."""
    l = int(node["layer"])
    prev_full = max((f for f in full_layers if f < l), default=None)
    next_full = min((f for f in full_layers if f > l), default=None)
    prev_edge = next((e for e in f_in if int(e["src_layer"]) == prev_full), None)
    next_edge = next((e for e in f_out if int(e["dst_layer"]) == next_full), None)

    in_v_max = max((float(e["v_bus8_enr"]) for e in f_in), default=0.0)
    out_q_max = max((float(e["q_enr"]) for e in f_out), default=0.0)
    prev_v = float(prev_edge["v_bus8_enr"]) if prev_edge is not None else 0.0
    next_q = float(next_edge["q_enr"]) if next_edge is not None else 0.0
    gates = [float(e["gate_enr"]) for e in f_out if e.get("gate_enr") is not None]
    q_ratios = [float(e["q_bus_vs_ctrl_ratio"]) for e in f_out if e.get("q_bus_vs_ctrl_ratio") is not None]
    v_ratios = [float(e["v_bus_vs_ctrl_ratio"]) for e in f_out if e.get("v_bus_vs_ctrl_ratio") is not None]
    hl_max = float(node.get("capacity", {}).get("hl_max") or 0.0)
    return {
        "layer": l, "prev_full_layer": prev_full, "next_full_layer": next_full,
        "in_from_full_v_max": in_v_max, "in_from_full_v_sum": float(sum(float(e["v_bus8_enr"]) for e in f_in)),
        "in_from_full_k_max": max((float(e["k_bus8_enr"]) for e in f_in), default=0.0),
        "in_from_full_q_max": max((float(e["q_bus8_enr"]) for e in f_in), default=0.0),
        "in_from_prev_full_v": prev_v, "in_from_prev_full_k": float(prev_edge["k_bus8_enr"]) if prev_edge is not None else 0.0,
        "out_to_full_q_max": out_q_max, "out_to_full_v_max": max((float(e["v_enr"]) for e in f_out), default=0.0),
        "out_to_full_k_max": max((float(e["k_enr"]) for e in f_out), default=0.0),
        "out_to_full_gate_max": max(gates) if gates else None,
        "out_to_full_q_sum": float(sum(float(e["q_enr"]) for e in f_out)),
        "out_to_next_full_q": next_q, "out_to_next_full_v": float(next_edge["v_enr"]) if next_edge is not None else 0.0,
        "in_from_lin_v_max": max((float(e["v_bus8_enr"]) for e in l_in), default=0.0),
        "out_to_lin_v_max": max((float(e["v_bus8_enr"]) for e in l_out), default=0.0),
        "bus_vs_ctrl_out_q_mean": float(np.mean(q_ratios)) if q_ratios else None,
        "bus_vs_ctrl_out_v_mean": float(np.mean(v_ratios)) if v_ratios else None,
        "hl_max": hl_max,
        "bridge_full_to_full": math.sqrt(max(in_v_max * out_q_max, 0.0)),
        "bridge_local": math.sqrt(max(prev_v * next_q, 0.0)),
        "highway_flow": in_v_max * out_q_max * math.log1p(max(hl_max, 0.0)),
    }


def compute_routing_summary(nodes: Sequence[Mapping[str, object]], edges: Sequence[Mapping[str, object]]) -> dict:
    """Compute per-linear-layer bridge/highway routing metrics and top directed edges across all 4 families."""
    full_layers = sorted(int(n["layer"]) for n in nodes if n["layer_type"] == "full_attention")
    lin_nodes = sorted((n for n in nodes if n["layer_type"] == "linear_attention"), key=lambda n: int(n["layer"]))
    by_dst_full, by_src_full = {int(n["layer"]): [] for n in lin_nodes}, {int(n["layer"]): [] for n in lin_nodes}
    in_lin, out_lin = {int(n["layer"]): [] for n in lin_nodes}, {int(n["layer"]): [] for n in lin_nodes}
    for e in edges:
        fam, s, d = e["family"], int(e["src_layer"]), int(e["dst_layer"])
        if fam == "Full->Lin" and d in by_dst_full:
            by_dst_full[d].append(e)
        elif fam == "Lin->Full" and s in by_src_full:
            by_src_full[s].append(e)
        elif fam == "Lin->Lin":
            if d in in_lin:
                in_lin[d].append(e)
            if s in out_lin:
                out_lin[s].append(e)

    layer_rows = [_linear_layer_routing_row(n, by_dst_full[int(n["layer"])], by_src_full[int(n["layer"])], in_lin[int(n["layer"])], out_lin[int(n["layer"])], full_layers) for n in lin_nodes]
    families = ("Full->Lin", "Lin->Full", "Lin->Lin", "Full->Full")
    top_by_fam = {fam: sorted((e for e in edges if e["family"] == fam), key=lambda e: (-_edge_primary_score(e), e["src_layer"], e["dst_layer"]))[:15] for fam in families}
    top_all = sorted(edges, key=lambda e: (-_edge_primary_score(e), e["src_layer"], e["dst_layer"]))[:25]
    return {
        "edge_counts": {fam: sum(1 for e in edges if e["family"] == fam) for fam in families} | {"total": len(edges)},
        "linear_layer_routing": layer_rows,
        "ranking_by_bridge_full_to_full": sorted(layer_rows, key=lambda r: (-r["bridge_full_to_full"], r["layer"])),
        "ranking_by_highway_flow": sorted(layer_rows, key=lambda r: (-r["highway_flow"], r["layer"])),
        "ranking_by_bridge_local": sorted(layer_rows, key=lambda r: (-r["bridge_local"], r["layer"])),
        "top_edges": {"all": top_all, **top_by_fam},
    }
