# Depends on: math, pathlib, sys, typing, numpy, circuit_extras.py, diagnostics.py, gauge_invariance/gauge_invariants.py, bus_hijack/interchange.py.
# Provides: full-attention gate/indexer extras, Recurrent->Full/Indexer bus coupling, unembedding readout alignment, and deterministic blind head prediction selection.
"""Pure NumPy/FP64 coupling, indexer, readout-alignment, and blind head-selection primitives."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Mapping

import numpy as np


from .circuit_extras import product_norm, compact_qk_singular_values, qk_effective_rank_groups  # noqa: E402
from .diagnostics import reader_diagnostics, require_basis  # noqa: E402
from .gauge_invariants import ov_factors_from_weights  # noqa: E402
from .interchange import principal_subspace  # noqa: E402


def orthonormal_row_basis(rows: np.ndarray, max_rank: int | None = None) -> np.ndarray:
    """Return column-orthonormal basis (D, r) spanning the leading row directions of `rows` (N, D)."""
    mat = np.asarray(rows, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return np.empty((mat.shape[1] if mat.ndim == 2 else 0, 0), dtype=np.float64)
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.empty((mat.shape[1], 0), dtype=np.float64)
    tol = s[0] * max(mat.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(s > tol))
    if max_rank is not None:
        rank = min(rank, int(max_rank))
    return np.ascontiguousarray(vt[:rank].T)


def _matrix_enrichment(w: np.ndarray, u: np.ndarray, w_sq: float | None = None) -> float:
    """Compute (||W U||_F^2 / ||W||_F^2) / (rank / d_model) for column-orthonormal U."""
    if u.ndim != 2 or u.shape[1] == 0:
        return 0.0
    d_model, rank = u.shape
    denom = float(np.einsum("ij,ij->", w, w)) if w_sq is None else float(w_sq)
    if denom <= 0.0:
        return 0.0
    proj = w @ u
    return float(np.einsum("ij,ij->", proj, proj) * d_model / (denom * rank))


def _indexer_summary(
    w_index_qk: np.ndarray, q_h: np.ndarray, w_k: np.ndarray,
    n_heads: int, n_kv_heads: int, head_dim: int,
    indexer_n_heads: int, indexer_kv_heads: int, indexer_head_dim: int,
) -> dict:
    """Analyze sparse indexer QK rank, top singular values, and overlap with full-attn KV groups."""
    wi = np.asarray(w_index_qk, dtype=np.float64)
    d_model = q_h.shape[2]
    iq_rows, ik_rows = indexer_n_heads * indexer_head_dim, indexer_kv_heads * indexer_head_dim
    if wi.shape != (iq_rows + ik_rows, d_model):
        raise ValueError(f"Expected w_index_qk shape {(iq_rows + ik_rows, d_model)}, got {wi.shape}")
    w_iq, w_ik = wi[:iq_rows], wi[iq_rows:]
    qk_rank = qk_effective_rank_groups(w_iq, w_ik, indexer_n_heads, indexer_kv_heads)

    iq_h = w_iq.reshape(indexer_n_heads, indexer_head_dim, d_model)
    ik_g = w_ik.reshape(indexer_kv_heads, indexer_head_dim, d_model)
    igs = indexer_n_heads // indexer_kv_heads
    top_svs: list[list[float]] = []
    for g in range(indexer_kv_heads):
        rk = np.linalg.qr(ik_g[g].T, mode="r")
        for h in range(g * igs, (g + 1) * igs):
            s = compact_qk_singular_values(iq_h[h], ik_g[g], rk=rk)
            top_svs.append([round(float(x), 6) for x in s[:8]])

    u_iq = orthonormal_row_basis(w_iq, max_rank=min(16, iq_rows, d_model))
    u_ik = orthonormal_row_basis(w_ik, max_rank=min(16, ik_rows, d_model))
    gs = n_heads // n_kv_heads
    wk_g = w_k.reshape(n_kv_heads, head_dim, d_model)
    overlaps: list[dict] = []
    for g in range(n_kv_heads):
        q_grp = q_h[g * gs : (g + 1) * gs].reshape(gs * head_dim, d_model)
        k_grp = wk_g[g]
        u_qg = orthonormal_row_basis(q_grp, max_rank=min(16, q_grp.shape[0], d_model))
        u_kg = orthonormal_row_basis(k_grp, max_rank=min(16, k_grp.shape[0], d_model))
        q_cos = principal_subspace(u_iq, u_qg, k=min(4, u_iq.shape[1], u_qg.shape[1]))[1][:4] if u_iq.shape[1] and u_qg.shape[1] else []
        k_cos = principal_subspace(u_ik, u_kg, k=min(4, u_ik.shape[1], u_kg.shape[1]))[1][:4] if u_ik.shape[1] and u_kg.shape[1] else []
        overlaps.append({
            "kv_group": g,
            "q_enrichment": round(_matrix_enrichment(q_grp, u_iq), 4),
            "k_enrichment": round(_matrix_enrichment(k_grp, u_ik), 4),
            "q_top4_cosines": [round(float(c), 4) for c in q_cos],
            "k_top4_cosines": [round(float(c), 4) for c in k_cos],
        })
    return {
        "indexer_n_heads": int(indexer_n_heads), "indexer_kv_heads": int(indexer_kv_heads),
        "indexer_head_dim": int(indexer_head_dim),
        "index_q_frob": float(np.linalg.norm(w_iq)), "index_k_frob": float(np.linalg.norm(w_ik)),
        "qk_eff_rank": qk_rank, "head_top8_singular_values": top_svs, "kv_group_overlap": overlaps,
    }


def analyze_full_attn_extras(
    w_q_full: np.ndarray, w_k: np.ndarray, w_v: np.ndarray, w_o: np.ndarray, *,
    n_heads: int, n_kv_heads: int, head_dim: int, split_gated_q: bool = True,
    w_index_qk: np.ndarray | None = None, indexer_n_heads: int | None = None,
    indexer_kv_heads: int | None = None, indexer_head_dim: int | None = None,
) -> dict:
    """Analyze full-attention query/gate balance and optional sparse-indexer QK overlap."""
    wq, wk = np.asarray(w_q_full, dtype=np.float64), np.asarray(w_k, dtype=np.float64)
    wv, wo = np.asarray(w_v, dtype=np.float64), np.asarray(w_o, dtype=np.float64)
    d_model, q_dim, kv_dim = wo.shape[0], n_heads * head_dim, n_kv_heads * head_dim
    exp_q = 2 * q_dim if split_gated_q else q_dim
    if (n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads or wq.shape != (exp_q, d_model)
            or wk.shape != (kv_dim, d_model) or wv.shape != (kv_dim, d_model) or wo.shape != (d_model, q_dim)):
        raise ValueError("Incompatible full-attention weight shapes")

    gs = n_heads // n_kv_heads
    if split_gated_q:
        qg = wq.reshape(n_heads, 2 * head_dim, d_model)
        q_h, g_h = qg[:, :head_dim, :], qg[:, head_dim:, :]
    else:
        q_h, g_h = wq.reshape(n_heads, head_dim, d_model), None

    query_frob = np.linalg.norm(q_h, axis=(1, 2))
    a_ov, b_ov = ov_factors_from_weights(wv, wo, n_heads, n_kv_heads)
    ov_frob = np.array([
        product_norm(a_ov[h], b_ov[h // gs])
        for h in range(n_heads)
    ], dtype=np.float64)

    out: dict = {
        "layer_type": "full_attention", "n_heads": int(n_heads), "n_kv_heads": int(n_kv_heads),
        "head_dim": int(head_dim), "d_model": int(d_model), "split_gated_q": bool(split_gated_q),
        "query_frob": [float(x) for x in query_frob], "ov_frob": [float(x) for x in ov_frob],
    }
    if g_h is not None:
        gate_frob = np.linalg.norm(g_h, axis=(1, 2))
        ratio = gate_frob / np.maximum(query_frob, 1e-12)
        gate_ov = gate_frob * ov_frob
        out.update({
            "gate_frob": [float(x) for x in gate_frob],
            "gate_to_query_ratio": [float(x) for x in ratio],
            "gate_ov_weighted": [float(x) for x in gate_ov],
            "kv_groups": {
                "query_frob_mean": [float(np.mean(query_frob[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)],
                "gate_frob_mean": [float(np.mean(gate_frob[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)],
                "gate_to_query_ratio_mean": [float(np.mean(ratio[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)],
                "gate_ov_weighted_mean": [float(np.mean(gate_ov[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)],
            },
        })
    else:
        out.update({
            "gate_frob": None, "gate_to_query_ratio": None, "gate_ov_weighted": None,
            "kv_groups": {"query_frob_mean": [float(np.mean(query_frob[g * gs : (g + 1) * gs])) for g in range(n_kv_heads)]},
        })

    if w_index_qk is not None:
        if not all(isinstance(v, int) and v > 0 for v in (indexer_n_heads, indexer_kv_heads, indexer_head_dim)):
            raise ValueError("Indexer dimensions must be positive integers when w_index_qk is provided")
        out["indexer"] = _indexer_summary(
            w_index_qk, q_h, wk, n_heads, n_kv_heads, head_dim,
            indexer_n_heads, indexer_kv_heads, indexer_head_dim,
        )
    else:
        out["indexer"] = None
    return out


def prepare_indexer_readers(
    w_index_qk: np.ndarray, indexer_n_heads: int, indexer_kv_heads: int, indexer_head_dim: int,
) -> dict[str, tuple[np.ndarray, float]]:
    """Pre-compute Frobenius energies for sparse-indexer Q, K, and combined QK projections."""
    wi = np.asarray(w_index_qk, dtype=np.float64)
    q_rows, k_rows = indexer_n_heads * indexer_head_dim, indexer_kv_heads * indexer_head_dim
    if wi.shape[0] != q_rows + k_rows:
        raise ValueError(f"Expected {q_rows + k_rows} indexer rows, got {wi.shape[0]}")
    wq, wk = wi[:q_rows], wi[q_rows:]
    return {
        "index_q": (wq, float(np.einsum("ij,ij->", wq, wq))),
        "index_k": (wk, float(np.einsum("ij,ij->", wk, wk))),
        "index_qk": (wi, float(np.einsum("ij,ij->", wi, wi))),
    }


def _score_subspace_against_dst(
    u: np.ndarray,
    readers: Mapping[str, tuple[np.ndarray, float]],
    idx_readers: Mapping[str, tuple[np.ndarray, float]] | None,
    pullback_k: int,
) -> dict:
    """Score one recurrent writer basis against one destination full-attention layer (+ indexer)."""
    if u.ndim != 2 or u.shape[1] == 0:
        return {"skipped": True, "source_rank": 0}
    rank = min(pullback_k, u.shape[1])
    scores, _, comp = reader_diagnostics(u, readers, rank)
    res = {
        "source_rank": int(u.shape[1]), "eval_rank": int(rank),
        "q_enrichment": round(float(scores["q"]), 4),
        "k_enrichment": round(float(scores["k"]), 4),
        "v_enrichment": round(float(scores["v"]), 4),
        "q_full_enrichment": round(float(comp["q_random_expected"]), 4),
        "q_pullback_enrichment": round(float(comp["q_selected"]), 4),
    }
    if idx_readers is not None:
        u_eval = u[:, :rank]
        res["indexer_q_enrichment"] = round(_matrix_enrichment(idx_readers["index_q"][0], u_eval, idx_readers["index_q"][1]), 4)
        res["indexer_k_enrichment"] = round(_matrix_enrichment(idx_readers["index_k"][0], u_eval, idx_readers["index_k"][1]), 4)
        res["indexer_enrichment"] = round(_matrix_enrichment(idx_readers["index_qk"][0], u_eval, idx_readers["index_qk"][1]), 4)
    return res


def scan_hybrid_bus_coupling(
    rec_bases: Mapping[int, Mapping[str, np.ndarray]],
    full_readers: Mapping[int, Mapping[str, tuple[np.ndarray, float]]],
    indexer_readers: Mapping[int, Mapping[str, tuple[np.ndarray, float]]] | None = None,
    *,
    pullback_k: int = 8,
) -> dict:
    """Measure static Q/K/V/indexer enrichment from recurrent layers into downstream full-attn layers."""
    edges: list[dict] = []
    by_source: dict[str, list[dict]] = {f"L{src:02d}": [] for src in sorted(rec_bases)}
    for dst in sorted(full_readers):
        readers = full_readers[dst]
        idx_r = indexer_readers.get(dst) if indexer_readers is not None else None
        for src in sorted(rec_bases):
            if src >= dst:
                continue
            entry = {
                "source_layer": int(src), "target_layer": int(dst),
                "u_all": _score_subspace_against_dst(rec_bases[src]["u_all"], readers, idx_r, pullback_k),
                "u_long": _score_subspace_against_dst(rec_bases[src]["u_long"], readers, idx_r, pullback_k),
            }
            edges.append(entry)
            by_source[f"L{src:02d}"].append(entry)
    return {"edges": edges, "by_source": by_source, "tested_pairs": len(edges)}


def analyze_readout_alignment(
    w_o: np.ndarray, n_v_heads: int, token_groups_basis: Mapping[str, np.ndarray],
) -> dict:
    """Measure layer and per-head fractional energy & enrichment of W_O onto unembedding bases."""
    wo = np.asarray(w_o, dtype=np.float64)
    if wo.ndim != 2 or n_v_heads < 1 or wo.shape[1] % n_v_heads != 0:
        raise ValueError("Incompatible W_O shape or n_v_heads for readout alignment")
    d_model, d_v = wo.shape[0], wo.shape[1] // n_v_heads
    wo_h = wo.reshape(d_model, n_v_heads, d_v)
    head_tot = np.sum(wo_h * wo_h, axis=(0, 2))
    layer_tot = float(np.sum(head_tot))

    groups_out: dict[str, dict] = {}
    raw_enr: dict[str, tuple[float, np.ndarray]] = {}
    for name, basis in token_groups_basis.items():
        u = np.asarray(basis, dtype=np.float64)
        if u.ndim != 2 or u.shape[0] != d_model:
            raise ValueError(f"Basis {name!r} has shape {u.shape}, expected ({d_model}, r)")
        require_basis(u)
        rank = int(u.shape[1])
        rand_exp = rank / float(d_model)
        if rank == 0 or layer_tot <= 0.0:
            raw_enr[name] = (0.0, np.zeros(n_v_heads, dtype=np.float64))
            groups_out[name] = {
                "rank": rank, "random_expected": rand_exp, "layer_frac": 0.0, "layer_enrichment": 0.0,
                "head_frac": [0.0] * n_v_heads, "head_enrichment": [0.0] * n_v_heads,
            }
            continue
        proj = (u.T @ wo).reshape(rank, n_v_heads, d_v)
        head_proj = np.sum(proj * proj, axis=(0, 2))
        head_frac = np.divide(head_proj, head_tot, out=np.zeros_like(head_proj), where=head_tot > 0.0)
        layer_frac = float(np.sum(head_proj) / layer_tot)
        layer_enr = layer_frac / rand_exp
        head_enr = head_frac / rand_exp
        raw_enr[name] = (layer_enr, head_enr)
        groups_out[name] = {
            "rank": rank, "random_expected": rand_exp,
            "layer_frac": round(layer_frac, 6), "layer_enrichment": round(layer_enr, 4),
            "head_frac": [round(float(x), 6) for x in head_frac],
            "head_enrichment": [round(float(x), 4) for x in head_enr],
        }

    def _safe_ratio(num: float, den: float) -> float | None:
        if den <= 1e-15:
            return None
        return round(float(num / den), 4)

    contrasts: dict[str, dict] = {}
    if "letters" in raw_enr and "whitespace" in raw_enr:
        le_raw, hl_raw = raw_enr["letters"]
        we_raw, hw_raw = raw_enr["whitespace"]
        contrasts["letters_vs_whitespace"] = {
            "layer_ratio": _safe_ratio(le_raw, we_raw),
            "head_ratio": [_safe_ratio(float(a), float(b)) for a, b in zip(hl_raw, hw_raw)],
        }
    return {"groups": groups_out, "contrasts": contrasts}


def select_head_predictions(
    layer_row: Mapping[str, object], top_k: int = 8, score_key: str = "head_bus_score", *,
    control_strategy: str = "norm_matched",
) -> dict:
    """Deterministically select top-k candidate value heads and matched low-score controls."""
    if control_strategy not in ("norm_matched", "bottom"):
        raise ValueError(f"Unknown control_strategy {control_strategy!r}")
    scores = np.asarray(layer_row[score_key], dtype=np.float64)
    o_frob = np.asarray(layer_row["o_frob"], dtype=np.float64)
    n_heads = int(scores.size)
    if top_k < 1 or 2 * top_k > n_heads or o_frob.shape != (n_heads,):
        raise ValueError(f"Invalid top_k={top_k} for n_heads={n_heads}")

    ranked_desc = sorted(range(n_heads), key=lambda h: (-float(scores[h]), h))
    candidates, remaining = ranked_desc[:top_k], ranked_desc[top_k:]
    bottom_controls = sorted(remaining, key=lambda h: (float(scores[h]), h))[:top_k]

    low_pool = set(sorted(remaining, key=lambda h: (float(scores[h]), h))[: max(top_k, n_heads // 2)])
    norm_matched: list[int] = []
    for c in sorted(candidates, key=lambda h: (-float(o_frob[h]), h)):
        best_m = min(low_pool, key=lambda m: (abs(float(o_frob[m]) - float(o_frob[c])), float(scores[m]), m))
        norm_matched.append(best_m)
        low_pool.remove(best_m)
    norm_matched.sort(key=lambda h: (float(scores[h]), h))

    chosen = norm_matched if control_strategy == "norm_matched" else bottom_controls
    cand_frob, ctrl_frob = float(np.mean(o_frob[candidates])), float(np.mean(o_frob[chosen]))
    return {
        "layer": layer_row.get("layer"), "score_key": score_key, "top_k": int(top_k),
        "control_strategy": control_strategy, "candidate_heads": candidates, "control_heads": chosen,
        "norm_matched_controls": norm_matched, "bottom_controls": bottom_controls,
        "candidate_score_mean": float(np.mean(scores[candidates])),
        "control_score_mean": float(np.mean(scores[chosen])),
        "candidate_o_frob_mean": cand_frob, "control_o_frob_mean": ctrl_frob,
        "o_frob_ratio": ctrl_frob / max(cand_frob, 1e-12),
        "candidate_details": [{"head": h, "score": float(scores[h]), "o_frob": float(o_frob[h])} for h in candidates],
        "control_details": [{"head": h, "score": float(scores[h]), "o_frob": float(o_frob[h])} for h in chosen],
    }
