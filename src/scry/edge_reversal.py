# Depends on: __future__, math, typing, numpy, scry.weight_mindread.
# Provides: Pure-FP64 multi-edge weight-reversal, yo-yo mode isolation, and spectral Vendi effective-rank math (`spectral_vendi_rank`, `gram_vendi_score`, `analyze_edge_reversal_triad`, `extract_yoyo_modes`, `aggregate_reversal_profile`).
"""Pure-FP64 multi-edge reversal & diversity-collapse MRI for post-training checkpoint trees."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .weight_mindread import top_svd_factors


def spectral_vendi_rank(weights_or_sv: np.ndarray, *, power: float = 2.0) -> float:
    """Spectral effective rank / Vendi score `exp(-sum p_i log p_i)` over non-negative magnitudes."""
    arr = np.abs(np.asarray(weights_or_sv, dtype=np.float64).reshape(-1))
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in spectral_vendi_rank input")
    w = arr ** float(power)
    tot = float(np.sum(w))
    if tot <= 1e-30:
        return 0.0
    p = w / tot
    p = p[p > 1e-30]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def gram_vendi_score(gram: np.ndarray) -> float:
    """Vendi score `exp(-sum lam_i log lam_i)` of a symmetric PSD similarity/Gram matrix."""
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"Expected square 2D Gram matrix, got {g.shape}")
    if g.shape[0] == 0:
        return 0.0
    if not np.all(np.isfinite(g)):
        raise ValueError("Non-finite values in Gram matrix")
    gs = 0.5 * (g + g.T)
    tr = float(np.trace(gs))
    if tr <= 1e-30:
        return 0.0
    evals = np.linalg.eigvalsh(gs / tr)
    evals = evals[evals > 1e-12]
    if evals.size == 0:
        return 0.0
    p = evals / float(np.sum(evals))
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _safe_frob_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return float(np.clip(float(np.sum(a * b)) / (na * nb), -1.0, 1.0))


def _project_modes(
    u: np.ndarray, s: np.ndarray, v: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return dimensionless per-mode coefficients `(u_i^T delta v_i) / s_i` and left-subspace energy frac."""
    e_d = float(np.sum(delta * delta))
    if e_d <= 1e-24 or s.size == 0:
        return np.zeros((s.size,), dtype=np.float64), 0.0
    s_floor = max(1e-12, 1e-8 * float(s[0]))
    active = s > s_floor
    ut_d = u.T @ delta
    proj_num = np.sum(ut_d * v.T, axis=1)
    coeffs = np.where(active, proj_num / np.maximum(s, s_floor), 0.0)
    ut_act = ut_d[active]
    left_frac = float(np.sum(ut_act * ut_act) / e_d) if ut_act.size else 0.0
    return coeffs, min(1.0, max(0.0, left_frac))


def analyze_edge_reversal_triad(
    d_collapse: np.ndarray,
    d_recovery: np.ndarray,
    *,
    d_recollapse: np.ndarray | None = None,
    d_null: np.ndarray | None = None,
    rank: int = 32,
    rev_thresh: float = 0.15,
    recol_thresh: float = 0.10,
    seed: int = 7,
) -> dict[str, Any]:
    """Quantify whether top singular modes of `d_collapse` reverse in `d_recovery` and return in `d_recollapse`."""
    dc = np.asarray(d_collapse, dtype=np.float64)
    dr = np.asarray(d_recovery, dtype=np.float64)
    if dc.ndim != 2 or dr.ndim != 2 or dc.shape != dr.shape:
        raise ValueError(f"Expected matching 2D matrices, got {dc.shape} vs {dr.shape}")
    if not (np.all(np.isfinite(dc)) and np.all(np.isfinite(dr))):
        raise ValueError("Non-finite values in reversal matrices")

    e_col = float(np.sum(dc * dc))
    e_rec = float(np.sum(dr * dr))
    if e_col <= 1e-24:
        return {
            "shape": [int(dc.shape[0]), int(dc.shape[1])],
            "norm_collapse": 0.0,
            "norm_recovery": round(math.sqrt(max(e_rec, 0.0)), 6),
            "cos_col_rec": 0.0,
            "cos_rec_recol": None,
            "cos_col_recol": None,
            "cos_col_null": None,
            "top_r_energy_frac": 0.0,
            "rev_energy_frac": 0.0,
            "yoyo_energy_frac": 0.0,
            "n_rev_modes": 0,
            "n_yoyo_modes": 0,
            "mean_rev_coeff": 0.0,
            "mean_recol_coeff": None,
            "mean_null_abs_coeff": None,
            "left_subspace_rec_frac": 0.0,
            "modes": [],
        }

    r = min(int(rank), dc.shape[0], dc.shape[1])
    u, s, v = top_svd_factors(dc, rank=r, n_iter=3, seed=seed)
    active = s > max(1e-12, 1e-8 * float(s[0]))
    u, s, v = u[:, active], s[active], v[:, active]
    s2 = s * s
    s2_sum = float(np.sum(s2))
    a_rec, left_rec = _project_modes(u, s, v, dr)

    a_recol: np.ndarray | None = None
    cos_rec_recol: float | None = None
    cos_col_recol: float | None = None
    left_recol: float | None = None
    if d_recollapse is not None:
        dd = np.asarray(d_recollapse, dtype=np.float64)
        if dd.shape != dc.shape:
            raise ValueError(f"d_recollapse shape {dd.shape} != {dc.shape}")
        a_recol, left_recol = _project_modes(u, s, v, dd)
        cos_rec_recol = round(_safe_frob_cos(dr, dd), 5)
        cos_col_recol = round(_safe_frob_cos(dc, dd), 5)

    a_null: np.ndarray | None = None
    cos_col_null: float | None = None
    left_null: float | None = None
    if d_null is not None:
        dn = np.asarray(d_null, dtype=np.float64)
        if dn.shape != dc.shape:
            raise ValueError(f"d_null shape {dn.shape} != {dc.shape}")
        a_null, left_null = _project_modes(u, s, v, dn)
        cos_col_null = round(_safe_frob_cos(dc, dn), 5)

    rev_mask = a_rec <= -float(rev_thresh)
    if a_recol is not None:
        yoyo_mask = rev_mask & (a_recol >= float(recol_thresh))
    else:
        yoyo_mask = rev_mask

    modes: list[dict[str, Any]] = []
    for i in range(len(s)):
        row: dict[str, Any] = {
            "mode": i + 1,
            "sv": round(float(s[i]), 6),
            "energy_frac": round(float(s2[i] / e_col), 6),
            "a_rec": round(float(a_rec[i]), 5),
            "is_rev": bool(rev_mask[i]),
            "is_yoyo": bool(yoyo_mask[i]),
        }
        if a_recol is not None:
            row["a_recol"] = round(float(a_recol[i]), 5)
        if a_null is not None:
            row["a_null"] = round(float(a_null[i]), 5)
        modes.append(row)

    w_norm = s2 / max(s2_sum, 1e-30)
    return {
        "shape": [int(dc.shape[0]), int(dc.shape[1])],
        "norm_collapse": round(math.sqrt(e_col), 6),
        "norm_recovery": round(math.sqrt(max(e_rec, 0.0)), 6),
        "cos_col_rec": round(_safe_frob_cos(dc, dr), 5),
        "cos_rec_recol": cos_rec_recol,
        "cos_col_recol": cos_col_recol,
        "cos_col_null": cos_col_null,
        "top_r_energy_frac": round(min(1.0, s2_sum / e_col), 5),
        "rev_energy_frac": round(float(np.sum(s2[rev_mask]) / max(s2_sum, 1e-30)), 5),
        "yoyo_energy_frac": round(float(np.sum(s2[yoyo_mask]) / max(s2_sum, 1e-30)), 5),
        "n_rev_modes": int(np.sum(rev_mask)),
        "n_yoyo_modes": int(np.sum(yoyo_mask)),
        "mean_rev_coeff": round(float(np.sum(w_norm * a_rec)), 5),
        "mean_recol_coeff": round(float(np.sum(w_norm * a_recol)), 5) if a_recol is not None else None,
        "mean_null_abs_coeff": round(float(np.sum(w_norm * np.abs(a_null))), 5) if a_null is not None else None,
        "left_subspace_rec_frac": round(left_rec, 5),
        "left_subspace_recol_frac": round(left_recol, 5) if left_recol is not None else None,
        "left_subspace_null_frac": round(left_null, 5) if left_null is not None else None,
        "modes": modes,
    }


def extract_yoyo_modes(
    d_collapse: np.ndarray,
    d_recovery: np.ndarray,
    *,
    d_recollapse: np.ndarray | None = None,
    rank: int = 32,
    rev_thresh: float = 0.15,
    recol_thresh: float = 0.10,
    top_k: int = 8,
    seed: int = 7,
) -> dict[str, Any]:
    """Isolate the exact rank-k SVD factors `(U, S, V, scores)` that reverse on recovery (and return on re-collapse)."""
    dc = np.asarray(d_collapse, dtype=np.float64)
    dr = np.asarray(d_recovery, dtype=np.float64)
    r = min(int(rank), dc.shape[0], dc.shape[1])
    u, s, v = top_svd_factors(dc, rank=r, n_iter=3, seed=seed)
    active = s > max(1e-12, 1e-8 * float(s[0])) if s.size else np.zeros((0,), dtype=bool)
    u, s, v = u[:, active], s[active], v[:, active]
    a_rec, _ = _project_modes(u, s, v, dr)
    a_recol = None
    if d_recollapse is not None:
        a_recol, _ = _project_modes(u, s, v, np.asarray(d_recollapse, dtype=np.float64))

    rev_strength = np.maximum(0.0, -a_rec)
    if a_recol is not None:
        recol_strength = np.maximum(0.0, a_recol)
        score = s * np.sqrt(rev_strength * recol_strength)
        mask = (a_rec <= -float(rev_thresh)) & (a_recol >= float(recol_thresh))
    else:
        score = s * rev_strength
        mask = a_rec <= -float(rev_thresh)

    idxs = np.where(mask)[0]
    order = idxs[np.argsort(score[idxs])[::-1]][: int(top_k)]
    return {
        "mode_indices": [int(i + 1) for i in order],
        "u": u[:, order],
        "s": s[order],
        "v": v[:, order],
        "scores": score[order],
        "a_rec": a_rec[order],
        "a_recol": (a_recol[order] if a_recol is not None else None),
    }


def aggregate_reversal_profile(per_tensor: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize layer/module reversal statistics across a scanned checkpoint tree."""
    rows = [v for v in per_tensor.values() if float(v.get("norm_collapse", 0.0)) > 0.0]
    if not rows:
        return {"n_tensors": 0, "mean_cos_col_rec": 0.0, "mean_cos_rec_recol": None, "mean_cos_col_recol": None, "mean_cos_col_null": None}

    def _avg(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 5) if vals else None

    by_group: dict[str, list[Mapping[str, Any]]] = {"attn": [], "mlp": [], "other": []}
    for name, r in per_tensor.items():
        if float(r.get("norm_collapse", 0.0)) <= 0.0:
            continue
        low = name.lower()
        if any(tok in low for tok in ("self_attn", "attn", "q_proj", "k_proj", "v_proj", "o_proj")):
            by_group["attn"].append(r)
        elif any(tok in low for tok in ("mlp", "gate_proj", "up_proj", "down_proj")):
            by_group["mlp"].append(r)
        else:
            by_group["other"].append(r)

    group_summary: dict[str, dict[str, Any]] = {}
    for g, gr in by_group.items():
        if not gr:
            continue
        group_summary[g] = {
            "n": len(gr),
            "mean_cos_col_rec": round(float(np.mean([float(x["cos_col_rec"]) for x in gr])), 5),
            "mean_cos_rec_recol": round(float(np.mean([float(x["cos_rec_recol"]) for x in gr if x.get("cos_rec_recol") is not None])), 5)
            if any(x.get("cos_rec_recol") is not None for x in gr)
            else None,
            "mean_cos_col_recol": round(float(np.mean([float(x["cos_col_recol"]) for x in gr if x.get("cos_col_recol") is not None])), 5)
            if any(x.get("cos_col_recol") is not None for x in gr)
            else None,
            "mean_cos_col_null": round(float(np.mean([float(x["cos_col_null"]) for x in gr if x.get("cos_col_null") is not None])), 5)
            if any(x.get("cos_col_null") is not None for x in gr)
            else None,
            "mean_yoyo_energy_frac": round(float(np.mean([float(x["yoyo_energy_frac"]) for x in gr])), 5),
        }

    ranked = sorted(
        ((k, float(v.get("cos_col_rec", 0.0)), float(v.get("yoyo_energy_frac", 0.0))) for k, v in per_tensor.items() if float(v.get("norm_collapse", 0.0)) > 0.0),
        key=lambda t: (t[1], -t[2]),
    )
    return {
        "n_tensors": len(rows),
        "mean_cos_col_rec": _avg("cos_col_rec"),
        "mean_cos_rec_recol": _avg("cos_rec_recol"),
        "mean_cos_col_recol": _avg("cos_col_recol"),
        "mean_cos_col_null": _avg("cos_col_null"),
        "mean_rev_energy_frac": _avg("rev_energy_frac"),
        "mean_yoyo_energy_frac": _avg("yoyo_energy_frac"),
        "mean_rev_coeff": _avg("mean_rev_coeff"),
        "mean_recol_coeff": _avg("mean_recol_coeff"),
        "mean_null_abs_coeff": _avg("mean_null_abs_coeff"),
        "by_group": group_summary,
        "top_reversing_tensors": [{"tensor": k, "cos_col_rec": round(c, 5), "yoyo_energy_frac": round(y, 5)} for k, c, y in ranked[:8]],
    }
