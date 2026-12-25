# Depends on: math, sys, pathlib, numpy, scipy, microscope/{adelic_matrix,entropic_scaling}.py.
# Provides: HOSVD core compression, 2D spectral baselines, 3D stretch metrics, and partial correlations.
"""Pure numerical primitives for 3D Kempf-Ness stretch radar and fragility correlation analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, eigsh
from scipy.stats import pearsonr, rankdata, spearmanr, t as student_t


def archimedean_invariant(sigmas: np.ndarray, d: float = 1.0, lam: float = 1.0) -> float:
    """Exact archimedean P_inf(M) = (d + lam/2) * ln(sum_i sigma_i^(lam/(d + lam/2)))."""
    pos = np.asarray(sigmas, dtype=np.float64)
    pos = pos[pos > 0.0]
    if pos.size == 0:
        return -math.inf
    denom = d + 0.5 * lam
    log_terms = (lam / denom) * np.log(pos)
    m_val = float(np.max(log_terms))
    return float(denom * (m_val + math.log(float(np.sum(np.exp(log_terms - m_val))))))

from .entropic_scaling import entropic_scaling  # noqa: E402


@dataclass(frozen=True)
class ScalingOptions:
    """Shared iteration budget for both sides of every scanner comparison."""
    max_iter: int = 20000
    tol: float = 1e-9

    def __post_init__(self):
        if type(self.max_iter) is not int or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not math.isfinite(self.tol) or not 1e-12 <= self.tol < 1:
            raise ValueError("tol must be finite and in [1e-12, 1)")

    def fit(self, tensor, shape):
        result = analyze_3way_tensor(tensor, shape, max_iter=self.max_iter, tol=self.tol)
        if not math.isfinite(result["tensor_cond"]) or result["tensor_cond"] <= 0:
            raise FloatingPointError("Expected a positive finite condition score")
        return result


def _top_mode_basis(T: np.ndarray, mode: int, rank: int) -> np.ndarray:
    """Compute top-`rank` orthonormal left singular vectors of mode-`mode` unfolding."""
    dim = T.shape[mode]
    mat = np.moveaxis(T, mode, 0).reshape(dim, -1)
    gram = mat @ mat.T
    gram = 0.5 * (gram + gram.T)
    if dim >= 512 and rank * 4 < dim:
        v0 = np.random.default_rng(0).standard_normal(dim)
        try:
            vals, vecs = eigsh(gram, k=rank, which="LA", tol=1e-12, v0=v0)
            order = np.argsort(vals)[::-1]
            return np.ascontiguousarray(vecs[:, order])
        except (ArpackNoConvergence, RuntimeError):
            pass
    vals, vecs = np.linalg.eigh(gram)
    order = np.argsort(vals)[::-1][:rank]
    return np.ascontiguousarray(vecs[:, order])


def hosvd_core(
    T: np.ndarray,
    core_shape: tuple[int, int, int],
) -> tuple[np.ndarray, float]:
    """Compress order-3 tensor T to `core_shape` via exact HOSVD; return (core, energy_kept)."""
    arr = np.asarray(T, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got shape {arr.shape}.")
    if len(core_shape) != 3 or any(r <= 0 for r in core_shape):
        raise ValueError(f"Invalid core_shape {core_shape}.")
    peak = float(np.max(np.abs(arr)))
    if not math.isfinite(peak):
        raise ValueError("Nonfinite HOSVD input")
    scale = peak if peak and not 1e-120 <= peak <= 1e120 else 1.
    if scale != 1:
        arr = arr / scale
    total_energy = float(np.sum(arr ** 2))
    factors: list[np.ndarray | None] = []
    for k, target in enumerate(core_shape):
        dim = arr.shape[k]
        factors.append(_top_mode_basis(arr, k, target) if dim > target else None)
    core = arr
    for k, u_mat in enumerate(factors):
        if u_mat is not None:
            core = np.tensordot(u_mat.T, core, axes=([1], [k]))
            core = np.moveaxis(core, 0, k)
    energy_kept = float(np.sum(core ** 2) / total_energy) if total_energy > 0.0 else 0.0
    if scale != 1:
        original = core * scale
        if not np.isfinite(original).all() or np.count_nonzero(original) < np.count_nonzero(core):
            raise ValueError("Unrepresentable HOSVD core")
        core = original
    return core, energy_kept


def compute_2d_baselines(W: np.ndarray) -> dict[str, float]:
    """Compute FP64 2D spectral and archimedean baseline metrics on weight matrix W."""
    arr = np.asarray(W, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}.")
    s = np.linalg.svd(arr, compute_uv=False)
    if s.size == 0 or s[0] <= 0.0:
        return {
            "frob_norm": 0.0,
            "spectral_norm": 0.0,
            "top1_energy_frac": 0.0,
            "svd_eff_rank": 0.0,
            "num_rank": 0,
            "P_inf": -math.inf,
            "archimedean_gap": 0.0,
        }
    sq = (s / s[0]) ** 2
    tot_energy = float(np.sum(sq))
    frob = float(s[0]) * math.sqrt(tot_energy)
    if not math.isfinite(frob):
        raise ValueError("Unrepresentable Frobenius norm")
    s_pos = s[s > 1e-12 * s[0]]
    p = (s_pos / s[0]) ** 2
    p /= p.sum()
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    p_inf = archimedean_invariant(s_pos, d=1.0, lam=1.0)
    arch_gap = float(math.log(len(s_pos)) + math.log(frob) - p_inf)
    return {
        "frob_norm": frob,
        "spectral_norm": float(s[0]),
        "top1_energy_frac": float(sq[0] / tot_energy),
        "svd_eff_rank": eff_rank,
        "num_rank": int(len(s_pos)),
        "P_inf": float(p_inf),
        "archimedean_gap": arch_gap,
    }


def analyze_3way_tensor(
    T: np.ndarray,
    core_shape: tuple[int, int, int],
    max_iter: int = 250,
    tol: float = 1e-7,
) -> dict:
    """Extract HOSVD core and run FP64 entropic scaling at uniform theta=(1/3,1/3,1/3)."""
    core, energy_kept = hosvd_core(T, core_shape)
    res = entropic_scaling(
        core,
        theta=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        max_iter=max_iter,
        tol=tol,
    )
    tcond = float(res["tensor_cond"])
    log_cond = math.log(tcond) if tcond > 0.0 and math.isfinite(tcond) else math.inf
    return {
        "core_shape": list(core.shape),
        "core_energy_kept": energy_kept,
        "initial_mode_ranks": res["initial_mode_ranks"], "floor_hit": res["floor_hit"],
        "F_theta": float(res["value"]),
        "tensor_cond": tcond,
        "log_cond": float(log_cond),
        "mode_conds": [float(x) for x in res["mode_conds"]],
        "cumulative_log_stretch": float(res["cumulative_log_stretch"]),
        "init_entropies": [float(x) for x in res["history"]["entropies"][0]],
        "final_entropies": [float(x) for x in res["entropies"]],
        "iterations": int(res["iterations"]),
        "converged": bool(res["converged"]),
        "objective_stationary": res["objective_stationary"],
        "next_step_log_stretch": res["next_step_log_stretch"],
        "stopped_reason": res["stopped_reason"],
        "warning": res["warning"],
    }


def random_gaussian_controls(
    core_shape: tuple[int, int, int],
    n_samples: int = 5,
    seed: int = 2026,
    max_iter: int = 250,
    tol: float = 1e-7,
) -> dict:
    """Run FP64 entropic scaling on `n_samples` matched Gaussian tensors for null baselines."""
    rng = np.random.default_rng(seed)
    samples = []
    for idx in range(n_samples):
        g = rng.standard_normal(core_shape)
        res = analyze_3way_tensor(g, core_shape, max_iter=max_iter, tol=tol)
        res["sample_id"] = idx
        samples.append(res)
    summary: dict[str, dict[str, float]] = {}
    for key in ("F_theta", "tensor_cond", "log_cond", "cumulative_log_stretch"):
        vals = np.array([s[key] for s in samples], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if n_samples > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    init_e = np.array([s["init_entropies"] for s in samples], dtype=np.float64)
    summary["init_entropies_mean"] = [float(x) for x in np.mean(init_e, axis=0)]
    return {"core_shape": list(core_shape), "n_samples": n_samples, "seed": seed, "summary": summary, "samples": samples}


def pearson_corr(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Pearson r and two-sided p-value with safe handling of constant inputs."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return {"r": float("nan"), "p": float("nan")}
    r, p = pearsonr(xa, ya)
    return {"r": float(r), "p": float(p)}


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Spearman rho and two-sided p-value with safe handling of constant inputs."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return {"rho": float("nan"), "p": float("nan")}
    rho, p = spearmanr(xa, ya)
    return {"rho": float(rho), "p": float(p)}


def partial_corr(
    x: Sequence[float],
    y: Sequence[float],
    controls: Sequence[Sequence[float]],
    rank_transform: bool = False,
) -> dict[str, float]:
    """Partial Pearson (or Spearman if rank_transform=True) correlation controlling for `controls`."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    z_cols = [np.asarray(c, dtype=np.float64) for c in controls]
    if rank_transform:
        xa = rankdata(xa)
        ya = rankdata(ya)
        z_cols = [rankdata(c) for c in z_cols]
    n = xa.size
    k = len(z_cols)
    df = n - 2 - k
    if df <= 0:
        return {"r": float("nan"), "p": float("nan"), "df": int(df)}
    design = np.column_stack([np.ones(n, dtype=np.float64), *z_cols]) if k > 0 else np.ones((n, 1))
    bx, *_ = np.linalg.lstsq(design, xa, rcond=None)
    by, *_ = np.linalg.lstsq(design, ya, rcond=None)
    rx = xa - design @ bx
    ry = ya - design @ by
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-15:
        return {"r": float("nan"), "p": float("nan"), "df": int(df)}
    r = max(-1.0, min(1.0, float(np.dot(rx, ry) / denom)))
    if abs(r) >= 1.0 - 1e-15:
        p = 0.0
    else:
        t_stat = abs(r) * math.sqrt(df / (1.0 - r * r))
        p = float(2.0 * student_t.sf(t_stat, df))
    return {"r": r, "p": p, "df": int(df)}


def summarize_fragility_correlations(
    layer_records: Sequence[dict],
    target_key: str,
    predictor_keys: Sequence[str] = (
        "log_cond",
        "cumulative_log_stretch",
        "svd_eff_rank",
        "frob_norm",
        "archimedean_gap",
        "F_theta",
        "top1_energy_frac",
        "spectral_norm",
        "core_energy_kept",
    ),
) -> dict:
    """Compute univariate Spearman/Pearson and controlled partial correlations against `target_key`."""
    y = [float(rec[target_key]) for rec in layer_records]
    univariate: dict[str, dict] = {}
    for key in predictor_keys:
        x = [float(rec[key]) for rec in layer_records]
        univariate[key] = {
            "spearman": spearman_corr(x, y),
            "pearson": pearson_corr(x, y),
        }
    ctrl_eff = [float(rec["svd_eff_rank"]) for rec in layer_records]
    ctrl_frob = [float(rec["frob_norm"]) for rec in layer_records]
    controls = [ctrl_eff, ctrl_frob]
    partials: dict[str, dict] = {}
    for key in ("log_cond", "cumulative_log_stretch"):
        x = [float(rec[key]) for rec in layer_records]
        partials[f"{key}_given_eff_rank_frob"] = {
            "pearson": partial_corr(x, y, controls, rank_transform=False),
            "spearman": partial_corr(x, y, controls, rank_transform=True),
        }
    return {
        "n_layers": len(layer_records),
        "target": target_key,
        "univariate": univariate,
        "partial_correlations": partials,
    }
