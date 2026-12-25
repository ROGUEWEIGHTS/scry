# Depends on: math, typing, numpy, metrics.py.
# Provides: per-head HOSVD core energy retention and residual-stream team write subspace extraction.
"""Head-wise HOSVD retention and team write-subspace extraction."""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np

from .metrics import hosvd_core


def head_core_retention(
    T: np.ndarray,
    core_shape: tuple[int, int, int] = (32, 32, 32),
    top_k: int = 6,
) -> dict:
    """Compute per-head top-core energy retention and identify the top-k phase-locked team."""
    arr = np.asarray(T, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D tensor (H, d_h, D), got {arr.shape}")
    h_count = arr.shape[0]
    eff_core = (h_count, min(core_shape[1], arr.shape[1]), min(core_shape[2], arr.shape[2]))
    core, core_energy_kept = hosvd_core(arr, eff_core)
    full_e = np.sum(arr ** 2, axis=(1, 2))
    core_e = np.sum(core ** 2, axis=(1, 2))
    ret = np.where(full_e > 0.0, core_e / full_e, 0.0)
    order = np.argsort(ret)[::-1]
    k = min(top_k, h_count)
    team_by_ret = [int(h) for h in order[:k]]
    team_sorted = sorted(team_by_ret)
    nonteam_sorted = sorted(int(h) for h in order[k:])
    min_ret = float(np.min(ret))
    min_ce = float(np.min(core_e))
    return {
        "core_shape": list(eff_core),
        "core_energy_kept": float(core_energy_kept),
        "retention": [float(x) for x in ret],
        "core_energy": [float(x) for x in core_e],
        "full_energy": [float(x) for x in full_e],
        "ranked_heads": [int(h) for h in order],
        "team_heads_by_rank": team_by_ret,
        "team_heads": team_sorted,
        "nonteam_heads": nonteam_sorted,
        "retention_max_min_ratio": float(np.max(ret) / min_ret) if min_ret > 0.0 else math.inf,
        "core_energy_max_min_ratio": float(np.max(core_e) / min_ce) if min_ce > 0.0 else math.inf,
        "team_mean_retention": float(np.mean(ret[team_sorted])),
        "nonteam_mean_retention": float(np.mean(ret[nonteam_sorted])) if nonteam_sorted else 0.0,
    }


def extract_team_subspace(
    W_o: np.ndarray,
    heads: Sequence[int],
    n_heads: int = 32,
    k: int = 8,
) -> tuple[np.ndarray, dict]:
    """Extract top-k residual-stream write directions U (D_out, k) from selected o_proj heads."""
    arr = np.asarray(W_o, dtype=np.float64)
    if any(not isinstance(x, (int, np.integer)) or x < 1 for x in (n_heads, k)):
        raise ValueError("Head count and subspace rank must be positive integers")
    if not len(heads) or len(set(heads)) != len(heads) or any(
        not isinstance(h, (int, np.integer)) or not 0 <= h < n_heads for h in heads
    ):
        raise ValueError("Expected distinct valid head indices")
    d_out, d_in = arr.shape
    if d_in % n_heads != 0:
        raise ValueError(f"o_proj in_features {d_in} not divisible by n_heads {n_heads}")
    d_h = d_in // n_heads
    slices = [arr[:, int(h) * d_h : (int(h) + 1) * d_h] for h in heads]
    w_cat = np.concatenate(slices, axis=1)
    u, s, _ = np.linalg.svd(w_cat, full_matrices=False)
    rank = min(k, u.shape[1])
    u_sub = np.ascontiguousarray(u[:, :rank])
    sq = s ** 2
    tot_team = float(np.sum(sq))
    tot_all = float(np.sum(arr ** 2))
    full_proj_e = float(np.sum((u_sub.T @ arr) ** 2))
    meta = {
        "heads": [int(h) for h in heads],
        "k": int(rank),
        "top_singular_values": [float(x) for x in s[:rank]],
        "team_energy_explained_frac": float(np.sum(sq[:rank]) / tot_team) if tot_team > 0.0 else 0.0,
        "full_oproj_energy_in_subspace_frac": float(full_proj_e / tot_all) if tot_all > 0.0 else 0.0,
        "full_oproj_enrichment": float((full_proj_e / tot_all) / (rank / d_out)) if tot_all > 0.0 else 0.0,
    }
    return u_sub, meta
