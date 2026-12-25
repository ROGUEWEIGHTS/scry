# Depends on: typing, numpy.
# Provides: static_cliff_team zero-data retention cliff selector.
"""Static retention-cliff team selector."""

from __future__ import annotations

from typing import Sequence
import numpy as np


def static_cliff_team(
    retention: Sequence[float],
    min_k: int = 3,
    max_frac: float = 0.5,
) -> tuple[list[int], list[int], float]:
    """Zero-data team selector: cut at largest consecutive HOSVD retention ratio drop in [min_k, H*max_frac]."""
    ret = np.asarray(retention, dtype=np.float64)
    n_heads = ret.size
    if ret.ndim != 1 or n_heads < 2 or not np.all(np.isfinite(ret)) or np.any(ret < 0):
        raise ValueError("Expected at least two finite nonnegative head retentions")
    if not isinstance(min_k, (int, np.integer)) or min_k < 1 or not 0 < max_frac <= 1:
        raise ValueError("Require a positive minimum team size and a fraction in (0, 1]")
    order = np.argsort(-ret, kind="stable")
    sorted_ret = ret[order]
    max_k = min(n_heads - 1, max(1, int(n_heads * max_frac)))
    min_k = min(min_k, max_k)
    ratios = [float(sorted_ret[k - 1] / max(sorted_ret[k], 1e-12)) for k in range(min_k, max_k + 1)]
    best_idx = int(np.argmax(ratios))
    best_k = min_k + best_idx
    team = sorted(int(h) for h in order[:best_k])
    nonteam = sorted(int(h) for h in order[best_k:])
    return team, nonteam, float(ratios[best_idx])
