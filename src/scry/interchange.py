# Depends on: numpy.
# Provides: principal_subspace canonical principal cosines and shared orthonormal basis.
"""Canonical principal angles and shared orthonormal subspace extraction."""

from __future__ import annotations

import numpy as np


def principal_subspace(u1: np.ndarray, u2: np.ndarray, k: int) -> tuple[np.ndarray, list[float]]:
    """Compute canonical principal cosines and shared k-D orthonormal subspace between u1 and u2."""
    a, b = np.asarray(u1, dtype=np.float64), np.asarray(u2, dtype=np.float64)
    p_mat, s_vals, qt_mat = np.linalg.svd(a.T @ b, full_matrices=False)
    cosines = np.clip(s_vals, 0.0, 1.0)
    rank = min(k, len(cosines))
    avg = (a @ p_mat[:, :rank]) + (b @ qt_mat[:rank, :].T)
    q_orth, _ = np.linalg.qr(avg, mode="reduced")
    return np.ascontiguousarray(q_orth[:, :rank]), [float(x) for x in cosines]
