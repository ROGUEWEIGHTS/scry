# Depends on: math, numpy.
# Provides: exact Haar orthogonal/Stiefel samplers and 3D head-rotation/norm interventions.
"""Pure numerical Haar samplers and 3D head-rotation interventions."""

from __future__ import annotations

import math
import numpy as np


def haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an exact Haar-distributed orthogonal matrix in O(dim) via QR sign fix."""
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return np.ascontiguousarray(q * signs)


def haar_stiefel(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an exact Haar-distributed (rows, cols) orthonormal matrix (rows >= cols)."""
    q, r = np.linalg.qr(rng.standard_normal((rows, cols)), mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return np.ascontiguousarray(q * signs)


def equalize_head_norms(T: np.ndarray) -> np.ndarray:
    """Rescale each mode-0 slice T[h] to identical Frobenius norm, preserving total ||T||_F."""
    arr = np.asarray(T, dtype=np.float64)
    norms = np.linalg.norm(arr.reshape(arr.shape[0], -1), axis=1)
    total = float(np.linalg.norm(arr))
    target = total / math.sqrt(arr.shape[0]) if total > 0.0 else 0.0
    scale = np.where(norms > 0.0, target / norms, 0.0)
    return arr * scale[:, None, None]


def rotate_mode1_independent(T: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Left-multiply each head slice T[h] by an independent Haar Q_h in O(d_h)."""
    arr = np.asarray(T, dtype=np.float64)
    out = np.empty_like(arr)
    d_h = arr.shape[1]
    for h in range(arr.shape[0]):
        out[h] = haar_orthogonal(d_h, rng) @ arr[h]
    return out


def rotate_mode2_independent(T: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Right-multiply each head slice T[h] by an independent Haar R_h in O(D_in)."""
    arr = np.asarray(T, dtype=np.float64)
    out = np.empty_like(arr)
    _, d_h, d_in = arr.shape
    for h in range(arr.shape[0]):
        if d_in <= d_h:
            out[h] = arr[h] @ haar_orthogonal(d_in, rng)
        else:
            u, s, _ = np.linalg.svd(arr[h], full_matrices=False)
            q_stiefel = haar_stiefel(d_in, s.size, rng)
            out[h] = (u * s) @ q_stiefel.T
    return out
