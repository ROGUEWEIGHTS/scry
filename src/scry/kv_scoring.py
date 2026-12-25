# Depends on: numpy.
# Provides: select_full_kv_groups and effective_kv_memory_frac for streaming KV masks.
"""Zero-data KV-cache group selection and idealized memory calculation."""

from __future__ import annotations

import numpy as np


def select_full_kv_groups(scores: np.ndarray, frac: float) -> np.ndarray:
    """Return (num_layers, n_kv_heads) bool mask selecting top `frac` of KV groups by score."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (num_layers, n_kv_heads) score array, got {arr.shape}")
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"frac must be in [0, 1], got {frac}")
    n_layers, n_kv = arr.shape
    total = n_layers * n_kv
    k = int(round(total * frac))
    k = max(0, min(total, k))
    mask = np.zeros((n_layers, n_kv), dtype=bool)
    if k == 0:
        return mask
    if k == total:
        mask[:, :] = True
        return mask
    ranked = sorted(
        ((float(arr[l, g]), -l, -g, l, g) for l in range(n_layers) for g in range(n_kv)),
        reverse=True,
    )
    for _, _, _, l, g in ranked[:k]:
        mask[l, g] = True
    return mask


def effective_kv_memory_frac(
    seq_len: int,
    full_frac: float,
    sink: int = 4,
    window: int = 128,
) -> float:
    """Exact fraction of dense KV cache memory used by mixed Full/Streaming heads at `seq_len`."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if not (0.0 <= full_frac <= 1.0):
        raise ValueError(f"full_frac must be in [0, 1], got {full_frac}")
    stream_slots = min(int(seq_len), int(sink) + int(window))
    avg_slots = float(full_frac) * float(seq_len) + (1.0 - float(full_frac)) * float(stream_slots)
    return float(avg_slots / float(seq_len))
