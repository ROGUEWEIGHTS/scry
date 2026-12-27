# Depends on: numpy.
# Provides: NumPy-only E4M3FN block decoding and paired measurements for two core visits.
import numpy as np


def decode(codes, scales):
    """Decode one aligned stripe of at most 128 rows, including partial columns."""
    if codes.dtype != np.uint8 or codes.ndim != 2 or not 0 < len(codes) <= 128:
        raise ValueError("Expected a uint8 weight stripe")
    if scales.shape != ((codes.shape[1]+127)//128,) or not np.isfinite(scales).all():
        raise ValueError("Invalid block scales")
    values = np.arange(256)
    exp, frac = (values >> 3) & 15, values & 7
    table = np.where(exp == 0, frac / 512, np.ldexp(1 + frac / 8, exp - 7))
    table[128:] *= -1
    table[[127, 255]] = np.nan
    out = table.astype(np.float32)[codes] * np.repeat(scales, 128)[:codes.shape[1]]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite FP8 weight")
    return out


def compare_updates(first, second):
    """Compare corresponding token rows. A zero update has no direction."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (first, second))
    if a.shape != b.shape or a.ndim != 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Expected two finite, aligned token matrices")
    left, right = (np.linalg.norm(x, axis=1) for x in (a, b))
    dots = np.sum(a * b, axis=1)
    return [dict(norms=[float(x), float(y)], cosine=float(np.clip(d/(x*y), -1, 1)) if x*y else None)
            for x, y, d in zip(left, right, dots)]


def routing(first, second):
    a, b = map(lambda x: list(map(int, x)), (first, second))
    if len(a) != len(b) or not a or any(len(set(x)) != len(x) for x in (a, b)):
        raise ValueError("Expected two equally sized sets of distinct experts")
    return dict(experts=[a, b], retained=len(set(a) & set(b)))


def validate_ids(ids, vocab, limit=4096):
    if (not isinstance(ids, list) or not 1 <= len(ids) <= limit
            or any(type(t) is not int or not 0 <= t < vocab for t in ids)):
        raise ValueError(f"Expected 1 to {limit} unpadded integer token IDs in [0, {vocab})")
    return ids
