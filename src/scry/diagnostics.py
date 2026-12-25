# Depends on NumPy. Provides static team comparisons and rank-controlled reader diagnostics.
from __future__ import annotations

import math
import numpy as np


def split_qkv(weights, meta):
    """Phi-3 and Phi-4-mini pack contiguous Q, K and V blocks along the output axis."""
    q = meta["head_dim"] * meta["n_heads"]
    k = meta["head_dim"] * meta["n_kv_heads"]
    if weights.shape != (q+2*k, meta["d_model"]) or meta.get("split_gated_q"):
        raise ValueError("Invalid fused QKV dimensions or gated projection")
    return {"q_proj": weights[:q], "k_proj": weights[q:q+k], "v_proj": weights[q+k:]}


def scaling_status(raw, rotated):
    fields = ("converged", "iterations", "stopped_reason", "warning", "objective_stationary", "next_step_log_stretch")
    return {label: {k: fit.get(k) for k in (*fields, "initial_mode_ranks", "floor_hit")} for label, fit in (("raw", raw), ("rotated", rotated))}


def team_evidence(team, ratio, n_heads, n_kv, min_ratio):
    """Keep the raw selection visible even when its retention gap is uninformative."""
    width = n_heads // n_kv
    counts = np.bincount(np.asarray(team, dtype=int) // width, minlength=n_kv)
    choices = math.prod(math.comb(width, int(n)) for n in counts)
    supported = math.isfinite(ratio) and ratio > 1 + 1e-10 and ratio >= min_ratio
    return {
        "status": "candidate" if supported else "abstain",
        "candidate_heads": list(team) if supported else [],
        "kv_group_counts": counts.tolist(),
        "matched_team_count": choices,
        "within_group_contrast": choices > 1,
        "causal_evidence": "untested",
    }


def compare_teams(original, composite, width):
    def difference(a, b):
        return {"jaccard": len(a & b) / len(a | b) if a or b else 1.0,
                "shared": sorted(a & b), "original_only": sorted(a - b),
                "composite_only": sorted(b - a)}

    a, b = set(original), set(composite)
    return {"heads": difference(a, b),
            "kv_groups": difference({h // width for h in a}, {h // width for h in b})}


def prepare_readers(q, k, v):
    """Convert and normalize once per destination. Keep projection products small."""
    readers = {}
    for name, weight in zip(("q", "k", "v"), (q, k, v)):
        w = np.asarray(weight, dtype=np.float64)
        readers[name] = (w, float(np.einsum("ij,ij->", w, w)))
    return readers


def _top_basis(projected, rank):
    # A reduced SVD can return fewer rows than the requested rank for narrow GQA readers.
    if projected.shape[0] < rank:
        _, basis = np.linalg.eigh(projected.T @ projected)
        return basis[:, -rank:][:, ::-1]
    return np.linalg.svd(projected, full_matrices=False)[2][:rank].T


def require_basis(x):
    if not np.allclose(x.T @ x, np.eye(x.shape[1]), rtol=0, atol=1e-8):
        raise ValueError("Expected orthonormal basis columns")


def reader_diagnostics(source, readers, rank):
    """Compare equal-rank Q projections in one source span. V is a separate selector."""
    d, width = source.shape
    require_basis(source)
    if rank < 1 or not width:
        raise ValueError("Ranks must be positive")
    rank = min(rank, width)
    projections = {name: w @ (source[:, :rank] if name == "k" else source)
                   for name, (w, _) in readers.items()}

    def enrichment(name, x):
        energy = readers[name][1]
        return float(np.sum(x*x) * d / (energy * x.shape[1])) if energy else 0.0

    scores = {name: enrichment(name, x[:, :rank]) for name, x in projections.items()}
    q = projections["q"]
    # E[P] for a uniform rank-r projector in R^width is (r / width) I.
    expected = enrichment("q", q)
    redundant = width == rank
    basis = np.eye(width) if redundant else _top_basis(q, rank)
    value = projections["v"]
    control = None
    if not redundant:
        _, s, vt = np.linalg.svd(value, full_matrices=False)
        # A tie across the cutoff leaves the V-selected span arbitrary.
        noise = np.finfo(float).eps * d * math.sqrt(readers["v"][1])
        if rank <= len(s) and s[rank-1] - (s[rank] if rank < len(s) else 0.) > max(noise, 1e-10 * s[0]):
            control = enrichment("q", q @ vt[:rank].T)
    return scores, source @ basis, {
        "source_rank": width, "selected_rank": rank, "redundant": redundant,
        "q_writer": scores["q"], "q_selected": enrichment("q", q @ basis),
        "q_random_expected": expected, "q_selected_by_v": control,
    }


def position_profile(q, k, heads, groups, lags, theta):
    """HF split-half Q^T R(-lag) K. Compact QR preserves Frobenius products exactly."""
    if heads < 1 or groups < 1 or heads % groups or q.ndim != 2 or k.ndim != 2 or q.shape[0] % heads:
        raise ValueError("Expected equal contiguous query groups")
    width = q.shape[0] // heads
    if not width or k.shape != (groups * width, q.shape[1]):
        raise ValueError("Incompatible Q/K head or residual dimensions")
    if theta is not None and (width % 2 or not math.isfinite(theta) or theta <= 0):
        raise ValueError("Require even head width and a positive finite rotary base")
    if any(lag < 0 for lag in lags):
        raise ValueError("Expected nonnegative query minus key distances")
    qs = q.reshape(heads, width, -1)
    ks = k.reshape(groups, width, -1)
    by_lag = [{"lag": lag, "cosine": [], "norm_ratio": [], "frobenius_norm": []} for lag in lags]
    for group, key in enumerate(ks):
        right = np.linalg.qr(key.T.astype(np.float64), mode="r").T
        factors = []
        for head in qs[group*(heads//groups):(group+1)*(heads//groups)]:
            left = np.linalg.qr(head.T.astype(np.float64), mode="r")
            base = left @ right
            factors.append((left, base, np.linalg.norm(base)))
        for entry in by_lag:
            rotated = right
            if theta is not None:
                phase = -entry["lag"] * theta**(-np.arange(0, width, 2, dtype=float)/width)
                c, s = np.cos(phase)[:, None], np.sin(phase)[:, None]
                a, b = np.split(right, 2)
                rotated = np.vstack((a*c-b*s, b*c+a*s))
            for left, base, norm in factors:
                product = left @ rotated
                size = np.linalg.norm(product)
                cosine = np.sum(base * product)/(norm*size) if norm and size else None
                entry["frobenius_norm"].append(float(size))
                entry["cosine"].append(float(np.clip(cosine, -1, 1)) if cosine is not None else None)
                entry["norm_ratio"].append(float(size/norm) if norm else None)
    return {"theta": theta, "mode": "NoPE" if theta is None else "split_half", "by_lag": by_lag}
