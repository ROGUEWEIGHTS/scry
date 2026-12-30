# Depends on: __future__, math, typing, numpy, scry.vision_bus.
# Provides: Pure-FP64 zero-data 3D weight geometry for DFlash2 parallel block-diffusion drafters: multi-depth trunk fusion (`analyze_dflash2_fc`), dynamic causal residual convolutions (`analyze_dflash2_conv`), and rank-R tri-linear Markov bigram lattice selectors (`analyze_dflash2_selector`).
"""Pure-FP64 zero-data scry MRI for DFlash2 block-diffusion speculative drafters."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .vision_bus import enrichment, principal_angles, randomized_svd, top_basis


def _shannon_erank(sv: np.ndarray) -> float:
    s2 = np.asarray(sv, dtype=np.float64) ** 2
    tot = float(np.sum(s2))
    if tot <= 1e-30:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-30]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _gini(vals: np.ndarray) -> float:
    v = np.sort(np.abs(np.asarray(vals, dtype=np.float64)).reshape(-1))
    n = v.size
    tot = float(np.sum(v))
    if n == 0 or tot <= 1e-30:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * v) / (n * tot))


def analyze_dflash2_fc(
    w_fc: np.ndarray,
    target_layers: list[int],
    *,
    bases: Mapping[str, np.ndarray] | None = None,
    rank: int = 32,
) -> dict[str, Any]:
    """Dissect DFlash2 multi-depth fusion `fc: [D, K*D]` across trunk `target_layers`."""
    w = np.asarray(w_fc, dtype=np.float64)
    d_out, d_in = w.shape
    k = len(target_layers)
    if k <= 0 or d_in != k * d_out:
        raise ValueError(f"Expected fc shape ({d_out}, {k * d_out}), got {w.shape}")

    blocks = [w[:, i * d_out : (i + 1) * d_out] for i in range(k)]
    fros2 = [float(np.sum(b * b)) for b in blocks]
    tot = max(sum(fros2), 1e-30)

    per_layer = []
    u_outs = []
    for idx, (layer_id, b, f2) in enumerate(zip(target_layers, blocks, fros2)):
        _, s, _ = randomized_svd(b, rank=min(64, d_out), n_iter=2, seed=7 + idx)
        u_o = top_basis(b, rank=min(rank, d_out), side="left")
        u_outs.append(u_o)
        row: dict[str, Any] = {
            "target_layer": int(layer_id),
            "fro": round(math.sqrt(max(f2, 0.0)), 4),
            "energy_frac": round(f2 / tot, 5),
            "erank_64": round(_shannon_erank(s), 2),
        }
        if bases:
            row["in_enrichment"] = {bn: round(enrichment(b, u, side="right"), 4) for bn, u in bases.items()}
            row["out_enrichment"] = {bn: round(enrichment(b, u, side="left"), 4) for bn, u in bases.items()}
        per_layer.append(row)

    pair_out_cos = {}
    for i in range(k):
        for j in range(i + 1, k):
            pair_out_cos[f"L{target_layers[i]}_vs_L{target_layers[j]}"] = principal_angles(u_outs[i], u_outs[j])
    return {"d_model": d_out, "n_targets": k, "per_layer": per_layer, "pairwise_out_subspace": pair_out_cos}


def analyze_dflash2_conv(conv_base: np.ndarray, conv_proj: np.ndarray | None = None) -> dict[str, Any]:
    """Analyze DFlash2 dynamic causal kernel-2 residual convolution (`base`: `[2, K, D]` or `[D, K, 2]`)."""
    b = np.asarray(conv_base, dtype=np.float64)
    if b.ndim != 3:
        raise ValueError(f"Expected 3D conv_base, got {b.shape}")
    if b.shape[0] == 2 and b.shape[2] >= b.shape[1]:
        arr = b
    elif b.shape[2] == 2 and b.shape[0] >= b.shape[1]:
        arr = np.transpose(b, (2, 1, 0))
    else:
        raise ValueError(f"Ambiguous conv_base shape {b.shape}; expected (2, K, D) or (D, K, 2)")

    sides = {}
    for s in range(2):
        tap0 = arr[s, 0]
        tap1 = arr[s, 1] if arr.shape[1] > 1 else np.zeros_like(tap0)
        e0, e1 = float(np.sum(tap0 * tap0)), float(np.sum(tap1 * tap1))
        sides[f"side_{s}"] = {
            "tap0_mean": round(float(np.mean(tap0)), 5),
            "tap0_rms": round(float(np.sqrt(np.mean(tap0 * tap0))), 5),
            "tap1_mean": round(float(np.mean(tap1)), 5),
            "tap1_rms": round(float(np.sqrt(np.mean(tap1 * tap1))), 5),
            "tap1_over_tap0_energy": round(e1 / max(e0, 1e-30), 5),
            "tap0_tap1_cos": round(float(np.dot(tap0, tap1) / (np.linalg.norm(tap0) * np.linalg.norm(tap1) + 1e-12)), 5),
        }
    out: dict[str, Any] = {"shape_norm": list(arr.shape), "sides": sides}
    if conv_proj is not None:
        p = np.asarray(conv_proj, dtype=np.float64)
        _, sv, _ = randomized_svd(p, rank=min(64, p.shape[0], p.shape[1]), n_iter=2, seed=7)
        out["proj_fro"] = round(float(np.linalg.norm(p)), 4)
        out["proj_erank_64"] = round(_shannon_erank(sv), 2)
    return out


def analyze_dflash2_selector(
    w_hidden: np.ndarray,
    w_prev: np.ndarray,
    w_next: np.ndarray,
    *,
    bases: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Zero-data MRI of DFlash2 rank-R tri-linear Markov bigram lattice selector."""
    wh = np.asarray(w_hidden, dtype=np.float64)  # [rank, d_model]
    wp = np.asarray(w_prev, dtype=np.float64)    # [vocab, rank]
    wn = np.asarray(w_next, dtype=np.float64)    # [vocab, rank]
    rank, d_model = wh.shape
    if wp.shape[1] != rank or wn.shape != wp.shape:
        raise ValueError(f"Expected w_prev/w_next shape (V, {rank}), got {wp.shape}, {wn.shape}")

    sv_h = np.linalg.svd(wh, compute_uv=False)
    gp, gn, gpn = wp.T @ wp, wn.T @ wn, wp.T @ wn
    sv_p = np.sqrt(np.maximum(np.linalg.eigvalsh(gp), 0.0))
    sv_n = np.sqrt(np.maximum(np.linalg.eigvalsh(gn), 0.0))

    diag_cos = np.diag(gpn) / (np.sqrt(np.maximum(np.diag(gp), 1e-30)) * np.sqrt(np.maximum(np.diag(gn), 1e-30)))
    fro2_t = float(np.sum(gp * gn))
    tr_t2 = float(np.sum(gpn * gpn.T))
    bigram_sym_frac = float(np.clip(0.5 * (1.0 + tr_t2 / max(fro2_t, 1e-30)), 0.0, 1.0))

    p_row_n = np.linalg.norm(wp, axis=1)
    n_row_n = np.linalg.norm(wn, axis=1)
    hidden_enr = {bn: round(enrichment(wh, u, side="right"), 4) for bn, u in bases.items()} if bases else {}
    return {
        "rank": int(rank), "d_model": int(d_model), "vocab_size": int(wp.shape[0]),
        "hidden_fro": round(float(np.linalg.norm(sv_h)), 4),
        "hidden_erank": round(_shannon_erank(sv_h), 2),
        "prev_fro": round(float(np.linalg.norm(sv_p)), 4),
        "prev_erank": round(_shannon_erank(sv_p), 2),
        "next_fro": round(float(np.linalg.norm(sv_n)), 4),
        "next_erank": round(_shannon_erank(sv_n), 2),
        "prev_next_diag_cos_mean": round(float(np.mean(diag_cos)), 5),
        "prev_next_diag_cos_abs_mean": round(float(np.mean(np.abs(diag_cos))), 5),
        "bigram_sym_frac": round(bigram_sym_frac, 5),
        "prev_token_norm_gini": round(_gini(p_row_n), 5),
        "next_token_norm_gini": round(_gini(n_row_n), 5),
        "hidden_base_enrichment": hidden_enr,
    }
