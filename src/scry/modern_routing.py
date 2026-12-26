# Depends on: math, re, typing, numpy, circuit_extras.py, diagnostics.py, gauge_invariants.py, xray_core.py.
# Provides: safetensors layout auto-discovery, Value-Residual (v_lambda/V0) OV scanning, head-wise attention gate diagnostics, and Block AttnRes query geometry.
"""Zero-data diagnostics for modern residual & attention routing: Value Residual, Gated Attention, Block AttnRes, and custom checkpoint layouts."""

from __future__ import annotations

import math
import re
from typing import Callable

import numpy as np

from .circuit_extras import energy_rank, ov_spectrum_sign
from .diagnostics import team_evidence
from .gauge_invariants import analyze_composite_bilinear, ov_factors_from_weights
from .xray_core import ScalingOptions

_ATTN_PROJ_RE = re.compile(r"^(?P<prefix>.+?)\.(?P<layer>\d+)\.(?P<attn>self_attn|attn|attention)\.(?P<proj>q_proj|qkv_proj)\.weight$")
_MLP_PROJ_RE = re.compile(r"^(?P<prefix>.+?)\.(?P<layer>\d+)\.(?P<mlp>mlp|feed_forward)\.(?P<proj>gate_proj|gate_up_proj|down_proj)\.weight$")
_VRES_SUFFIXES = ("v_lambda", "value_residual_lambda", "v_res_lambda", "lamb")
_GATE_SUFFIXES = ("g_proj.weight", "gate_proj.weight", "attn_gate.weight")
_ATTN_RES_QUERY_RE = re.compile(r"^(?P<head>.+?)(?:\.(?P<layer>\d+))?\.(?P<subname>(?:final_)?attn_res(?:_[a-z0-9]+)?)\.query$")


def discover_checkpoint_layout(keys: set[str], cfg: dict | None = None) -> dict:
    """Auto-infer layer prefix, attention/MLP subpaths, and modern routing keys from safetensors headers."""
    if not keys:
        return {}
    tcfg = (cfg or {}).get("text_config", cfg or {})
    default_prefix = "model.language_model.layers" if "text_config" in (cfg or {}) else "model.layers"

    attn_hits: list[tuple[int, str, str, bool]] = []
    for k in sorted(keys):
        m = _ATTN_PROJ_RE.match(k)
        if m:
            attn_hits.append((int(m.group("layer")), m.group("prefix"), m.group("attn"), m.group("proj") == "qkv_proj"))
    if not attn_hits:
        return {}

    # Prefer matches whose prefix matches the standard HF prefix when multiple stacks exist (e.g. vision + text).
    chosen = next((h for h in attn_hits if h[1] == default_prefix), attn_hits[0])
    _, prefix, attn_sub, fused_qkv = chosen
    layer_ids = sorted({h[0] for h in attn_hits if h[1] == prefix and h[2] == attn_sub})

    mlp_sub = "mlp"
    fused_gate_up = False
    for k in sorted(keys):
        m = _MLP_PROJ_RE.match(k)
        if m and m.group("prefix") == prefix:
            mlp_sub = m.group("mlp")
            if m.group("proj") == "gate_up_proj":
                fused_gate_up = True
            break

    vres_suffix = None
    for suf in _VRES_SUFFIXES:
        if any(f"{prefix}.{i}.{attn_sub}.{suf}" in keys for i in layer_ids):
            vres_suffix = suf
            break

    gate_suffix = None
    for suf in _GATE_SUFFIXES:
        if any(f"{prefix}.{i}.{attn_sub}.{suf}" in keys for i in layer_ids):
            gate_suffix = suf
            break

    attn_res_queries = sorted(k for k in keys if _ATTN_RES_QUERY_RE.match(k))

    out = {
        "layer_prefix": prefix,
        "attn_subpath": attn_sub,
        "mlp_subpath": mlp_sub,
        "fused_qkv": bool(fused_qkv or tcfg.get("model_type") == "phi3"),
        "fused_gate_up": bool(fused_gate_up or tcfg.get("model_type") == "phi3"),
        "value_residual_suffix": vres_suffix,
        "attn_gate_suffix": gate_suffix,
        "has_block_attn_res": bool(attn_res_queries),
        "discovered_from_header": True,
    }
    return out


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def analyze_value_residual_layer(
    v0: np.ndarray,
    wo: np.ndarray,
    v_lambda: np.ndarray | float,
    n_heads: int,
    n_kv_heads: int,
    *,
    seed: int = 2026,
    compare: bool = False,
    unit_composites: bool = False,
    min_ratio: float = 1.0,
    min_team_size: int = 3,
    solver: ScalingOptions = ScalingOptions(),
    copy_trace_threshold: float = 0.4,
    copy_eig_threshold: float = 0.8,
) -> dict:
    """Zero-data analysis of the cross-depth Value-Residual highway W_{O,L} W_{V,0} and blend gate v_lambda."""
    raw = np.asarray(v_lambda, dtype=np.float64).ravel()
    if raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError("v_lambda must be non-empty and finite")
    sig = _sigmoid_arr(raw)
    v0_share = float(np.mean(sig))
    v0_sign = ov_spectrum_sign(v0, wo, n_heads, n_kv_heads)

    tr = v0_sign["trace_norm"]
    eb = v0_sign["eig_balance"]
    copy_heads = [
        h for h in range(n_heads)
        if tr[h] >= copy_trace_threshold and eb[h] >= copy_eig_threshold
    ]
    suppress_heads = [
        h for h in range(n_heads)
        if tr[h] <= -copy_trace_threshold and eb[h] <= -copy_eig_threshold
    ]

    result = {
        "v_lambda_raw": round(float(raw[0]), 6) if raw.size == 1 else [round(float(x), 6) for x in raw],
        "v_lambda_sigmoid": round(float(sig[0]), 6) if sig.size == 1 else [round(float(x), 6) for x in sig],
        "effective_v0_share": round(v0_share, 6),
        "v0_ov_sign": v0_sign,
        "v0_copy_heads": copy_heads,
        "v0_suppress_heads": suppress_heads,
        "v0_trace_range": [round(float(min(tr)), 4), round(float(max(tr)), 4)],
    }
    if compare:
        ov_v0, _ = analyze_composite_bilinear(
            *ov_factors_from_weights(v0, wo, n_heads, n_kv_heads),
            subspace_k=0,
            seed=seed + 700,
            orient_right_vectors=True,
            unit_normalize=unit_composites,
            min_team_size=min_team_size,
            solver=solver,
        )
        ov_v0["evidence"] = team_evidence(
            ov_v0["cliff_team_heads"], ov_v0["cliff_ratio"], n_heads, n_kv_heads, min_ratio
        )
        result["ov_v0"] = ov_v0
    return result


def summarize_value_residual(rows: list[dict], *, high_threshold: float = 0.25, low_threshold: float = 0.15) -> dict | None:
    """Summarize Value-Residual depth routing and detect Split-RAM phase transitions across layers."""
    entries = [(r["layer"], r["value_residual"]) for r in rows if "value_residual" in r]
    if not entries:
        return None
    shares = [(layer, float(vr["effective_v0_share"])) for layer, vr in entries]
    high_layers = [layer for layer, s in shares if s >= high_threshold]
    low_layers = [layer for layer, s in shares if s < low_threshold]

    saw_low = False
    phase_transition = None
    for layer, s in shares:
        if s < low_threshold:
            saw_low = True
        elif saw_low and s >= high_threshold:
            phase_transition = layer
            break

    copy_layers = [
        layer for layer, vr in entries
        if vr["effective_v0_share"] >= high_threshold and vr["v0_copy_heads"]
    ]
    push_pull_layers = [
        layer for layer, vr in entries
        if vr["effective_v0_share"] >= high_threshold and vr["v0_copy_heads"] and vr["v0_suppress_heads"]
    ]
    max_layer, max_share = max(shares, key=lambda pair: pair[1])
    return {
        "n_layers_with_v_res": len(entries),
        "v0_share_by_layer": {f"L{layer:02d}": round(s, 4) for layer, s in shares},
        "max_v0_layer": max_layer,
        "max_v0_share": round(max_share, 4),
        "high_v0_layers": high_layers,
        "low_v0_layers": low_layers,
        "phase_transition_layer": phase_transition,
        "v0_copy_layers": copy_layers,
        "v0_push_pull_layers": push_pull_layers,
        "l00_v0_load_bearing": bool(high_layers),
    }


def analyze_attn_gate(
    w_gate: np.ndarray,
    n_heads: int,
    *,
    w_q: np.ndarray | None = None,
) -> dict:
    """Zero-data diagnostics for standalone attention output gate weights (per-head [H, D] or [H*d_h, D])."""
    g = np.asarray(w_gate, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] % n_heads != 0:
        raise ValueError(f"Expected 2D gate weight with rows divisible by n_heads={n_heads}, got {g.shape}")
    d_model = g.shape[1]
    rows_per_head = g.shape[0] // n_heads
    g_h = g.reshape(n_heads, rows_per_head, d_model)
    norms = np.linalg.norm(g_h, axis=(1, 2))
    mean_n = float(np.mean(norms))
    std_n = float(np.std(norms))
    out = {
        "gate_shape": list(g.shape),
        "rows_per_head": int(rows_per_head),
        "head_norms": [round(float(x), 4) for x in norms],
        "mean_norm": round(mean_n, 4),
        "min_norm": round(float(np.min(norms)), 4),
        "max_norm": round(float(np.max(norms)), 4),
        "norm_cv": round(std_n / mean_n, 4) if mean_n > 1e-12 else 0.0,
    }
    if w_q is not None and rows_per_head == 1:
        q = np.asarray(w_q, dtype=np.float64)
        if q.ndim == 2 and q.shape[1] == d_model and q.shape[0] % n_heads == 0:
            q_h = q.reshape(n_heads, q.shape[0] // n_heads, d_model)
            cos_list = []
            for h in range(n_heads):
                gn = float(norms[h])
                if gn <= 1e-12:
                    cos_list.append(0.0)
                    continue
                _, _, vh = np.linalg.svd(q_h[h], full_matrices=False)
                # Alignment of g_proj[h] with the top right singular direction of W_{Q,h}.
                cos_val = abs(float(np.dot(g_h[h, 0] / gn, vh[0])))
                cos_list.append(round(cos_val, 4))
            out["q_top_sv_abs_cosine"] = cos_list
    return out


def analyze_block_attn_res(
    queries: list[tuple[str, np.ndarray]],
    key_norms: list[tuple[str, np.ndarray]] | None = None,
) -> dict:
    """Zero-data geometry of Block AttnRes routing queries and optional key_norm scales across depth."""
    if not queries:
        raise ValueError("Expected at least one Block AttnRes query vector")
    labels = [lbl for lbl, _ in queries]
    vecs = np.stack([np.asarray(v, dtype=np.float64).ravel() for _, v in queries], axis=0)
    if not np.isfinite(vecs).all():
        raise ValueError("Nonfinite Block AttnRes query vector")
    norms = np.linalg.norm(vecs, axis=1)
    active = norms > 1e-12
    unit = np.zeros_like(vecs)
    unit[active] = vecs[active] / norms[active, None]

    n = len(labels)
    cos_mat = np.clip(unit @ unit.T, -1.0, 1.0)
    if n > 1:
        tri = np.triu_indices(n, k=1)
        off = cos_mat[tri]
        max_idx = int(np.argmax(off))
        min_idx = int(np.argmin(off))
        mean_off = float(np.mean(off))
        mean_abs_off = float(np.mean(np.abs(off)))
        max_cos = float(off[max_idx])
        min_cos = float(off[min_idx])
        max_pair = [labels[int(tri[0][max_idx])], labels[int(tri[1][max_idx])]]
        min_pair = [labels[int(tri[0][min_idx])], labels[int(tri[1][min_idx])]]
    else:
        mean_off = mean_abs_off = max_cos = min_cos = 0.0
        max_pair = min_pair = []

    sv = np.linalg.svd(unit[active], compute_uv=False) if np.any(active) else np.zeros(0)
    out = {
        "n_queries": n,
        "n_nonzero_queries": int(np.sum(active)),
        "query_dim": int(vecs.shape[1]),
        "query_norms": {lbl: round(float(nm), 4) for lbl, nm in zip(labels, norms)},
        "mean_query_norm": round(float(np.mean(norms)), 4),
        "max_query_norm": round(float(np.max(norms)), 4),
        "query_effective_rank": round(energy_rank(sv), 4) if sv.size else 0.0,
        "mean_offdiag_cosine": round(mean_off, 4),
        "mean_abs_offdiag_cosine": round(mean_abs_off, 4),
        "max_cosine": round(max_cos, 4),
        "max_cosine_pair": max_pair,
        "min_cosine": round(min_cos, 4),
        "min_cosine_pair": min_pair,
    }
    if key_norms:
        out["key_norm_rms"] = {
            lbl: round(float(np.sqrt(np.mean(np.asarray(w, dtype=np.float64) ** 2))), 4)
            for lbl, w in key_norms
        }
    return out


def scan_checkpoint_block_attn_res(
    load_tensor_fn: Callable,
    model_dir,
    keys: set[str],
) -> dict | None:
    """Locate and analyze all Block AttnRes query/key_norm tensors in a checkpoint."""
    matched: list[tuple[int, str, str]] = []
    for k in keys:
        m = _ATTN_RES_QUERY_RE.match(k)
        if not m:
            continue
        layer_str = m.group("layer")
        sub = m.group("subname")
        if layer_str is not None:
            order_key = int(layer_str)
            label = f"L{order_key:02d}.{sub}"
        else:
            order_key = 10**9
            label = sub
        matched.append((order_key, label, k))
    if not matched:
        return None
    matched.sort(key=lambda item: (item[0], item[1]))
    queries = [(label, load_tensor_fn(model_dir, key)) for _, label, key in matched]
    key_norms = []
    for _, label, key in matched:
        kn_key = key[:-len(".query")] + ".key_norm.weight"
        if kn_key in keys:
            key_norms.append((label, load_tensor_fn(model_dir, kn_key)))
    return analyze_block_attn_res(queries, key_norms or None)


def make_routing_loaders(load_tensor_fn: Callable, model_dir, meta: dict) -> dict:
    """Build optional per-layer callbacks for Value-Residual, attention gate, and attention norms."""
    prefix = meta.get("layer_prefix", "model.layers")
    attn_sub = meta.get("attn_subpath", "self_attn")
    vres_suf = meta.get("value_residual_suffix")
    gate_suf = meta.get("attn_gate_suffix")

    def _try_load(key: str):
        try:
            return load_tensor_fn(model_dir, key)
        except (KeyError, FileNotFoundError):
            return None

    load_v_lambda = (lambda layer: _try_load(f"{prefix}.{layer}.{attn_sub}.{vres_suf}")) if vres_suf else None
    load_attn_gate = (lambda layer: _try_load(f"{prefix}.{layer}.{attn_sub}.{gate_suf}")) if gate_suf else None
    return {"load_v_lambda": load_v_lambda, "load_attn_gate": load_attn_gate}


def attach_modern_routing_summary(report: dict, rows: list[dict], load_tensor_fn: Callable, model_dir, keys: set[str]) -> None:
    """Attach optional Value-Residual and Block AttnRes summaries to an X-ray report."""
    vr_sum = summarize_value_residual(rows)
    if vr_sum is not None:
        report["value_residual_summary"] = vr_sum
        print(
            f"=== Value Residual: max V0 share={vr_sum['max_v0_share']:.3f} @ L{vr_sum['max_v0_layer']:02d}, "
            f"phase_transition={vr_sum['phase_transition_layer']}, high_v0={vr_sum['high_v0_layers']} ===",
            flush=True,
        )
    attn_res = scan_checkpoint_block_attn_res(load_tensor_fn, model_dir, keys) if keys else None
    if attn_res is not None:
        report["block_attn_res"] = attn_res
        print(
            f"=== Block AttnRes: {attn_res['n_nonzero_queries']}/{attn_res['n_queries']} active queries, "
            f"erank={attn_res['query_effective_rank']:.2f}, mean_cos={attn_res['mean_offdiag_cosine']:+.3f} ===",
            flush=True,
        )

