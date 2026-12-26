# Depends on: math, typing, numpy.
# Provides: RMSNorm weight resolution, Gemma zero-centered (1+w) norm folding onto gated MLP & attention weights, and raw vs norm-folded diagnostics.
"""Norm-folded MLP and attention diagnostics across Gemma, OLMo-2, Llama/SmolLM3, and Sandwich-Norm layouts."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

_GEMMA_TYPES = frozenset({"gemma", "gemma2", "gemma3", "gemma3_text", "gemma3n", "gemma3n_text"})


def is_gemma_unit_offset(model_type: str | None) -> bool:
    """Return True for Gemma-family architectures using ZeroCenteredRMSNorm (scale = 1 + weight)."""
    if not model_type:
        return False
    mt = str(model_type).strip().lower()
    return mt in _GEMMA_TYPES or mt.startswith("gemma")


def effective_norm_scale(weight: np.ndarray, *, gemma_unit_offset: bool = False) -> np.ndarray:
    """Convert raw RMSNorm weight vector to its effective multiplicative scale in FP64."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 1 or w.size == 0 or not np.isfinite(w).all():
        raise ValueError(f"Expected non-empty finite 1D norm weight, got shape {w.shape}")
    return (1.0 + w) if gemma_unit_offset else w.copy()


def fold_mlp_norms(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    post_norm: np.ndarray | None = None,
    pre_norm: np.ndarray | None = None,
    gemma_unit_offset: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold post-FFN norm onto rows of W_down and optional pre-FFN norm onto columns of W_gate/W_up."""
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Incompatible gated MLP shapes: gate={wg.shape}, up={wu.shape}, down={wd.shape}")
    d_model = wg.shape[1]
    if pre_norm is not None:
        s_pre = effective_norm_scale(pre_norm, gemma_unit_offset=gemma_unit_offset)
        if s_pre.shape != (d_model,):
            raise ValueError(f"pre_norm length {s_pre.shape} != d_model {d_model}")
        wg = wg * s_pre[None, :]
        wu = wu * s_pre[None, :]
    if post_norm is not None:
        s_post = effective_norm_scale(post_norm, gemma_unit_offset=gemma_unit_offset)
        if s_post.shape != (d_model,):
            raise ValueError(f"post_norm length {s_post.shape} != d_model {d_model}")
        wd = s_post[:, None] * wd
    return wg, wu, wd


def mlp_gauge_scores(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    """Compute exact per-neuron trilinear gauge score ||w_gate[j]|| * ||w_up[j]|| * ||w_down[:, j]||."""
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    g = np.linalg.norm(wg, axis=1) * np.linalg.norm(wu, axis=1) * np.linalg.norm(wd, axis=0)
    if not np.isfinite(g).all():
        raise ValueError("Nonfinite mlp_gauge scores")
    return g


def mlp_gauge_summary(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    top_k: int = 64,
) -> dict:
    """Summarize per-neuron mlp_gauge concentration (effective_rank, gini, top_64_share, top_64_indices)."""
    g = mlp_gauge_scores(w_gate, w_up, w_down)
    n = int(g.size)
    k = min(int(top_k), n)
    order = np.argsort(-g, kind="stable")
    tot = float(np.sum(g))
    if n > 0 and tot > 1e-30:
        p = g[order] / tot
        pos = p[p > 0.0]
        erank = float(np.exp(-np.dot(pos, np.log(pos))))
        gini = float(1.0 - np.dot(2.0 * np.arange(n, dtype=np.float64) + 1.0, p) / float(n))
        top_share = float(np.sum(p[:k]))
    else:
        erank, gini, top_share = 0.0, 0.0, 0.0
    return {
        "d_ff": n,
        "mean": round(float(np.mean(g)) if n else 0.0, 6),
        "std": round(float(np.std(g)) if n else 0.0, 6),
        "effective_rank": round(erank, 4),
        "gini": round(gini, 4),
        "top_64_share": round(top_share, 4),
        "top_64_indices": [int(i) for i in order[:k]],
    }


def analyze_norm_folded_mlp_gauge(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    post_norm: np.ndarray | None = None,
    pre_norm: np.ndarray | None = None,
    post_norm_name: str | None = None,
    pre_norm_name: str | None = None,
    gemma_unit_offset: bool = False,
    top_k: int = 64,
) -> dict:
    """Return both raw_mlp_gauge and norm_folded_mlp_gauge diagnostics for one gated MLP layer."""
    raw = mlp_gauge_summary(w_gate, w_up, w_down, top_k=top_k)
    wg_eff, wu_eff, wd_eff = fold_mlp_norms(
        w_gate, w_up, w_down,
        post_norm=post_norm,
        pre_norm=pre_norm,
        gemma_unit_offset=gemma_unit_offset,
    )
    folded = mlp_gauge_summary(wg_eff, wu_eff, wd_eff, top_k=top_k)
    s_raw, s_fold = set(raw["top_64_indices"]), set(folded["top_64_indices"])
    union = len(s_raw | s_fold)
    folded.update({
        "post_norm_name": post_norm_name,
        "pre_norm_name": pre_norm_name,
        "gemma_unit_offset": bool(gemma_unit_offset),
        "post_norm_folded": post_norm is not None,
        "pre_norm_folded": pre_norm is not None,
        "top_64_jaccard_vs_raw": round(len(s_raw & s_fold) / union, 4) if union else 1.0,
    })
    return {
        "raw_mlp_gauge": raw,
        "norm_folded_mlp_gauge": folded,
    }


def resolve_mlp_norms_from_loader(
    try_load: Callable[[str], np.ndarray | None],
    layer: int,
    meta: dict,
) -> dict:
    """Resolve pre- and post-MLP RMSNorm weights for Gemma, OLMo-2, Llama, and Sandwich-Norm layouts."""
    prefix = f"{meta['layer_prefix']}.{layer}."
    gemma_offset = is_gemma_unit_offset(meta.get("model_type"))

    post_norm, post_name = None, None
    for cand_name in ("post_feedforward_layernorm", "post_mlp_norm"):
        arr = try_load(prefix + f"{cand_name}.weight")
        if arr is not None:
            post_norm, post_name = arr, cand_name
            break

    pre_norm, pre_name = None, None
    for cand_name in ("pre_feedforward_layernorm", "mlp_norm"):
        arr = try_load(prefix + f"{cand_name}.weight")
        if arr is not None:
            pre_norm, pre_name = arr, cand_name
            break

    # Standard Llama/SmolLM3/Qwen pre-norm blocks name the pre-MLP norm `post_attention_layernorm`.
    # OLMo-2 has `post_feedforward_layernorm` without `pre_feedforward_layernorm` (post-norm only).
    if pre_norm is None and post_norm is None:
        cand = try_load(prefix + "post_attention_layernorm.weight")
        if cand is not None:
            pre_norm = cand
            pre_name = "post_attention_layernorm"

    return {
        "post_norm": post_norm,
        "pre_norm": pre_norm,
        "post_norm_name": post_name,
        "pre_norm_name": pre_name,
        "gemma_unit_offset": gemma_offset,
    }


def resolve_mlp_norm_arrays(
    layer_norms: dict[str, np.ndarray | None],
    *,
    model_type: str | None = None,
) -> dict:
    """Same architectural norm resolution rule operating on an in-memory dict of layer norm arrays."""
    gemma_offset = is_gemma_unit_offset(model_type)
    post_norm, post_name = None, None
    for cand_name in ("post_feedforward_layernorm", "post_mlp_norm"):
        if layer_norms.get(cand_name) is not None:
            post_norm, post_name = layer_norms[cand_name], cand_name
            break
    pre_norm, pre_name = None, None
    for cand_name in ("pre_feedforward_layernorm", "mlp_norm"):
        if layer_norms.get(cand_name) is not None:
            pre_norm, pre_name = layer_norms[cand_name], cand_name
            break
    if pre_norm is None and post_norm is None:
        cand = layer_norms.get("post_attention_layernorm")
        if cand is not None:
            pre_norm = cand
            pre_name = "post_attention_layernorm"
    return {
        "post_norm": post_norm,
        "pre_norm": pre_norm,
        "post_norm_name": post_name,
        "pre_norm_name": pre_name,
        "gemma_unit_offset": gemma_offset,
    }


def _rms_scalar(w: np.ndarray | None, *, gemma_unit_offset: bool = False) -> float | None:
    if w is None:
        return None
    s = effective_norm_scale(w, gemma_unit_offset=gemma_unit_offset)
    return round(float(np.sqrt(np.mean(s * s))), 4)


def fold_attn_norms(
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    *,
    pre_norm: np.ndarray | None = None,
    post_norm: np.ndarray | None = None,
    q_norm: np.ndarray | None = None,
    k_norm: np.ndarray | None = None,
    gemma_unit_offset: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fold pre/post RMSNorm and per-head QK-Norm scales onto attention projections in FP64."""
    q = np.asarray(w_q, dtype=np.float64).copy()
    k = np.asarray(w_k, dtype=np.float64).copy()
    v = np.asarray(w_v, dtype=np.float64).copy()
    o = np.asarray(w_o, dtype=np.float64).copy()
    d_model = o.shape[0]
    head_dim = o.shape[1] // n_heads
    if q.shape != (n_heads * head_dim, d_model) or k.shape != (n_kv_heads * head_dim, d_model):
        raise ValueError("Incompatible Q/K/O shapes for fold_attn_norms")
    if v.shape != (n_kv_heads * head_dim, d_model):
        raise ValueError("Incompatible V/O shapes for fold_attn_norms")

    if pre_norm is not None:
        s_pre = effective_norm_scale(pre_norm, gemma_unit_offset=gemma_unit_offset)
        if s_pre.shape != (d_model,):
            raise ValueError(f"pre_norm length {s_pre.shape} != d_model {d_model}")
        q *= s_pre[None, :]
        k *= s_pre[None, :]
        v *= s_pre[None, :]
    if post_norm is not None:
        s_post = effective_norm_scale(post_norm, gemma_unit_offset=gemma_unit_offset)
        if s_post.shape != (d_model,):
            raise ValueError(f"post_norm length {s_post.shape} != d_model {d_model}")
        o *= s_post[:, None]
    if q_norm is not None:
        s_q = effective_norm_scale(q_norm, gemma_unit_offset=gemma_unit_offset)
        if s_q.shape == (head_dim,):
            q = (q.reshape(n_heads, head_dim, d_model) * s_q[None, :, None]).reshape(n_heads * head_dim, d_model)
        elif s_q.shape == (n_heads * head_dim,):
            q *= s_q[:, None]
        else:
            raise ValueError(f"q_norm length {s_q.shape} incompatible with head_dim={head_dim}, n_heads={n_heads}")
    if k_norm is not None:
        s_k = effective_norm_scale(k_norm, gemma_unit_offset=gemma_unit_offset)
        if s_k.shape == (head_dim,):
            k = (k.reshape(n_kv_heads, head_dim, d_model) * s_k[None, :, None]).reshape(n_kv_heads * head_dim, d_model)
        elif s_k.shape == (n_kv_heads * head_dim,):
            k *= s_k[:, None]
        else:
            raise ValueError(f"k_norm length {s_k.shape} incompatible with head_dim={head_dim}, n_kv_heads={n_kv_heads}")
    return q, k, v, o


def attn_norm_summary(norms: dict) -> dict:
    """Compact per-layer RMS scale summary of attention pre/post/QK norms."""
    go = bool(norms.get("gemma_unit_offset", False))
    return {
        "pre_norm_name": norms.get("pre_norm_name"),
        "post_norm_name": norms.get("post_norm_name"),
        "q_norm_name": norms.get("q_norm_name"),
        "k_norm_name": norms.get("k_norm_name"),
        "pre_norm_rms": _rms_scalar(norms.get("pre_norm"), gemma_unit_offset=go),
        "post_norm_rms": _rms_scalar(norms.get("post_norm"), gemma_unit_offset=go),
        "q_norm_rms": _rms_scalar(norms.get("q_norm"), gemma_unit_offset=go),
        "k_norm_rms": _rms_scalar(norms.get("k_norm"), gemma_unit_offset=go),
        "gemma_unit_offset": go,
    }


def resolve_attn_norms_from_loader(
    try_load: Callable[[str], np.ndarray | None],
    layer: int,
    meta: dict,
) -> dict:
    """Resolve pre/post attention RMSNorm and Q/K norms across Llama, Gemma, OLMo-2, and custom layouts."""
    prefix = f"{meta['layer_prefix']}.{layer}."
    attn_sub = meta.get("attn_subpath", "self_attn")
    attn_prefix = f"{prefix}{attn_sub}."
    gemma_offset = is_gemma_unit_offset(meta.get("model_type"))

    pre_norm, pre_name = None, None
    for cand in ("input_layernorm", "attn_norm", "attention_norm"):
        arr = try_load(prefix + f"{cand}.weight")
        if arr is not None:
            pre_norm, pre_name = arr, cand
            break

    # Only treat post_attention_layernorm as post-attn norm when MLP has its own pre/post norm.
    has_sep_mlp_norm = any(
        try_load(prefix + f"{n}.weight") is not None
        for n in ("pre_feedforward_layernorm", "post_feedforward_layernorm", "mlp_norm", "post_mlp_norm")
    )
    post_candidates = ("post_attn_norm", "post_attention_layernorm") if has_sep_mlp_norm else ("post_attn_norm",)
    post_norm, post_name = None, None
    for cand in post_candidates:
        arr = try_load(prefix + f"{cand}.weight")
        if arr is not None:
            post_norm, post_name = arr, cand
            break

    q_norm, q_name = None, None
    for cand in ("q_norm", "q_layernorm"):
        arr = try_load(attn_prefix + f"{cand}.weight")
        if arr is not None:
            q_norm, q_name = arr, cand
            break

    k_norm, k_name = None, None
    for cand in ("k_norm", "k_layernorm"):
        arr = try_load(attn_prefix + f"{cand}.weight")
        if arr is not None:
            k_norm, k_name = arr, cand
            break

    return {
        "pre_norm": pre_norm,
        "post_norm": post_norm,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "pre_norm_name": pre_name,
        "post_norm_name": post_name,
        "q_norm_name": q_name,
        "k_norm_name": k_name,
        "gemma_unit_offset": gemma_offset,
    }


def make_checkpoint_norm_loader(load_tensor_fn, model_dir, meta: dict) -> Callable[[int], dict]:
    """Return a per-layer callback resolving optional MLP RMSNorm weights from a safetensors loader."""
    def _try_load(key: str) -> np.ndarray | None:
        try:
            return load_tensor_fn(model_dir, key)
        except (KeyError, FileNotFoundError):
            return None

    return lambda layer: resolve_mlp_norms_from_loader(_try_load, layer, meta)


def make_checkpoint_attn_norm_loader(load_tensor_fn, model_dir, meta: dict) -> Callable[[int], dict]:
    """Return a per-layer callback resolving optional attention pre/post/QK RMSNorm weights."""
    def _try_load(key: str) -> np.ndarray | None:
        try:
            return load_tensor_fn(model_dir, key)
        except (KeyError, FileNotFoundError):
            return None

    return lambda layer: resolve_attn_norms_from_loader(_try_load, layer, meta)
