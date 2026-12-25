# Depends on: math, typing, numpy.
# Provides: exact FP64 function-preserving Transformer attention gauge transforms and forward-equivalence verifier.
"""Exact continuous and discrete gauge symmetries of GQA RoPE/NoPE attention layers in FP64."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def sample_haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an exact Haar-distributed orthogonal matrix in O(dim) via QR sign fix."""
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return np.ascontiguousarray(q * signs, dtype=np.float64)


def _log_spaced_scales(count: int, kappa: float, rng: np.random.Generator) -> np.ndarray:
    """Return `count` positive scales with exact max/min == kappa and unit geometric mean."""
    if kappa < 1.0:
        raise ValueError(f"Condition number kappa must be >= 1.0, got {kappa}")
    if count == 1 or kappa == 1.0:
        return np.ones(count, dtype=np.float64)
    half_log = 0.5 * math.log(kappa)
    exps = np.linspace(-half_log, half_log, count, dtype=np.float64)
    rng.shuffle(exps)
    return np.exp(exps)


def rope_cos_sin(
    seq_len: int,
    head_dim: int,
    rope_theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact HF-convention RoPE (cos, sin) tables of shape (seq_len, head_dim)."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)  # (T, head_dim/2)
    emb = np.concatenate([freqs, freqs], axis=-1)  # (T, head_dim)
    return np.cos(emb), np.sin(emb)


def apply_rope_hf(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply exact HuggingFace `rotate_half` RoPE to (..., T, head_dim) tensor."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return x * cos + rot * sin


def _softmax_last(logits: np.ndarray) -> np.ndarray:
    """Numerically stable FP64 softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def gqa_attention_forward(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    use_rope: bool = True,
    rope_theta: float = 10000.0,
) -> np.ndarray:
    """Exact FP64 causal GQA multi-head self-attention forward pass for X (T, D) -> Y (T, D)."""
    x64 = np.asarray(x, dtype=np.float64)
    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    wv = np.asarray(w_v, dtype=np.float64)
    wo = np.asarray(w_o, dtype=np.float64)

    seq_len, d_model = x64.shape
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}")
    group_size = n_heads // n_kv_heads
    head_dim = wq.shape[0] // n_heads

    # Projections: (H, T, d_h) and (n_kv, T, d_h)
    q = (x64 @ wq.T).reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)
    k = (x64 @ wk.T).reshape(seq_len, n_kv_heads, head_dim).transpose(1, 0, 2)
    v = (x64 @ wv.T).reshape(seq_len, n_kv_heads, head_dim).transpose(1, 0, 2)

    if use_rope:
        cos, sin = rope_cos_sin(seq_len, head_dim, rope_theta=rope_theta)
        q = apply_rope_hf(q, cos, sin)
        k = apply_rope_hf(k, cos, sin)

    k_rep = np.repeat(k, group_size, axis=0)
    v_rep = np.repeat(v, group_size, axis=0)

    scale = 1.0 / math.sqrt(head_dim)
    scores = np.einsum("htd,hsd->hts", q, k_rep) * scale
    causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float64), k=1)
    probs = _softmax_last(scores + causal_mask[None, :, :])

    ctx = np.einsum("hts,hsd->htd", probs, v_rep)  # (H, T, d_h)
    ctx_cat = ctx.transpose(1, 0, 2).reshape(seq_len, n_heads * head_dim)
    return ctx_cat @ wo.T


def verify_attention_layer_invariance(
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    w_q_new: np.ndarray,
    w_k_new: np.ndarray,
    w_v_new: np.ndarray,
    w_o_new: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    use_rope: bool = True,
    rope_theta: float = 10000.0,
    residual_rot: np.ndarray | None = None,
    seq_len: int = 8,
    seed: int = 12345,
    tol: float = 1e-11,
) -> dict:
    """Verify exact FP64 attention output equivalence on random X (T, D) before geometry audit."""
    rng = np.random.default_rng(seed)
    d_model = w_o.shape[0]
    x = rng.standard_normal((seq_len, d_model)) / math.sqrt(d_model)
    y_ref = gqa_attention_forward(
        x, w_q, w_k, w_v, w_o, n_heads=n_heads, n_kv_heads=n_kv_heads,
        use_rope=use_rope, rope_theta=rope_theta,
    )
    if residual_rot is not None:
        r = np.asarray(residual_rot, dtype=np.float64)
        x_in = x @ r.T
        y_expected = y_ref @ r.T
    else:
        x_in = x
        y_expected = y_ref

    y_new = gqa_attention_forward(
        x_in, w_q_new, w_k_new, w_v_new, w_o_new, n_heads=n_heads, n_kv_heads=n_kv_heads,
        use_rope=use_rope, rope_theta=rope_theta,
    )
    diff = y_new - y_expected
    max_abs = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(y_expected))
    rel_err = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0.0 else max_abs
    return {
        "max_abs_err": max_abs,
        "rel_err": rel_err,
        "tol": float(tol),
        "passed": bool(max_abs < tol),
    }


def apply_global_residual_rotation(
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    r_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply global orthogonal residual-stream gauge R in O(D): W_O' = R W_O, W_{Q,K,V}' = W R^T."""
    r = np.asarray(r_mat, dtype=np.float64)
    rt = r.T
    wq_n = np.asarray(w_q, dtype=np.float64) @ rt
    wk_n = np.asarray(w_k, dtype=np.float64) @ rt
    wv_n = np.asarray(w_v, dtype=np.float64) @ rt
    wo_n = r @ np.asarray(w_o, dtype=np.float64)
    return wq_n, wk_n, wv_n, wo_n


def sample_vo_group_transforms(
    n_kv_heads: int,
    head_dim: int,
    mode: str,
    kappa: float = 1.0,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Sample per-KV-group A_g in GL(d_h): 'orthogonal', 'diag', or 'general' with cond == kappa."""
    gen = rng if rng is not None else np.random.default_rng(0)
    mats: list[np.ndarray] = []
    for _ in range(n_kv_heads):
        if mode == "orthogonal":
            mats.append(sample_haar_orthogonal(head_dim, gen))
        elif mode == "diag":
            mats.append(np.diag(_log_spaced_scales(head_dim, kappa, gen)))
        elif mode == "general":
            u = sample_haar_orthogonal(head_dim, gen)
            v = sample_haar_orthogonal(head_dim, gen)
            s = _log_spaced_scales(head_dim, kappa, gen)
            mats.append((u * s[None, :]) @ v.T)
        else:
            raise ValueError(f"Unknown V-O gauge mode {mode!r}")
    return mats


def apply_vo_gauge(
    w_v: np.ndarray,
    w_o: np.ndarray,
    a_list: Sequence[np.ndarray],
    n_heads: int,
    n_kv_heads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact GQA V-O gauge: W_{V,g}' = A_g W_{V,g}, W_{O,h}' = W_{O,h} A_{g(h)}^{-1}."""
    wv = np.asarray(w_v, dtype=np.float64)
    wo = np.asarray(w_o, dtype=np.float64)
    d_model = wo.shape[0]
    head_dim = wo.shape[1] // n_heads
    group_size = n_heads // n_kv_heads
    if len(a_list) != n_kv_heads:
        raise ValueError(f"Expected {n_kv_heads} group matrices, got {len(a_list)}")

    wv_g = wv.reshape(n_kv_heads, head_dim, d_model).copy()
    wo_h = wo.reshape(d_model, n_heads, head_dim).copy()
    for g in range(n_kv_heads):
        ag = np.asarray(a_list[g], dtype=np.float64)
        ag_inv = np.linalg.inv(ag)
        wv_g[g] = ag @ wv_g[g]
        for r in range(group_size):
            h = g * group_size + r
            wo_h[:, h, :] = wo_h[:, h, :] @ ag_inv
    return wv_g.reshape(n_kv_heads * head_dim, d_model), wo_h.reshape(d_model, n_heads * head_dim)


def _rope_conformal_matrix(
    head_dim: int,
    scales: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    """Build exact RoPE-commuting matrix acting as s_i * R(angle_i) on pairs (i, i + head_dim/2)."""
    half = head_dim // 2
    mat = np.zeros((head_dim, head_dim), dtype=np.float64)
    c = scales * np.cos(angles)
    s = scales * np.sin(angles)
    idx = np.arange(half)
    mat[idx, idx] = c
    mat[idx, idx + half] = -s
    mat[idx + half, idx] = s
    mat[idx + half, idx + half] = c
    return mat


def sample_qk_group_transforms(
    n_kv_heads: int,
    head_dim: int,
    mode: str,
    kappa: float = 1.0,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Sample per-KV-group B_g for Q-K gauge (RoPE-commuting or NoPE-general)."""
    gen = rng if rng is not None else np.random.default_rng(0)
    half = head_dim // 2
    mats: list[np.ndarray] = []
    for _ in range(n_kv_heads):
        if mode == "rope_rot2d":
            scales = np.ones(half, dtype=np.float64)
            angles = gen.uniform(0.0, 2.0 * math.pi, size=half)
            mats.append(_rope_conformal_matrix(head_dim, scales, angles))
        elif mode == "rope_diag":
            scales = _log_spaced_scales(half, kappa, gen)
            angles = np.zeros(half, dtype=np.float64)
            mats.append(_rope_conformal_matrix(head_dim, scales, angles))
        elif mode == "rope_conformal":
            scales = _log_spaced_scales(half, kappa, gen)
            angles = gen.uniform(0.0, 2.0 * math.pi, size=half)
            mats.append(_rope_conformal_matrix(head_dim, scales, angles))
        elif mode == "nope_orthogonal":
            mats.append(sample_haar_orthogonal(head_dim, gen))
        elif mode == "nope_general":
            u = sample_haar_orthogonal(head_dim, gen)
            v = sample_haar_orthogonal(head_dim, gen)
            s = _log_spaced_scales(head_dim, kappa, gen)
            mats.append((u * s[None, :]) @ v.T)
        else:
            raise ValueError(f"Unknown Q-K gauge mode {mode!r}")
    return mats


def apply_qk_gauge(
    w_q: np.ndarray,
    w_k: np.ndarray,
    b_list: Sequence[np.ndarray],
    n_heads: int,
    n_kv_heads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact Q-K gauge: W_{Q,h}' = B_{g(h)} W_{Q,h}, W_{K,g}' = B_g^{-T} W_{K,g}."""
    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    d_model = wq.shape[1]
    head_dim = wq.shape[0] // n_heads
    group_size = n_heads // n_kv_heads
    if len(b_list) != n_kv_heads:
        raise ValueError(f"Expected {n_kv_heads} group matrices, got {len(b_list)}")

    wq_h = wq.reshape(n_heads, head_dim, d_model).copy()
    wk_g = wk.reshape(n_kv_heads, head_dim, d_model).copy()
    for g in range(n_kv_heads):
        bg = np.asarray(b_list[g], dtype=np.float64)
        bg_inv_t = np.linalg.inv(bg).T
        wk_g[g] = bg_inv_t @ wk_g[g]
        for r in range(group_size):
            h = g * group_size + r
            wq_h[h] = bg @ wq_h[h]
    return wq_h.reshape(n_heads * head_dim, d_model), wk_g.reshape(n_kv_heads * head_dim, d_model)


def sample_head_kv_permutation(
    n_heads: int,
    n_kv_heads: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Sample GQA-preserving KV-group permutation and induced query-head permutation."""
    group_size = n_heads // n_kv_heads
    kv_perm = [int(x) for x in rng.permutation(n_kv_heads)]
    head_perm: list[int] = []
    for old_g in kv_perm:
        within = [int(x) for x in rng.permutation(group_size)]
        for r in within:
            head_perm.append(old_g * group_size + r)
    return kv_perm, head_perm


def apply_head_kv_permutation(
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    kv_perm: Sequence[int],
    head_perm: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Permute KV groups by `kv_perm` and query/output heads by `head_perm` (new[i] = old[perm[i]])."""
    n_kv = len(kv_perm)
    n_heads = len(head_perm)
    d_model = w_o.shape[0]
    head_dim = w_o.shape[1] // n_heads

    wq = np.asarray(w_q, dtype=np.float64).reshape(n_heads, head_dim, d_model)[list(head_perm)]
    wk = np.asarray(w_k, dtype=np.float64).reshape(n_kv, head_dim, d_model)[list(kv_perm)]
    wv = np.asarray(w_v, dtype=np.float64).reshape(n_kv, head_dim, d_model)[list(kv_perm)]
    wo = np.asarray(w_o, dtype=np.float64).reshape(d_model, n_heads, head_dim)[:, list(head_perm), :]
    return (
        wq.reshape(n_heads * head_dim, d_model),
        wk.reshape(n_kv * head_dim, d_model),
        wv.reshape(n_kv * head_dim, d_model),
        wo.reshape(d_model, n_heads * head_dim),
    )
