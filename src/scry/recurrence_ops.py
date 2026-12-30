# Depends on: __future__, math, typing, numpy, scry.norm_fold.
# Provides: Pure-CPU FP64 static Transformer layer operators (`project_ov_operator`, `swiglu_stein_jacobian`) and exact affine/unanchored recurrence schedule composition (`compose_recurrence_schedule`, `compose_knockout_schedule`) with O(D), GL(d_h), and SwiGLU monomial gauge invariance.
"""Static Transformer layer operators and exact recurrence schedule composition for scry."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .norm_fold import effective_norm_scale

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(32)
_GH_Z = math.sqrt(2.0) * _GH_X
_GH_P = _GH_W / math.sqrt(math.pi)


def _stein_silu_moments(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gaussian expectations E[SiLU(s Z)] and E[SiLU''(s Z)] via 32-pt Gauss-Hermite."""
    sz = s[:, None] * _GH_Z[None, :]
    sig = 1.0 / (1.0 + np.exp(-np.clip(sz, -40.0, 40.0)))
    mu0 = (sz * sig) @ _GH_P
    d2 = sig * (1.0 - sig) * (2.0 + sz * (1.0 - 2.0 * sig))
    mu2 = d2 @ _GH_P
    return mu0, mu2


def project_ov_operator(
    w_v: np.ndarray,
    w_o: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    *,
    basis: np.ndarray | None = None,
    alpha: float | None = None,
    pre_norm: np.ndarray | None = None,
    post_norm: np.ndarray | None = None,
    gemma_unit_offset: bool = False,
) -> np.ndarray:
    """Compute static OV residual perturbation A = alpha * sum_h W_{O,h} W_{V,g(h)} (or Q^T A Q).

    Strictly GL(d_h)-invariant per head and O(D)-covariant (exact O(D) invariance when Q rotates with U).
    """
    wv = np.asarray(w_v, dtype=np.float64)
    wo = np.asarray(w_o, dtype=np.float64)
    d_model = wo.shape[0]
    if n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads != 0:
        raise ValueError(f"Invalid GQA head counts n_heads={n_heads}, n_kv_heads={n_kv_heads}")
    d_h = wo.shape[1] // n_heads
    if wv.shape != (n_kv_heads * d_h, d_model) or wo.shape != (d_model, n_heads * d_h):
        raise ValueError(f"Incompatible OV shapes w_v={wv.shape}, w_o={wo.shape}")
    scale = (1.0 / float(n_heads)) if alpha is None else float(alpha)

    if pre_norm is not None:
        wv = wv * effective_norm_scale(pre_norm, gemma_unit_offset=gemma_unit_offset)[None, :]
    if post_norm is not None:
        wo = effective_norm_scale(post_norm, gemma_unit_offset=gemma_unit_offset)[:, None] * wo

    n_rep = n_heads // n_kv_heads
    if basis is not None:
        q = np.asarray(basis, dtype=np.float64)
        if q.ndim != 2 or q.shape[0] != d_model:
            raise ValueError(f"Basis shape {q.shape} incompatible with d_model={d_model}")
        oq = (q.T @ wo).reshape(q.shape[1], n_heads, d_h)
        vq = (wv @ q).reshape(n_kv_heads, d_h, q.shape[1])
        vq_exp = np.repeat(vq, n_rep, axis=0)
        return scale * np.einsum("ihk,hkj->ij", oq, vq_exp)

    wv_exp = np.repeat(wv.reshape(n_kv_heads, d_h, d_model), n_rep, axis=0).reshape(n_heads * d_h, d_model)
    return scale * (wo @ wv_exp)


def swiglu_stein_jacobian(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    sigma: float | None = None,
    basis: np.ndarray | None = None,
    pre_norm: np.ndarray | None = None,
    post_norm: np.ndarray | None = None,
    gemma_unit_offset: bool = False,
) -> np.ndarray:
    """Exact Gaussian Stein-expected Jacobian E[nabla_x W_d(SiLU(W_g x) * W_u x)] for x ~ N(0, sigma^2 I).

    Strictly invariant under SwiGLU monomial gauge (W_u, W_d) -> (D W_u, W_d D^-1), neuron
    permutation S_{d_ff}, and O(D)-covariant. Default sigma = 1/sqrt(D) matches unit-RMS pre-norm.
    Validity boundary: linear expectation under isotropic Gaussian inputs; omits input-conditioned gating.
    """
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Bad SwiGLU shapes gate={wg.shape}, up={wu.shape}, down={wd.shape}")
    d_model = wg.shape[1]
    sig_x = (1.0 / math.sqrt(float(d_model))) if sigma is None else float(sigma)
    if sig_x <= 0.0:
        raise ValueError(f"sigma must be positive, got {sig_x}")

    if pre_norm is not None:
        s_pre = effective_norm_scale(pre_norm, gemma_unit_offset=gemma_unit_offset)
        wg = wg * s_pre[None, :]
        wu = wu * s_pre[None, :]
    if post_norm is not None:
        s_post = effective_norm_scale(post_norm, gemma_unit_offset=gemma_unit_offset)
        wd = s_post[:, None] * wd

    g_norms = np.linalg.norm(wg, axis=1)
    gu_dots = np.sum(wg * wu, axis=1)
    mu0, mu2 = _stein_silu_moments(sig_x * g_norms)
    c_g = mu2 * (sig_x * sig_x) * gu_dots

    if basis is not None:
        q = np.asarray(basis, dtype=np.float64)
        if q.ndim != 2 or q.shape[0] != d_model:
            raise ValueError(f"Basis shape {q.shape} incompatible with d_model={d_model}")
        wd_q = q.T @ wd
        wu_q = wu @ q
        wg_q = wg @ q
        return wd_q @ (mu0[:, None] * wu_q + c_g[:, None] * wg_q)

    return wd @ (mu0[:, None] * wu + c_g[:, None] * wg)


def validate_layer_ops(layer_ops: Sequence[np.ndarray]) -> list[np.ndarray]:
    if not layer_ops:
        raise ValueError("Expected at least one square layer operator")
    mats = [np.asarray(m, dtype=np.float64) for m in layer_ops]
    d = mats[0].shape[0]
    for idx, m in enumerate(mats):
        if m.ndim != 2 or m.shape != (d, d) or not np.all(np.isfinite(m)):
            raise ValueError(f"Layer operator {idx} must be finite square ({d}, {d}), got {m.shape}")
    return mats


def suffix_operator(ops: Sequence[np.ndarray], width: int) -> np.ndarray:
    n = len(ops)
    if not (1 <= int(width) <= n):
        raise ValueError(f"Suffix width {width} out of bounds [1, {n}]")
    acc = np.eye(ops[0].shape[0], dtype=np.float64)
    for idx in range(n - int(width), n):
        acc = ops[idx] @ acc
    return acc


def compose_recurrence_schedule(
    layer_ops: Sequence[np.ndarray],
    schedule: Sequence[int],
    *,
    mode: str = "anchored",
    eta: float | None = None,
    exit_average: bool = False,
) -> dict[str, Any]:
    """Build exact linear operator trajectory for a suffix recurrence schedule (excluding pass 0).

    Modes:
      - `anchored`: U-Loop depth-specific anchor h_r = (1-eta) a_{ell_r} + eta y_{r-1} => M_r = (1-eta) F + eta S_{w_r} M_{r-1}.
      - `prelude`: Fixed-prelude anchor h_r = (1-eta) x_0 + eta y_{r-1} => M_r = (1-eta) S_{w_r} + eta S_{w_r} M_{r-1}.
      - `rolling`: Updates saved per-depth anchor inputs a_ell whenever layer ell executes.
      - `unanchored`: Pure suffix composition M_r = S_{w_r} M_{r-1} (equivalent to eta=1).
    """
    ops = validate_layer_ops(layer_ops)
    n_layers = len(ops)
    d = ops[0].shape[0]
    sched = [int(w) for w in schedule]
    k_total = len(sched) + 1
    if mode not in ("anchored", "prelude", "rolling", "unanchored"):
        raise ValueError(f"Unknown recurrence mode {mode!r}")
    eta_val = 1.0 if mode == "unanchored" else (1.0 / float(k_total) if eta is None else float(eta))
    if not (0.0 < eta_val <= 1.0):
        raise ValueError(f"eta must lie in (0, 1], got {eta_val}")

    saved: list[np.ndarray] = []
    cur = np.eye(d, dtype=np.float64)
    for op in ops:
        saved.append(cur.copy())
        cur = op @ cur
    f_full = cur.copy()
    passes: list[np.ndarray] = [f_full]

    for w in sched:
        s_w = suffix_operator(ops, w)
        ell = n_layers - w
        prev = passes[-1]
        if mode == "unanchored":
            m_next = s_w @ prev
        elif mode == "anchored":
            m_next = (1.0 - eta_val) * f_full + eta_val * (s_w @ prev)
        elif mode == "prelude":
            m_next = (1.0 - eta_val) * s_w + eta_val * (s_w @ prev)
        else:
            h = (1.0 - eta_val) * saved[ell] + eta_val * prev
            for idx in range(ell, n_layers):
                saved[idx] = h.copy()
                h = ops[idx] @ h
            m_next = h
        passes.append(m_next)

    final_op = 0.5 * (passes[0] + passes[-1]) if exit_average else passes[-1]
    deltas = [passes[r] - passes[r - 1] for r in range(1, len(passes))]
    return {
        "mode": mode,
        "eta": eta_val,
        "exit_average": bool(exit_average),
        "schedule": sched,
        "k_total": k_total,
        "full_core": f_full,
        "passes": passes,
        "deltas": deltas,
        "final_operator": final_op,
    }


def compose_knockout_schedule(
    layer_ops: Sequence[np.ndarray],
    k_passes: int,
    *,
    omit_layer: int | None = None,
    omit_pass: int | None = None,
    mode: str = "prelude",
    eta: float = 0.85,
) -> np.ndarray:
    """Compute final linear operator for K full passes with optional single (layer, pass) omission.

    `omit_pass` is 0-indexed (`0 .. k_passes-1`); `omit_layer` is 0-indexed (`0 .. L-1`).
    """
    ops = validate_layer_ops(layer_ops)
    n_layers = len(ops)
    d = ops[0].shape[0]
    eye = np.eye(d, dtype=np.float64)
    cur = eye.copy()
    for p in range(int(k_passes)):
        h = eye.copy() if p == 0 else ((1.0 - eta) * eye + eta * cur if mode == "prelude" else cur)
        for li in range(n_layers):
            if omit_layer is not None and omit_pass is not None and p == int(omit_pass) and li == int(omit_layer):
                continue
            h = ops[li] @ h
        cur = h
    return cur
