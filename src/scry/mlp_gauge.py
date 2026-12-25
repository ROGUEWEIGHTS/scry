# Depends on: math, typing, numpy.
# Provides: exact FP64 gated/standard MLP gauge symmetries (P, D, R), negative controls, forward verifier, and canonical balanced MLP descriptors.
"""Exact gauge symmetries and canonical gauge-invariant descriptors for Gated (SwiGLU/GeGLU) and 2-layer MLPs."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _erf_vec(z: np.ndarray) -> np.ndarray:
    """Vectorized FP64 error function using math.erf without scipy dependency."""
    flat = np.asarray(z, dtype=np.float64).ravel()
    out = np.fromiter((math.erf(float(v)) for v in flat), dtype=np.float64, count=flat.size)
    return out.reshape(z.shape)


def apply_activation(z: np.ndarray, activation: str = "silu") -> np.ndarray:
    """Apply FP64 elementwise activation: silu, gelu, gelu_tanh, relu, or square."""
    x = np.asarray(z, dtype=np.float64)
    if activation == "silu":
        # Numerically stable sigmoid * x
        sig = np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
        return x * sig
    if activation in ("gelu", "gelu_exact"):
        return 0.5 * x * (1.0 + _erf_vec(x / math.sqrt(2.0)))
    if activation in ("gelu_tanh", "gelu_pytorch_tanh"):
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))
    if activation == "relu":
        return np.maximum(x, 0.0)
    if activation == "square":
        return x * x
    raise ValueError(f"Unsupported activation {activation!r}")


def gated_mlp_forward(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    activation: str = "silu",
) -> np.ndarray:
    """Exact FP64 forward pass f(x) = W_down (sigma(W_gate x) * (W_up x)) for row-batched x (T, D)."""
    x64 = np.asarray(x, dtype=np.float64)
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    hidden = apply_activation(x64 @ wg.T, activation) * (x64 @ wu.T)
    return hidden @ wd.T


def standard_mlp_forward(
    x: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    b_up: np.ndarray | None = None,
    b_down: np.ndarray | None = None,
    activation: str = "relu",
) -> np.ndarray:
    """Exact FP64 forward pass f(x) = W_down sigma(W_up x + b_up) + b_down for row-batched x (T, D)."""
    x64 = np.asarray(x, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    pre = x64 @ wu.T
    if b_up is not None:
        pre = pre + np.asarray(b_up, dtype=np.float64)[None, :]
    out = apply_activation(pre, activation) @ wd.T
    if b_down is not None:
        out = out + np.asarray(b_down, dtype=np.float64)[None, :]
    return out


def sample_mlp_permutation(d_ff: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a uniform random neuron permutation P in S_{d_ff}."""
    return np.asarray(rng.permutation(d_ff), dtype=np.int64)


def sample_positive_diag_scales(
    d_ff: int,
    kappa: float = 10.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample positive diagonal scales d_1..d_{d_ff} with exact max/min == kappa and unit geomean."""
    if kappa < 1.0:
        raise ValueError(f"kappa must be >= 1.0, got {kappa}")
    if d_ff == 1 or kappa == 1.0:
        return np.ones(d_ff, dtype=np.float64)
    gen = rng if rng is not None else np.random.default_rng(0)
    half_log = 0.5 * math.log(kappa)
    exps = np.linspace(-half_log, half_log, d_ff, dtype=np.float64)
    gen.shuffle(exps)
    return np.exp(exps)


def apply_gated_mlp_permutation(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    perm: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact symmetry 1: W_gate' = P W_gate, W_up' = P W_up, W_down' = W_down P^T."""
    idx = np.asarray(perm, dtype=np.int64)
    wg = np.asarray(w_gate, dtype=np.float64)[idx, :]
    wu = np.asarray(w_up, dtype=np.float64)[idx, :]
    wd = np.asarray(w_down, dtype=np.float64)[:, idx]
    return np.ascontiguousarray(wg), np.ascontiguousarray(wu), np.ascontiguousarray(wd)


def apply_gated_mlp_diag_scale(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    scales: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact symmetry 2: W_up' = D W_up, W_down' = W_down D^{-1}, W_gate unchanged (D > 0)."""
    d = np.asarray(scales, dtype=np.float64)
    if np.any(d <= 0.0):
        raise ValueError("Diagonal scales must be strictly positive")
    wg = np.asarray(w_gate, dtype=np.float64).copy()
    wu = np.asarray(w_up, dtype=np.float64) * d[:, None]
    wd = np.asarray(w_down, dtype=np.float64) / d[None, :]
    return wg, wu, wd


def apply_gated_mlp_residual_rotation(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    r_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact symmetry 3: W_down' = R W_down, W_up' = W_up R^T, W_gate' = W_gate R^T for R in O(D)."""
    r = np.asarray(r_mat, dtype=np.float64)
    rt = r.T
    wg = np.asarray(w_gate, dtype=np.float64) @ rt
    wu = np.asarray(w_up, dtype=np.float64) @ rt
    wd = r @ np.asarray(w_down, dtype=np.float64)
    return wg, wu, wd


def apply_gated_mlp_gate_scale_negative_control(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    scales: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Negative control: scale W_gate by D and W_down by D^{-1}; breaks forward equivalence for nonlinear sigma."""
    d = np.asarray(scales, dtype=np.float64)
    if np.any(d <= 0.0):
        raise ValueError("Diagonal scales must be strictly positive")
    wg = np.asarray(w_gate, dtype=np.float64) * d[:, None]
    wu = np.asarray(w_up, dtype=np.float64).copy()
    wd = np.asarray(w_down, dtype=np.float64) / d[None, :]
    return wg, wu, wd


def apply_standard_mlp_gauge(
    w_up: np.ndarray,
    w_down: np.ndarray,
    b_up: np.ndarray | None = None,
    b_down: np.ndarray | None = None,
    perm: Sequence[int] | None = None,
    scales: Sequence[float] | None = None,
    r_mat: np.ndarray | None = None,
    scale_power: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Apply (P, D, R) to standard 2-layer MLP; scale_power=1 exact for ReLU, 2 exact for square."""
    wu = np.asarray(w_up, dtype=np.float64).copy()
    wd = np.asarray(w_down, dtype=np.float64).copy()
    bu = None if b_up is None else np.asarray(b_up, dtype=np.float64).copy()
    bd = None if b_down is None else np.asarray(b_down, dtype=np.float64).copy()
    if perm is not None:
        idx = np.asarray(perm, dtype=np.int64)
        wu, wd = wu[idx, :], wd[:, idx]
        if bu is not None:
            bu = bu[idx]
    if scales is not None:
        d = np.asarray(scales, dtype=np.float64)
        wu = wu * d[:, None]
        if bu is not None:
            bu = bu * d
        wd = wd / (d ** scale_power)[None, :]
    if r_mat is not None:
        r = np.asarray(r_mat, dtype=np.float64)
        wu = wu @ r.T
        wd = r @ wd
        if bd is not None:
            bd = r @ bd
    return wu, wd, bu, bd


def verify_gated_mlp_invariance(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    w_gate_new: np.ndarray,
    w_up_new: np.ndarray,
    w_down_new: np.ndarray,
    activation: str = "silu",
    residual_rot: np.ndarray | None = None,
    seq_len: int = 12,
    seed: int = 20261220,
    tol: float = 1e-14,
) -> dict:
    """Verify exact FP64 forward equivalence of a gated MLP transform on random X (T, D)."""
    rng = np.random.default_rng(seed)
    d_model = int(w_down.shape[0])
    x = rng.standard_normal((seq_len, d_model)) / math.sqrt(d_model)
    y_ref = gated_mlp_forward(x, w_gate, w_up, w_down, activation=activation)
    if residual_rot is not None:
        r = np.asarray(residual_rot, dtype=np.float64)
        x_in = x @ r.T
        y_expected = y_ref @ r.T
    else:
        x_in = x
        y_expected = y_ref
    y_new = gated_mlp_forward(x_in, w_gate_new, w_up_new, w_down_new, activation=activation)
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


def verify_standard_mlp_invariance(
    w_up: np.ndarray,
    w_down: np.ndarray,
    w_up_new: np.ndarray,
    w_down_new: np.ndarray,
    b_up: np.ndarray | None = None,
    b_down: np.ndarray | None = None,
    b_up_new: np.ndarray | None = None,
    b_down_new: np.ndarray | None = None,
    activation: str = "relu",
    residual_rot: np.ndarray | None = None,
    seq_len: int = 12,
    seed: int = 20261221,
    tol: float = 1e-14,
) -> dict:
    """Verify exact FP64 forward equivalence of a standard 2-layer MLP transform."""
    rng = np.random.default_rng(seed)
    d_model = int(w_down.shape[0])
    x = rng.standard_normal((seq_len, d_model)) / math.sqrt(d_model)
    y_ref = standard_mlp_forward(x, w_up, w_down, b_up=b_up, b_down=b_down, activation=activation)
    if residual_rot is not None:
        r = np.asarray(residual_rot, dtype=np.float64)
        x_in, y_expected = x @ r.T, y_ref @ r.T
    else:
        x_in, y_expected = x, y_ref
    y_new = standard_mlp_forward(
        x_in, w_up_new, w_down_new, b_up=b_up_new, b_down=b_down_new, activation=activation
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


def canonical_balanced_gated_mlp(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
) -> dict:
    """Canonicalize a gated MLP via nuclear scaling d_j = sqrt(||w_down,j|| / ||w_up,j||).

    Maps every (P, D)-equivalent gated MLP to identical balanced weights up to permutation P.
    """
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)

    n_down = np.linalg.norm(wd, axis=0)
    n_up = np.linalg.norm(wu, axis=1)
    n_gate = np.linalg.norm(wg, axis=1)
    m_bilinear = n_down * n_up

    valid = (n_down > 1e-30) & (n_up > 1e-30)
    d_canon = np.ones_like(m_bilinear)
    d_canon[valid] = np.sqrt(n_down[valid] / n_up[valid])

    wu_bal = wu * d_canon[:, None]
    wd_bal = wd / d_canon[None, :]
    u_down_hat = np.divide(wd, np.maximum(n_down, 1e-30)[None, :])
    u_up_hat = np.divide(wu, np.maximum(n_up, 1e-30)[:, None])
    u_gate_hat = np.divide(wg, np.maximum(n_gate, 1e-30)[:, None])

    return {
        "w_gate": wg,
        "w_up_bal": wu_bal,
        "w_down_bal": wd_bal,
        "d_canon": d_canon,
        "m_bilinear": m_bilinear,
        "m_trilinear": m_bilinear * n_gate,
        "n_gate": n_gate,
        "n_up_raw": n_up,
        "n_down_raw": n_down,
        "down_unit": u_down_hat,
        "up_unit": u_up_hat,
        "gate_unit": u_gate_hat,
        "nuclear_mass": float(np.sum(m_bilinear)),
        "trilinear_mass": float(np.sum(m_bilinear * n_gate)),
        "raw_imbalance_median": float(np.median(np.maximum(d_canon[valid], 1.0 / d_canon[valid]))) if np.any(valid) else 1.0,
    }


def canonical_balanced_standard_mlp(w_up: np.ndarray, w_down: np.ndarray) -> dict:
    """Canonical balanced descriptor for a standard 2-layer MLP W_down sigma(W_up x)."""
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    n_down = np.linalg.norm(wd, axis=0)
    n_up = np.linalg.norm(wu, axis=1)
    m_bilinear = n_down * n_up
    valid = (n_down > 1e-30) & (n_up > 1e-30)
    d_canon = np.ones_like(m_bilinear)
    d_canon[valid] = np.sqrt(n_down[valid] / n_up[valid])
    return {
        "w_up_bal": wu * d_canon[:, None],
        "w_down_bal": wd / d_canon[None, :],
        "d_canon": d_canon,
        "m_bilinear": m_bilinear,
        "down_unit": np.divide(wd, np.maximum(n_down, 1e-30)[None, :]),
        "up_unit": np.divide(wu, np.maximum(n_up, 1e-30)[:, None]),
        "nuclear_mass": float(np.sum(m_bilinear)),
    }


def mlp_gauge_invariant_grams(
    w_down: np.ndarray,
    w_up: np.ndarray,
    w_gate: np.ndarray | None = None,
    include_linear_path: bool = False,
) -> dict[str, np.ndarray]:
    """Build strictly (P, D)-invariant, R-covariant D x D PSD Gram matrices for an MLP layer."""
    if w_gate is not None:
        bal = canonical_balanced_gated_mlp(w_gate, w_up, w_down)
        g_gate = bal["w_gate"].T @ bal["w_gate"]
        g_gate = 0.5 * (g_gate + g_gate.T)
    else:
        bal = canonical_balanced_standard_mlp(w_up, w_down)
        g_gate = None

    g_down = bal["w_down_bal"] @ bal["w_down_bal"].T
    g_down = 0.5 * (g_down + g_down.T)
    g_up = bal["w_up_bal"].T @ bal["w_up_bal"]
    g_up = 0.5 * (g_up + g_up.T)

    out: dict[str, np.ndarray] = {"down": g_down, "up": g_up}
    if g_gate is not None:
        out["gate"] = g_gate
    if include_linear_path:
        m_lin = np.asarray(w_down, dtype=np.float64) @ np.asarray(w_up, dtype=np.float64)
        g_lo = m_lin @ m_lin.T
        g_li = m_lin.T @ m_lin
        out["lin_out"] = 0.5 * (g_lo + g_lo.T)
        out["lin_in"] = 0.5 * (g_li + g_li.T)
    return out
