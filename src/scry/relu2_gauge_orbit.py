# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 cubic ReLU^2 gauge-orbit math (`relu2_gauge_scales`, `apply_relu2_gauge_np`, `relu2_gauge_invariant_gnorm`, `relu2_noether_residual`) for exact per-neuron GL(1)^{d_ff} steering (`equal_norm`, `min_energy` 1/sqrt(2), `equal_rel_update`, `min_grad_energy`), contravariant Adam moment transforms, gauge-invariant gradient norms, and Noether/Euler symmetry residuals.
"""Exact per-neuron cubic ReLU^2 gauge-orbit invariants, Noether residuals, and steering operators."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

VALID_GAUGE_TARGETS = frozenset({"equal_norm", "min_energy", "equal_rel_update", "min_grad_energy"})


def relu2_gauge_scales(
    wu: np.ndarray,
    wd: np.ndarray,
    *,
    target: str = "equal_norm",
    gu: np.ndarray | None = None,
    gd: np.ndarray | None = None,
    du: np.ndarray | None = None,
    dd: np.ndarray | None = None,
    eps: float = 1e-8,
    min_scale: float = 1e-3,
    max_scale: float = 1e3,
) -> np.ndarray:
    """Compute exact per-neuron cubic gauge scales `s_i > 0` for `(wu'_i = s_i wu_i, wd'_i = wd_i / s_i^2)`.

    Inputs: `wu [I, D]`, `wd [D, I]`.
    Supported targets:
      - `equal_norm`:       `||wu'_i|| = ||wd'_i||`                -> `s_i = (||wd_i|| / ||wu_i||)^(1/3)`
      - `min_energy`:       min `||wu'_i||^2 + ||wd'_i||^2`        -> `||wd'_i|| / ||wu'_i|| = 1/sqrt(2)`,
                                                                      `s_i = (2 * ||wd_i||^2 / ||wu_i||^2)^(1/6)`
      - `equal_rel_update`: `||du_i|| / ||wu'_i|| = ||dd_i|| / ||wd'_i||` (Adam relative LR steering!)
                                                                      -> `s_i = ((||wd_i||/||wu_i||) * (||du_i||/||dd_i||))^(1/3)`
      - `min_grad_energy`:  min `||gu'_i||^2 + ||gd'_i||^2`        -> `||gu'_i|| = sqrt(2) * ||gd'_i||`,
                                                                      `s_i = (||gu_i||^2 / (2 * ||gd_i||^2))^(1/6)`
    """
    if target not in VALID_GAUGE_TARGETS:
        raise ValueError(f"Unknown target {target!r}; expected one of {sorted(VALID_GAUGE_TARGETS)}")
    wu64 = np.asarray(wu, dtype=np.float64)
    wd64 = np.asarray(wd, dtype=np.float64)
    if wu64.ndim != 2 or wd64.ndim != 2 or wu64.shape[0] != wd64.shape[1]:
        raise ValueError(f"Shape mismatch: wu={wu64.shape}, wd={wd64.shape}")

    nu = np.linalg.norm(wu64, axis=1)
    nd = np.linalg.norm(wd64, axis=0)
    active = (nu > eps) & (nd > eps)
    s = np.ones_like(nu, dtype=np.float64)

    if target == "equal_norm":
        s[active] = np.cbrt(nd[active] / nu[active])
    elif target == "min_energy":
        # Minimizes s^2 ||wu||^2 + s^-4 ||wd||^2 -> 2 s ||wu||^2 - 4 s^-5 ||wd||^2 = 0 -> s^6 = 2 ||wd||^2 / ||wu||^2
        s[active] = np.power(2.0 * (nd[active] * nd[active]) / (nu[active] * nu[active]), 1.0 / 6.0)
    elif target == "equal_rel_update":
        if du is None or dd is None:
            raise ValueError("target='equal_rel_update' requires update norms `du` [I, D] and `dd` [D, I]")
        ndu = np.linalg.norm(np.asarray(du, dtype=np.float64), axis=1)
        ndd = np.linalg.norm(np.asarray(dd, dtype=np.float64), axis=0)
        act2 = active & (ndu > eps) & (ndd > eps)
        s[act2] = np.cbrt((nd[act2] / nu[act2]) * (ndu[act2] / ndd[act2]))
    elif target == "min_grad_energy":
        if gu is None or gd is None:
            raise ValueError("target='min_grad_energy' requires gradients `gu` [I, D] and `gd` [D, I]")
        ngu = np.linalg.norm(np.asarray(gu, dtype=np.float64), axis=1)
        ngd = np.linalg.norm(np.asarray(gd, dtype=np.float64), axis=0)
        act2 = active & (ngu > eps) & (ngd > eps)
        # Minimizes s^-2 ||gu||^2 + s^4 ||gd||^2 -> -2 s^-3 ||gu||^2 + 4 s^3 ||gd||^2 = 0 -> s^6 = ||gu||^2 / (2 ||gd||^2)
        s[act2] = np.power((ngu[act2] * ngu[act2]) / (2.0 * ngd[act2] * ngd[act2]), 1.0 / 6.0)

    return np.clip(s, float(min_scale), float(max_scale))


def apply_relu2_gauge_np(
    wu: np.ndarray,
    wd: np.ndarray,
    s: np.ndarray | float,
    *,
    gu: np.ndarray | None = None,
    gd: np.ndarray | None = None,
    m_u: np.ndarray | None = None,
    v_u: np.ndarray | None = None,
    m_d: np.ndarray | None = None,
    v_d: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Apply exact cubic gauge `(s*wu, wd/s^2)` and exact contravariant gradient & Adam moment transforms."""
    wu64 = np.asarray(wu, dtype=np.float64)
    wd64 = np.asarray(wd, dtype=np.float64)
    sv = np.broadcast_to(np.asarray(s, dtype=np.float64), (wu64.shape[0],))
    s2 = sv * sv
    s4 = s2 * s2

    out: dict[str, np.ndarray] = {
        "wu": wu64 * sv[:, None],
        "wd": wd64 / s2[None, :],
    }
    if gu is not None:
        out["gu"] = np.asarray(gu, dtype=np.float64) / sv[:, None]
    if gd is not None:
        out["gd"] = np.asarray(gd, dtype=np.float64) * s2[None, :]
    if m_u is not None:
        out["m_u"] = np.asarray(m_u, dtype=np.float64) / sv[:, None]
    if v_u is not None:
        out["v_u"] = np.asarray(v_u, dtype=np.float64) / s2[:, None]
    if m_d is not None:
        out["m_d"] = np.asarray(m_d, dtype=np.float64) * s2[None, :]
    if v_d is not None:
        out["v_d"] = np.asarray(v_d, dtype=np.float64) * s4[None, :]
    return out


def relu2_gauge_invariant_gnorm(
    wu: np.ndarray,
    wd: np.ndarray,
    gu: np.ndarray,
    gd: np.ndarray,
) -> dict[str, float]:
    """Compute exact per-neuron GL(1)^{d_ff} invariant gradient norm `G_inv_neuron` and matrix-level `G_inv_mat`.

    Under any independent per-neuron rescaling `(s_i * wu_i, wd_i / s_i^2)`, gradients transform as
    `(gu_i / s_i, s_i^2 * gd_i)`, so `||wu_i||*||gu_i||` and `||wd_i||*||gd_i||` are exact invariants.
    """
    wu64 = np.asarray(wu, dtype=np.float64)
    wd64 = np.asarray(wd, dtype=np.float64)
    gu64 = np.asarray(gu, dtype=np.float64)
    gd64 = np.asarray(gd, dtype=np.float64)

    nu = np.linalg.norm(wu64, axis=1)
    nd = np.linalg.norm(wd64, axis=0)
    ngu = np.linalg.norm(gu64, axis=1)
    ngd = np.linalg.norm(gd64, axis=0)

    g_inv_neuron = float(math.sqrt(float(np.sum((nu * ngu) ** 2 + (nd * ngd) ** 2))))
    g_inv_mat = float(
        math.sqrt(
            (float(np.linalg.norm(wu64)) * float(np.linalg.norm(gu64))) ** 2
            + (float(np.linalg.norm(wd64)) * float(np.linalg.norm(gd64))) ** 2
        )
    )
    g_euclid = float(math.sqrt(float(np.sum(gu64 * gu64) + np.sum(gd64 * gd64))))
    return {
        "g_inv_neuron": g_inv_neuron,
        "g_inv_mat": g_inv_mat,
        "g_euclid": g_euclid,
    }


def relu2_noether_residual(
    wu: np.ndarray,
    wd: np.ndarray,
    gu: np.ndarray,
    gd: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Exact per-neuron & expert-wide Noether/Euler gauge symmetry residual `<w_{u,i}, g_{u,i}> - 2<w_{d,i}, g_{d,i}>`.

    Along every exact cubic ReLU^2 gauge orbit `s_i -> (s_i w_{u,i}, s_i^-2 w_{d,i})`, the directional
    derivative `dL/ds_i|_{s_i=1} = <w_{u,i}, g_{u,i}> - 2<w_{d,i}, g_{d,i}>` vanishes identically.
    Non-zero residuals expose activation clamping, BF16 rounding, explicit regularization, or homogeneity breaks.
    """
    wu64 = np.asarray(wu, dtype=np.float64)
    wd64 = np.asarray(wd, dtype=np.float64)
    gu64 = np.asarray(gu, dtype=np.float64)
    gd64 = np.asarray(gd, dtype=np.float64)

    a_i = np.sum(wu64 * gu64, axis=1)
    b_i = 2.0 * np.sum(wd64 * gd64, axis=0)
    abs_i = np.abs(a_i - b_i)
    rel_i = abs_i / (np.abs(a_i) + np.abs(b_i) + float(eps))

    a_tot = float(np.sum(a_i))
    b_tot = float(np.sum(b_i))
    abs_tot = abs(a_tot - b_tot)
    rel_tot = abs_tot / (abs(a_tot) + abs(b_tot) + float(eps))
    return {
        "neuron_abs_mean": float(np.mean(abs_i)),
        "neuron_abs_max": float(np.max(abs_i)),
        "neuron_rel_mean": float(np.mean(rel_i)),
        "neuron_rel_p95": float(np.percentile(rel_i, 95)),
        "scalar_abs": float(abs_tot),
        "scalar_rel": float(rel_tot),
    }


def relu2_functional_phi(
    wu: np.ndarray,
    wd: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """First-order Adam functional step rate `Phi_i = 2/||wu_i|| + 1/||wd_i||` along a ReLU^2 cubic orbit.

    Minimized globally along `(s_i wu_i, s_i^-2 wd_i)` at `equal_norm` (`||wu'_i|| == ||wd'_i||`).
    Ratio `phi_before / phi_after` gives the exact Adam LR multiplier that preserves functional step speed.
    """
    wu64 = np.asarray(wu, dtype=np.float64)
    wd64 = np.asarray(wd, dtype=np.float64)
    nu = np.maximum(np.linalg.norm(wu64, axis=1), float(eps))
    nd = np.maximum(np.linalg.norm(wd64, axis=0), float(eps))
    phi_i = 2.0 / nu + 1.0 / nd
    return {
        "phi_median": float(np.median(phi_i)),
        "phi_mean": float(np.mean(phi_i)),
        "phi_p90": float(np.percentile(phi_i, 90)),
    }


def swiglu_gauge_invariant_gnorm(
    w_up: np.ndarray,
    w_down: np.ndarray,
    g_up: np.ndarray,
    g_down: np.ndarray,
) -> dict[str, float]:
    """Exact per-neuron GL(1)^{d_ff} invariant gradient norm for quadratic SwiGLU `(s_i w_up[i], w_down[:,i]/s_i)`."""
    return relu2_gauge_invariant_gnorm(w_up, w_down, g_up, g_down)


def swiglu_noether_residual(
    w_up: np.ndarray,
    w_down: np.ndarray,
    g_up: np.ndarray,
    g_down: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Exact per-neuron & scalar Noether/Euler symmetry residual `<w_up[i], g_up[i]> - <w_down[:,i], g_down[:,i]> = 0`.

    Along every quadratic SwiGLU gauge orbit `s_i -> (s_i w_up[i], s_i^-1 w_down[:,i])` (with `w_gate` fixed),
    `dL/ds_i|_{s_i=1} = <w_up[i], g_up[i]> - <w_down[:,i], g_down[:,i]>` vanishes identically.
    Non-zero residuals expose FP8/BF16 quantization drift, clamping, or broken homogeneity.
    """
    wu64 = np.asarray(w_up, dtype=np.float64)
    wd64 = np.asarray(w_down, dtype=np.float64)
    gu64 = np.asarray(g_up, dtype=np.float64)
    gd64 = np.asarray(g_down, dtype=np.float64)

    a_i = np.sum(wu64 * gu64, axis=1)
    b_i = np.sum(wd64 * gd64, axis=0)
    abs_i = np.abs(a_i - b_i)
    rel_i = abs_i / (np.abs(a_i) + np.abs(b_i) + float(eps))

    a_tot = float(np.sum(a_i))
    b_tot = float(np.sum(b_i))
    abs_tot = abs(a_tot - b_tot)
    rel_tot = abs_tot / (abs(a_tot) + abs(b_tot) + float(eps))
    return {
        "neuron_abs_mean": float(np.mean(abs_i)),
        "neuron_abs_max": float(np.max(abs_i)),
        "neuron_rel_mean": float(np.mean(rel_i)),
        "neuron_rel_p95": float(np.percentile(rel_i, 95)),
        "scalar_abs": float(abs_tot),
        "scalar_rel": float(rel_tot),
    }
