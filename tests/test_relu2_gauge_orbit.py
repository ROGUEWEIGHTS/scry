# Depends on: __future__, math, unittest, numpy, scry.relu2_gauge_orbit.
# Provides: Pure-CPU FP64 unit tests certifying exact per-neuron GL(1)^{d_ff} invariance of ReLU^2 outputs, gauge-invariant gradient norm G_inv_neuron, Noether/Euler symmetry residual (0 on exact ReLU^2 vs >0 under activation clamping), all 4 gauge targets (equal_norm, min_energy 1/sqrt(2), equal_rel_update, min_grad_energy), and contravariant Adam moment transforms.
"""Unit tests for scry.relu2_gauge_orbit (cubic ReLU^2 per-neuron gauge invariants & Noether residuals)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry.relu2_gauge_orbit import (
    apply_relu2_gauge_np,
    relu2_functional_phi,
    relu2_gauge_invariant_gnorm,
    relu2_gauge_scales,
    relu2_noether_residual,
    swiglu_gauge_invariant_gnorm,
    swiglu_noether_residual,
)


def _relu2_forward_and_grads(
    x: np.ndarray, wu: np.ndarray, wd: np.ndarray, y_tgt: np.ndarray, *, act_clamp: float | None = None
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Exact FP64 forward + backward for `y = (ReLU(x @ wu.T)^2) @ wd.T` with MSE loss."""
    z = x @ wu.T
    u = np.maximum(z, 0.0)
    if act_clamp is not None:
        u = np.minimum(u, float(act_clamp))
    a = u * u
    y = a @ wd.T
    diff = y - y_tgt
    loss = 0.5 * float(np.mean(diff * diff))
    dy = diff / float(diff.size)
    gd = dy.T @ a  # [D, I]
    da = dy @ wd   # [N, I]
    du = 2.0 * u * da
    if act_clamp is not None:
        du = np.where((z > 0.0) & (z < float(act_clamp)), du, 0.0)
    else:
        du = np.where(z > 0.0, du, 0.0)
    gu = du.T @ x  # [I, D]
    return y, loss, gu, gd


class TestReLU2GaugeOrbit(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2026)
        self.x = rng.normal(0.0, 1.0, (12, 32))
        self.y_tgt = rng.normal(0.0, 1.0, (12, 32))
        self.wu = rng.normal(0.0, 0.5, (24, 32))
        self.wd = rng.normal(0.0, 0.05, (32, 24))  # 10x imbalanced

    def test_exact_function_and_g_inv_neuron_invariance(self) -> None:
        y0, loss0, gu0, gd0 = _relu2_forward_and_grads(self.x, self.wu, self.wd, self.y_tgt)
        g0 = relu2_gauge_invariant_gnorm(self.wu, self.wd, gu0, gd0)

        rng = np.random.default_rng(99)
        s = rng.uniform(0.15, 4.5, size=(self.wu.shape[0],))
        tr = apply_relu2_gauge_np(self.wu, self.wd, s, gu=gu0, gd=gd0)
        y1, loss1, gu1, gd1 = _relu2_forward_and_grads(self.x, tr["wu"], tr["wd"], self.y_tgt)
        g1 = relu2_gauge_invariant_gnorm(tr["wu"], tr["wd"], gu1, gd1)

        self.assertLess(float(np.max(np.abs(y1 - y0))), 1e-12)
        self.assertLess(abs(loss1 - loss0), 1e-13)
        self.assertLess(float(np.max(np.abs(gu1 - tr["gu"]))), 1e-12)
        self.assertLess(float(np.max(np.abs(gd1 - tr["gd"]))), 1e-12)
        self.assertLess(abs(g1["g_inv_neuron"] - g0["g_inv_neuron"]), 1e-12)
        # Ordinary Euclidean gnorm DOES change under non-trivial per-neuron gauge!
        self.assertGreater(abs(g1["g_euclid"] - g0["g_euclid"]), 1e-4)

    def test_noether_residual_zero_unclamped_and_detects_clamp(self) -> None:
        _, _, gu, gd = _relu2_forward_and_grads(self.x, self.wu, self.wd, self.y_tgt, act_clamp=None)
        res_clean = relu2_noether_residual(self.wu, self.wd, gu, gd)
        self.assertLess(res_clean["neuron_abs_max"], 1e-13)
        self.assertLess(res_clean["scalar_rel"], 1e-12)

        # Clamping ReLU at 0.4 breaks degree-2 homogeneity -> Noether residual lights up!
        _, _, gu_c, gd_c = _relu2_forward_and_grads(self.x, self.wu, self.wd, self.y_tgt, act_clamp=0.4)
        res_clamp = relu2_noether_residual(self.wu, self.wd, gu_c, gd_c)
        self.assertGreater(res_clamp["scalar_rel"], 0.05)
        self.assertGreater(res_clamp["neuron_rel_mean"], 0.05)

    def test_all_four_gauge_targets_exact(self) -> None:
        _, _, gu, gd = _relu2_forward_and_grads(self.x, self.wu, self.wd, self.y_tgt)

        # 1. equal_norm: ||wd'|| / ||wu'|| == 1.0
        s_eq = relu2_gauge_scales(self.wu, self.wd, target="equal_norm")
        t_eq = apply_relu2_gauge_np(self.wu, self.wd, s_eq)
        r_eq = np.linalg.norm(t_eq["wd"], axis=0) / np.linalg.norm(t_eq["wu"], axis=1)
        self.assertLess(float(np.max(np.abs(r_eq - 1.0))), 1e-12)

        # 2. min_energy: ||wd'|| / ||wu'|| == 1 / sqrt(2) and beats equal_norm on ||wu||^2 + ||wd||^2!
        s_me = relu2_gauge_scales(self.wu, self.wd, target="min_energy")
        t_me = apply_relu2_gauge_np(self.wu, self.wd, s_me)
        r_me = np.linalg.norm(t_me["wd"], axis=0) / np.linalg.norm(t_me["wu"], axis=1)
        self.assertLess(float(np.max(np.abs(r_me - (1.0 / math.sqrt(2.0))))), 1e-12)
        e_me = float(np.sum(t_me["wu"] ** 2) + np.sum(t_me["wd"] ** 2))
        e_eq = float(np.sum(t_eq["wu"] ** 2) + np.sum(t_eq["wd"] ** 2))
        self.assertLess(e_me, e_eq)

        # 3. equal_rel_update: ||du_i||/||wu'_i|| == ||dd_i||/||wd'_i||
        rng = np.random.default_rng(7)
        du = rng.normal(0.0, 1e-3, self.wu.shape)
        dd = rng.normal(0.0, 3e-3, self.wd.shape)
        s_ru = relu2_gauge_scales(self.wu, self.wd, target="equal_rel_update", du=du, dd=dd)
        t_ru = apply_relu2_gauge_np(self.wu, self.wd, s_ru)
        rel_u = np.linalg.norm(du, axis=1) / np.linalg.norm(t_ru["wu"], axis=1)
        rel_d = np.linalg.norm(dd, axis=0) / np.linalg.norm(t_ru["wd"], axis=0)
        self.assertLess(float(np.max(np.abs(rel_u - rel_d) / (rel_u + 1e-12))), 1e-12)

        # 4. min_grad_energy: ||gu'_i|| / ||gd'_i|| == sqrt(2)
        s_mg = relu2_gauge_scales(self.wu, self.wd, target="min_grad_energy", gu=gu, gd=gd)
        t_mg = apply_relu2_gauge_np(self.wu, self.wd, s_mg, gu=gu, gd=gd)
        ngu = np.linalg.norm(t_mg["gu"], axis=1)
        ngd = np.linalg.norm(t_mg["gd"], axis=0)
        active = (ngu > 1e-8) & (ngd > 1e-8)
        self.assertLess(float(np.max(np.abs(ngu[active] / ngd[active] - math.sqrt(2.0)))), 1e-10)

    def test_contravariant_adam_moment_transform_preserves_ratio(self) -> None:
        _, _, gu, gd = _relu2_forward_and_grads(self.x, self.wu, self.wd, self.y_tgt)
        m_u, v_u = 0.9 * gu, 0.99 * (gu * gu)
        m_d, v_d = 0.9 * gd, 0.99 * (gd * gd)
        s = relu2_gauge_scales(self.wu, self.wd, target="min_energy")
        tr = apply_relu2_gauge_np(self.wu, self.wd, s, gu=gu, gd=gd, m_u=m_u, v_u=v_u, m_d=m_d, v_d=v_d)
        # Exact scale-invariance of m / sqrt(v) on active entries (modulo Adam eps):
        act_u = v_u > 1e-12
        act_d = v_d > 1e-12
        step_u0 = m_u[act_u] / np.sqrt(v_u[act_u])
        step_u1 = tr["m_u"][act_u] / np.sqrt(tr["v_u"][act_u])
        step_d0 = m_d[act_d] / np.sqrt(v_d[act_d])
        step_d1 = tr["m_d"][act_d] / np.sqrt(tr["v_d"][act_d])
        self.assertLess(float(np.max(np.abs(step_u1 - step_u0))), 1e-13)
        self.assertLess(float(np.max(np.abs(step_d1 - step_d0))), 1e-13)

    def test_functional_phi_minimized_at_equal_norm(self) -> None:
        phi_raw = relu2_functional_phi(self.wu, self.wd)["phi_median"]
        s_eq = relu2_gauge_scales(self.wu, self.wd, target="equal_norm")
        t_eq = apply_relu2_gauge_np(self.wu, self.wd, s_eq)
        phi_eq = relu2_functional_phi(t_eq["wu"], t_eq["wd"])["phi_median"]
        s_me = relu2_gauge_scales(self.wu, self.wd, target="min_energy")
        t_me = apply_relu2_gauge_np(self.wu, self.wd, s_me)
        phi_me = relu2_functional_phi(t_me["wu"], t_me["wd"])["phi_median"]
        self.assertLess(phi_eq, phi_raw)
        self.assertLess(phi_eq, phi_me)
        for mult in (0.7, 0.9, 1.1, 1.4):
            t_p = apply_relu2_gauge_np(t_eq["wu"], t_eq["wd"], np.full_like(s_eq, mult))
            self.assertGreater(relu2_functional_phi(t_p["wu"], t_p["wd"])["phi_median"], phi_eq)

    def test_swiglu_ginv_and_noether_residual(self) -> None:
        rng = np.random.default_rng(19)
        d_ff, d_in = self.wu.shape
        d_out = self.wd.shape[0]
        wg = rng.normal(0.0, 0.5, (d_ff, d_in))
        wu = rng.normal(0.0, 0.8, (d_ff, d_in))
        wd = rng.normal(0.0, 0.05, (d_out, d_ff))
        z = self.x @ wg.T
        sig = 1.0 / (1.0 + np.exp(-z))
        h = (z * sig) * (self.x @ wu.T)
        y = h @ wd.T
        dy = (y - self.y_tgt) / self.y_tgt.size
        gd = dy.T @ h
        dh = dy @ wd
        gu = (dh * (z * sig)).T @ self.x
        nr0 = swiglu_noether_residual(wu, wd, gu, gd)
        self.assertLess(nr0["neuron_abs_max"], 1e-13)
        self.assertLess(nr0["scalar_rel"], 1e-13)

        s = np.sqrt(np.linalg.norm(wd, axis=0) / np.linalg.norm(wu, axis=1))
        g0 = swiglu_gauge_invariant_gnorm(wu, wd, gu, gd)
        g1 = swiglu_gauge_invariant_gnorm(wu * s[:, None], wd / s[None, :], gu / s[:, None], gd * s[None, :])
        self.assertAlmostEqual(g1["g_inv_neuron"], g0["g_inv_neuron"], places=12)
        self.assertNotAlmostEqual(g1["g_euclid"], g0["g_euclid"], places=2)


if __name__ == "__main__":
    unittest.main()
