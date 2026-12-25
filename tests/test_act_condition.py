# Depends on: unittest, sys, pathlib, numpy, act_condition.py, swiglu_tensor.py.
# Provides: pure-CPU invariance and sparse-rank breaking unit tests for activation-conditioned 3D MLP geometry.
import sys
import unittest
from pathlib import Path
import numpy as np


from scry.act_condition import (  # noqa: E402
    conditioned_mlp_gauge,
    conditioned_swiglu_sdw,
    cov_sqrt_factor,
    select_targets_by_gini,
    select_targets_global,
)
from scry.swiglu_tensor import entropic_scaling_f_theta, project_swiglu_core  # noqa: E402


class TestActCondition(unittest.TestCase):
    def test_orthogonal_residual_invariance(self):
        rng = np.random.default_rng(11)
        d, d_ff = 32, 64
        wg = rng.standard_normal((d_ff, d))
        wu = rng.standard_normal((d_ff, d))
        wd = rng.standard_normal((d, d_ff))
        a = rng.uniform(0.1, 2.0, size=d_ff)
        xs = rng.standard_normal((128, d))
        cov = (xs.T @ xs) / len(xs)
        sx = cov_sqrt_factor(cov, rank=24)

        q_in, _ = np.linalg.qr(rng.standard_normal((d, d)))
        q_out, _ = np.linalg.qr(rng.standard_normal((d, d)))
        s1, _ = conditioned_mlp_gauge(wg, wu, wd, gate_rms=a, cov_sqrt=sx, inv_rms_post=0.7)
        s2, _ = conditioned_mlp_gauge(
            wg @ q_in.T, wu @ q_in.T, q_out @ wd,
            gate_rms=a, cov_sqrt=q_in @ sx, inv_rms_post=0.7,
        )
        np.testing.assert_allclose(s1, s2, rtol=1e-10, atol=1e-10)

    def test_gate_sparsity_breaks_sdw_semistable_ceiling(self):
        rng = np.random.default_rng(23)
        d, d_ff, r = 48, 256, 24
        wg = rng.standard_normal((d_ff, d)) / np.sqrt(d)
        wu = rng.standard_normal((d_ff, d)) / np.sqrt(d)
        wd = rng.standard_normal((d, d_ff)) / np.sqrt(d)
        # Static dense core hits generic SL-semistable ceiling 24/24.
        static_core = project_swiglu_core(wg, wu, wd, core_rank=r)["core"]
        static_sdw = entropic_scaling_f_theta(static_core, rel_eig_floor=1e-3)
        self.assertGreater(static_sdw["f_theta"], 23.5)

        # Activate only 6 neurons strongly; gate-weighted 3-tensor must break the ceiling down near <= 6!
        gate_rms = np.full(d_ff, 1e-4, dtype=np.float64)
        gate_rms[:6] = 2.0
        sx = np.eye(d, dtype=np.float64)
        cond_sdw = conditioned_swiglu_sdw(
            wg, wu, wd, gate_rms=gate_rms, cov_sqrt=sx, core_rank=r, rel_eig_floor=1e-3
        )
        self.assertLessEqual(cond_sdw["f_theta"], 6.1)
        self.assertLessEqual(max(cond_sdw["mode_num_ranks"]), 6)

    def test_selectors_deterministic(self):
        s0 = np.array([1.0, 1.0, 1.0, 1.0])
        s1 = np.array([10.0, 0.1, 0.1, 0.1])
        t_g, layers = select_targets_by_gini([s0, s1], k_per_layer=2, top_layers=1)
        self.assertEqual(layers, [1])
        self.assertEqual(t_g[1], [0, 1])
        t_all = select_targets_global([s0, s1], global_k=2)
        self.assertEqual(t_all[1], [0])
        self.assertEqual(t_all[0], [0])


if __name__ == "__main__":
    unittest.main()
