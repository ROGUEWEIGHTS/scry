# Depends on: __future__, math, unittest, numpy, scry.loop_trajectory.
# Provides: Pure-CPU unit tests certifying O(D) orthogonal gauge invariance, exact straight/oscillating/circular/frozen trajectory efficiency limits, geodesic spherical invariance, SO(2) w_chan Slow/Fast partitioning, and Spearman rank correlation.
"""Unit tests for scry.loop_trajectory (pure CPU, FP64)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry.loop_trajectory import (
    analyze_late_drift_coherence,
    classify_trajectory_behavior,
    compute_channel_split_trajectory,
    compute_trajectory_geometry,
    partition_so2_channels_from_w_chan,
    spearman_corr,
)


class TestLoopTrajectory(unittest.TestCase):
    def test_exact_canonical_regimes(self) -> None:
        d = 16
        k = 8
        # 1. Straight line progression: eta == 1.0, align == +1.0
        e0 = np.zeros(d, dtype=np.float64)
        e0[0] = 1.0
        e1 = np.zeros(d, dtype=np.float64)
        e1[1] = 1.0
        straight = np.stack([e0 + 0.5 * t * e1 for t in range(k + 1)], axis=0)
        # 2. Pure back-and-forth oscillation: eta == 0.0 (even K), align == -1.0
        osc = np.stack([e0 + (0.4 if t % 2 == 1 else 0.0) * e1 for t in range(k + 1)], axis=0)
        # 3. Closed circle on sphere: D == 0, eta == 0, ang_disp == 0, ang_travel == 2*pi
        angles = np.linspace(0.0, 2.0 * math.pi, k + 1)
        circle = np.stack([math.cos(a) * e0 + math.sin(a) * e1 for a in angles], axis=0)
        # 4. Frozen state: travel == 0
        frozen = np.stack([e0.copy() for _ in range(k + 1)], axis=0)

        batch = np.stack([straight, osc, circle, frozen], axis=1)  # (K+1, 4, D)
        res = compute_trajectory_geometry(batch)
        pt = res["per_token"]

        self.assertAlmostEqual(float(pt["efficiency_eta"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(pt["step_align_weighted"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(pt["efficiency_eta"][1]), 0.0, places=6)
        self.assertAlmostEqual(float(pt["step_align_weighted"][1]), -1.0, places=6)
        self.assertAlmostEqual(float(pt["oscillation_frac"][1]), 1.0, places=6)
        self.assertAlmostEqual(float(pt["efficiency_eta"][2]), 0.0, places=6)
        self.assertAlmostEqual(float(pt["ang_travel_rad"][2]), 2.0 * math.pi, places=5)
        self.assertAlmostEqual(float(pt["ang_disp_rad"][2]), 0.0, places=5)
        self.assertAlmostEqual(float(pt["rel_travel"][3]), 0.0, places=6)

        cls = classify_trajectory_behavior(pt)
        self.assertEqual(cls["labels"], ["directional", "oscillating", "wandering", "frozen"])

    def test_orthogonal_gauge_invariance(self) -> None:
        rng = np.random.default_rng(42)
        states = rng.standard_normal((10, 6, 32))
        q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
        rot_states = states @ q.T

        r1 = compute_trajectory_geometry(states, start=2, end=9)
        r2 = compute_trajectory_geometry(rot_states, start=2, end=9)
        for key in (
            "travel_L",
            "disp_D",
            "rel_travel",
            "rel_disp",
            "efficiency_eta",
            "ang_travel_rad",
            "ang_disp_rad",
            "ang_efficiency",
            "step_align_mean",
            "step_align_weighted",
            "turning_angle_rad",
            "step_decay_ratio",
        ):
            np.testing.assert_allclose(r1["per_token"][key], r2["per_token"][key], atol=1e-10, rtol=1e-10)

    def test_so2_w_chan_partition_and_channel_split(self) -> None:
        d = 64
        g_max = 0.92
        t = np.linspace(0.0, 1.0, d, dtype=np.float64)
        taus = np.exp(math.log(16.0) * (1.0 - t) + math.log(1.2) * t)
        rho = np.power(2.0, -1.0 / taus)
        sig = np.arccos(rho) / (0.5 * math.pi * g_max)
        w_chan = np.log(sig / (1.0 - sig))

        part = partition_so2_channels_from_w_chan(w_chan, g_max=g_max)
        self.assertAlmostEqual(part["summary"]["tau_max"], 16.0, places=3)
        self.assertAlmostEqual(part["summary"]["tau_min"], 1.2, places=3)
        self.assertAlmostEqual(part["summary"]["slow_half_block0_overlap"], 1.0, places=6)

        # Construct states where slow half progresses straight while fast half oscillates
        k = 8
        states = np.zeros((k + 1, 3, d), dtype=np.float64)
        states[:, :, 0] = 1.0
        states[:, :, 32] = 1.0
        for step in range(k + 1):
            states[step, :, 1] = 0.2 * step
            states[step, :, 33] = 0.5 if step % 2 == 1 else 0.0
        split = compute_channel_split_trajectory(states, w_chan=w_chan, g_max=g_max)
        self.assertAlmostEqual(split["slow_half"]["summary"]["efficiency_eta"]["mean"], 1.0, places=5)
        self.assertAlmostEqual(split["fast_half"]["summary"]["efficiency_eta"]["mean"], 0.0, places=5)
        self.assertAlmostEqual(split["slow_vs_fast_contrast"]["slow_minus_fast_eta"]["mean"], 1.0, places=5)

    def test_spearman_corr_ties_and_monotone(self) -> None:
        x = np.array([1.0, 2.0, 2.0, 4.0, 5.0])
        y = np.array([10.0, 20.0, 20.0, 40.0, 50.0])
        self.assertAlmostEqual(spearman_corr(x, y), 1.0, places=6)
        self.assertAlmostEqual(spearman_corr(x, -y), -1.0, places=6)

    def test_late_drift_coherence_common_vs_orthogonal(self) -> None:
        d = 16
        # All 4 tokens drift along identical direction e0 -> common_mode_energy_share == 1.0
        st_cm = np.zeros((9, 4, d), dtype=np.float64)
        for k in range(9):
            st_cm[k, :, 0] = 0.2 * k
        r_cm = analyze_late_drift_coherence(st_cm, k_split=4)
        self.assertAlmostEqual(r_cm["common_mode_energy_share"], 1.0, places=6)
        self.assertAlmostEqual(r_cm["continuation_cos"]["mean"], 1.0, places=6)

        # 4 tokens drift along mutually orthogonal directions -> common_mode_energy_share == 1/4 = 0.25
        st_orth = np.zeros((9, 4, d), dtype=np.float64)
        for i in range(4):
            for k in range(9):
                st_orth[k, i, i] = 0.2 * k
        r_orth = analyze_late_drift_coherence(st_orth, k_split=4)
        self.assertAlmostEqual(r_orth["common_mode_energy_share"], 0.25, places=6)


if __name__ == "__main__":
    unittest.main()
