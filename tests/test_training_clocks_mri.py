# Depends on: __future__, math, unittest, numpy, scry.training_clocks_mri.
# Provides: Pure-CPU unit tests verifying Radial Diffusion decomposition, Angular Path Efficiency P_m, Innovation Rank r_innov, and Out-of-Sample Displacement Prediction Skill in `scry.training_clocks_mri`.
"""Unit tests for pure-CPU FP64 Three-Clock Training Trajectory Profiler."""

from __future__ import annotations

import unittest
import numpy as np

from scry.training_clocks_mri import (
    analyze_angular_path_efficiency,
    analyze_displacement_prediction_skill,
    analyze_innovation_rank,
    analyze_radial_diffusion,
)


class TestTrainingClocksMRI(unittest.TestCase):
    def test_radial_diffusion_detects_pythagorean_orthogonal_growth(self) -> None:
        rng = np.random.default_rng(7)
        d = 24
        o_list, v_list = [], []
        o = rng.standard_normal((d, d))
        v = rng.standard_normal((d, d))
        for _ in range(10):
            o_list.append(o.copy())
            v_list.append(v.copy())
            # Orthogonal increment keeps ||W_{t+1}||^2 = ||W_t||^2 + const strictly linear!
            do = rng.standard_normal((d, d))
            do -= (np.sum(do * o) / np.sum(o * o)) * o
            do *= 4.0 / np.linalg.norm(do)
            dv = rng.standard_normal((d, d))
            dv -= (np.sum(dv * v) / np.sum(v * v)) * v
            dv *= 4.0 / np.linalg.norm(dv)
            o, v = o + do, v + dv
        res = analyze_radial_diffusion(o_list, v_list)
        self.assertGreater(res["r2_o_fro2_vs_step"], 0.999)
        self.assertGreater(res["r2_v_fro2_vs_step"], 0.999)
        self.assertGreater(res["r2_o_fro2_vs_cum_d2"], 0.999)

    def test_geodesic_drift_vs_random_walk_efficiency_and_skill(self) -> None:
        rng = np.random.default_rng(13)
        d = 64
        u0 = rng.standard_normal(d); u0 /= np.linalg.norm(u0)
        v_dir = rng.standard_normal(d); v_dir -= np.dot(v_dir, u0) * u0; v_dir /= np.linalg.norm(v_dir)
        # Straight geodesic arc: P_m == 1.0, r_innov ~ 1.0, positive prediction skill!
        straight = [np.cos(0.08 * t) * u0 + np.sin(0.08 * t) * v_dir for t in range(12)]
        pe_s = analyze_angular_path_efficiency(straight)
        ir_s = analyze_innovation_rank(straight)
        sk_s = analyze_displacement_prediction_skill(straight, seed=3)
        self.assertAlmostEqual(pe_s["path_efficiency_Pm"], 1.0, places=4)
        self.assertLess(ir_s["r_innov"], 1.2)
        self.assertGreater(sk_s["ema_skill_mean"], 0.85)
        self.assertGreater(sk_s["ema_excess_over_rand"], 1.5)

        # Isotropic random walk: P_m ~ 1/sqrt(m), high r_innov, skill <= 0
        rw = [u0.copy()]
        for _ in range(11):
            step = rng.standard_normal(d) * 0.05
            nxt = rw[-1] + step
            rw.append(nxt / np.linalg.norm(nxt))
        pe_r = analyze_angular_path_efficiency(rw)
        ir_r = analyze_innovation_rank(rw)
        sk_r = analyze_displacement_prediction_skill(rw, seed=3)
        self.assertLess(pe_r["path_efficiency_Pm"], 0.65)
        self.assertGreater(ir_r["r_innov"], 6.0)
        self.assertLess(sk_r["persistence_skill_mean"], 0.2)


if __name__ == "__main__":
    unittest.main()
