# Depends on: __future__, unittest, numpy, scry.swiglu_regime_mri.
# Provides: Unit, gauge-invariance, and regime-classification tests for `scry.swiglu_regime_mri`.
"""Tests for pure-FP64 SwiGLU du_cos vs gu_cos regime MRI."""

from __future__ import annotations

import unittest

import numpy as np

from scry.swiglu_regime_mri import analyze_swiglu_regime, summarize_swiglu_depth_profile


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return q


class TestSwigluRegimeMri(unittest.TestCase):
    def test_od_perm_and_diagonal_gauge_invariance(self) -> None:
        rng = np.random.default_rng(17)
        d_model, d_ff = 32, 64
        wg = rng.standard_normal((d_ff, d_model)) * 0.2
        wu = rng.standard_normal((d_ff, d_model)) * 0.2
        wd = 0.6 * wu.T + rng.standard_normal((d_model, d_ff)) * 0.15
        r1 = analyze_swiglu_regime(wg, wu, wd)
        self.assertEqual(r1["regime"], "positive_metric_amplifier")
        self.assertGreater(r1["du_cos_mean"], 0.4)
        self.assertLess(abs(r1["gu_cos_mean"]), 0.15)

        rot = _rand_orth(d_model, rng)
        perm = rng.permutation(d_ff)
        alpha = rng.uniform(0.3, 3.0, size=(d_ff,))
        # Simultaneous O(D) rotation, neuron permutation, and positive diagonal scaling (u -> a*u, d -> d/a)
        wg2 = wg[perm] @ rot
        wu2 = (wu[perm] * alpha[:, None]) @ rot
        wd2 = rot.T @ (wd[:, perm] / alpha[None, :])
        r2 = analyze_swiglu_regime(wg2, wu2, wd2)
        for key in (
            "du_cos_mean",
            "du_cos_weighted",
            "du_cos_median",
            "du_pos_frac",
            "gu_cos_mean",
            "gu_cos_weighted",
            "dg_cos_mean",
            "regime",
        ):
            if isinstance(r1[key], str):
                self.assertEqual(r1[key], r2[key])
            else:
                self.assertAlmostEqual(r1[key], r2[key], places=5, msg=f"Gauge drift on {key}")

    def test_regime_separation_and_depth_profile_exit_flip(self) -> None:
        rng = np.random.default_rng(23)
        d_model, d_ff = 24, 64
        # 1. Compiled specialist cartridge: gate aligned with up (gu_cos >> 0)
        wu_c = rng.standard_normal((d_ff, d_model)) * 0.2
        wg_c = 0.9 * wu_c + rng.standard_normal((d_ff, d_model)) * 0.05
        wd_c = rng.standard_normal((d_model, d_ff)) * 0.2
        rc = analyze_swiglu_regime(wg_c, wu_c, wd_c)
        self.assertEqual(rc["regime"], "compiled_cartridge")
        self.assertGreater(rc["gu_cos_mean"], 0.85)

        # 2. Body positive-metric amplifiers (L0, L1) -> Exit inhibitor (L2) with Post-Norm wd/wu ramp
        profs = []
        for idx, (scale_d, sign) in enumerate([(0.5, +1.0), (1.0, +1.0), (2.2, -1.0)]):
            wg = rng.standard_normal((d_ff, d_model)) * 0.2
            wu = rng.standard_normal((d_ff, d_model)) * 0.2
            wd = (sign * 0.6 * wu.T + rng.standard_normal((d_model, d_ff)) * 0.15) * scale_d
            profs.append(analyze_swiglu_regime(wg, wu, wd))
        self.assertEqual(profs[0]["regime"], "positive_metric_amplifier")
        self.assertEqual(profs[2]["regime"], "exit_inhibitor")

        summ = summarize_swiglu_depth_profile(profs)
        self.assertTrue(summ["exit_flip_detected"])
        self.assertGreater(summ["exit_du_drop"], 0.7)
        self.assertEqual(summ["wd_wu_tilt_kind"], "post_norm_ramp")
        self.assertEqual(summ["regime_counts"]["positive_metric_amplifier"], 2)
        self.assertEqual(summ["regime_counts"]["exit_inhibitor"], 1)
        # P1-R3: regime invariant to negative and extreme nonzero diagonal gauges (u -> a*u, d -> d/a)
        eye4 = np.eye(4, dtype=np.float64)
        self.assertEqual(analyze_swiglu_regime(eye4, eye4, eye4)["regime"], "compiled_cartridge")
        self.assertEqual(analyze_swiglu_regime(eye4, -eye4, -eye4)["regime"], "compiled_cartridge")
        self.assertEqual(analyze_swiglu_regime(eye4, 1e-15 * eye4, 1e15 * eye4)["regime"], "compiled_cartridge")


if __name__ == "__main__":
    unittest.main()
