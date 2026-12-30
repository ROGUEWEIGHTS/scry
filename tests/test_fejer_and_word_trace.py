# Depends on: __future__, math, unittest, numpy, scry.fejer_resonance, scry.word_trace_mri.
# Provides: Pure-CPU FP64 unit tests certifying Fejér angular resonance discrimination (identity vs period-2 vs period-3 vs nonresonant), v1.4 w_chan conversion, exact GL(D) simultaneous-conjugation invariance of Trace-Gram matrices, Kronecker determinant scaling, and invariant-subspace rank drop detection.
"""Pure-CPU FP64 unit tests for scry.fejer_resonance and scry.word_trace_mri."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry.fejer_resonance import (
    analyze_so2_fejer_resonance,
    analyze_trajectory_phase_resonance,
    angles_from_v14_w_chan,
    fejer_dirichlet_power,
)
from scry.word_trace_mri import (
    analyze_word_trace_algebra,
    trace_gram_matrix,
    verify_conjugation_invariance,
)


class TestFejerResonanceAndWordTraceMRI(unittest.TestCase):
    def test_fejer_distinguishes_identity_period2_and_period3(self) -> None:
        # Exact 0 (identity), pi (period 2), 2pi/3 (period 3), and pi/2 (period 4)
        p_id = [float(fejer_dirichlet_power([p * 0.0], order=12)[0]) for p in (1, 2, 3, 4)]
        p_2 = [float(fejer_dirichlet_power([p * 0.5], order=12)[0]) for p in (1, 2, 3, 4)]
        p_3 = [float(fejer_dirichlet_power([p / 3.0], order=12)[0]) for p in (1, 2, 3, 4)]
        self.assertTrue(all(abs(v - 1.0) < 1e-12 for v in p_id))
        self.assertLess(p_2[0], 1e-12)
        self.assertAlmostEqual(p_2[1], 1.0, places=12)
        self.assertLess(p_3[0], 1e-12)
        self.assertLess(p_3[1], 1e-12)
        self.assertAlmostEqual(p_3[2], 1.0, places=12)

        angles = [0.01, math.pi, 2.0 * math.pi / 3.0, math.pi / 2.0, 0.77]
        rep = analyze_so2_fejer_resonance(angles, order=12)
        rf = rep["regime_fractions"]
        self.assertAlmostEqual(rf["identity_freeze"], 0.2, places=6)
        self.assertAlmostEqual(rf["period2_resonant"], 0.2, places=6)
        self.assertAlmostEqual(rf["period3_resonant"], 0.2, places=6)
        self.assertAlmostEqual(rf["period4_resonant"], 0.2, places=6)
        self.assertAlmostEqual(rf["nonresonant"], 0.2, places=6)

    def test_v14_w_chan_and_trajectory_coherence(self) -> None:
        ang = angles_from_v14_w_chan([-10.0, 0.0, 10.0], g_max=0.92)
        self.assertLess(ang[0], 1e-3)
        self.assertAlmostEqual(float(ang[1]), 0.25 * math.pi * 0.92, places=6)
        self.assertAlmostEqual(float(ang[2]), 0.5 * math.pi * 0.92, places=3)

        # Constant 120-degree step trajectory across 6 steps -> coherence 1.0 and F3 == 1.0
        steps = np.full((6, 4), 2.0 * math.pi / 3.0, dtype=np.float64)
        traj = analyze_trajectory_phase_resonance(steps, order=12)
        self.assertAlmostEqual(traj["mean_circular_coherence"], 1.0, places=12)
        self.assertAlmostEqual(traj["mean_fejer_power"]["F3"], 1.0, places=12)
        self.assertLess(traj["mean_fejer_power"]["F1"], 1e-12)

    def test_trace_gram_gl_conjugation_and_kronecker_det_identity(self) -> None:
        rng = np.random.default_rng(42)
        d = 4
        # Build 16 basis words for exact d^2 Kronecker determinant test
        gens = [rng.normal(0.0, 0.6, (d, d)) for _ in range(4)]
        s_mat = rng.normal(0.0, 1.0, (d, d)) + 2.5 * np.eye(d)
        ver = verify_conjugation_invariance(gens, s_mat, max_len=2, max_words=d * d)
        self.assertLess(ver["conjugation_rel_fro_err"], 1e-13)
        self.assertLess(ver["kronecker_logdet_err"], 1e-10)

        # Simultaneous conjugation preserves numerical rank and top eigenvalues identically
        s_inv = np.linalg.inv(s_mat)
        a0 = analyze_word_trace_algebra(gens[:2], max_len=3)
        a1 = analyze_word_trace_algebra([s_mat @ g @ s_inv for g in gens[:2]], max_len=3)
        self.assertEqual(a0["numerical_rank"], a1["numerical_rank"])
        self.assertAlmostEqual(a0["abs_erank"], a1["abs_erank"], places=4)

    def test_trace_gram_detects_invariant_subspace_collapse(self) -> None:
        # Upper-triangular 2x2 operators preserve span{e_1} -> Trace-Gram determinant vanishes!
        rng = np.random.default_rng(7)
        tri = [np.array([[1.2, 0.7], [0.0, -0.5]]), np.array([[-0.3, 1.4], [0.0, 0.9]])]
        dense = [rng.normal(0.0, 1.0, (2, 2)), rng.normal(0.0, 1.0, (2, 2))]
        rep_tri = analyze_word_trace_algebra(tri, max_len=2)
        rep_dense = analyze_word_trace_algebra(dense, max_len=2)
        self.assertLess(rep_tri["numerical_rank"], 4)
        self.assertEqual(rep_dense["numerical_rank"], 4)
        g_tri = trace_gram_matrix([np.eye(2), tri[0], tri[1], tri[0] @ tri[1]])
        self.assertLess(abs(float(np.linalg.det(g_tri))), 1e-12)


if __name__ == "__main__":
    unittest.main()
