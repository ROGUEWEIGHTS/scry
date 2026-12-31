# Depends on: __future__, unittest, numpy, scry.deletion_geometry.
# Provides: Pure-CPU unit tests for `scry.deletion_geometry` verifying exact S_ij rollback identity, Stein's Lemma Monte-Carlo & gauge invariance, Eq. 8 noise-share mathematics, magnitude-bin matching, trajectory forensics, and sparse deletion spectrum.
"""Unit tests for `scry.deletion_geometry`."""

from __future__ import annotations

import unittest

import numpy as np

from scry import deletion_geometry as dg


class TestDeletionGeometry(unittest.TestCase):
    def test_differential_rollback_scores_exact_identity(self) -> None:
        rng = np.random.default_rng(1)
        wa = rng.standard_normal((32, 24))
        wb = wa + 0.5 * rng.standard_normal((32, 24))
        scores, stats = dg.differential_rollback_scores(wa, wb)
        mask = dg.select_topk_delete_mask(scores, 40, positive_only=True)
        wb_del = np.where(mask, 0.0, wb)
        actual_reduction = float(np.sum((wb - wa) ** 2) - np.sum((wb_del - wa) ** 2))
        predicted_reduction = float(np.sum(scores[mask]))
        self.assertAlmostEqual(actual_reduction, predicted_reduction, places=10)
        self.assertGreater(stats["pos_frac"], 0.0)

        audit = dg.rollback_budget_audit(wa, wb, 40, n_mag_bins=8, seed=3)
        self.assertGreater(
            audit["methods"]["static_rollback_S"]["recovered_frac"],
            audit["methods"]["ctrl_random"]["recovered_frac"],
        )
        self.assertGreater(
            audit["methods"]["static_rollback_S"]["recovered_frac"],
            audit["methods"]["ctrl_mag_matched"]["recovered_frac"],
        )

    def test_stein_inhibition_matches_monte_carlo_and_is_gauge_invariant(self) -> None:
        rng = np.random.default_rng(17)
        d, f = 12, 20
        wg = 0.25 * rng.standard_normal((f, d))
        wu = 0.25 * rng.standard_normal((f, d))
        wd = 0.25 * rng.standard_normal((d, f))
        t = rng.standard_normal((d,))
        # Non-trivial SPD covariance Sigma = A A^T
        a_mat = 0.3 * rng.standard_normal((d, d)) + np.eye(d)
        cov = a_mat @ a_mat.T

        scores, stats = dg.swiglu_stein_inhibition_scores(wg, wu, wd, t, cov=cov)

        # 1. Exact SwiGLU scale-gauge invariance: (u_r, w_down_r) -> (s_r u_r, w_down_r / s_r)
        scales = rng.uniform(0.2, 4.0, size=f)
        scores_g, _ = dg.swiglu_stein_inhibition_scores(wg, wu * scales[:, None], wd / scales[None, :], t, cov=cov)
        np.testing.assert_allclose(scores, scores_g, atol=1e-12, rtol=1e-12)
        # Also invariant when normalize_down=True (Astra P0-13)
        sn1, _ = dg.swiglu_stein_inhibition_scores(wg, wu, wd, t, cov=cov, normalize_down=True)
        sn2, _ = dg.swiglu_stein_inhibition_scores(wg, wu * scales[:, None], wd / scales[None, :], t, cov=cov, normalize_down=True)
        np.testing.assert_allclose(sn1, sn2, atol=1e-12, rtol=1e-12)

        # 2. Exact coordinate sign-flip invariance (with Sigma = I)
        scores_id, _ = dg.swiglu_stein_inhibition_scores(wg, wu, wd, t, cov=None)
        signs = rng.choice([-1.0, 1.0], size=d)
        scores_sf, _ = dg.swiglu_stein_inhibition_scores(wg * signs[None, :], wu * signs[None, :], wd, t, cov=None)
        np.testing.assert_allclose(scores_id, scores_sf, atol=1e-12, rtol=1e-12)

        # 3. Exact Stein's Lemma Monte-Carlo verification on full output and single-weight deletion
        z = rng.standard_normal((60000, d))
        x = z @ a_mat.T
        gx = x @ wg.T
        silu_gx = gx / (1.0 + np.exp(-gx))
        out = (silu_gx * (x @ wu.T)) @ wd.T
        mc_mean = float(np.mean(out @ t))
        self.assertAlmostEqual(mc_mean, stats["expected_total_write"], delta=0.05)

        # Zero the top-10 positive entries and verify Monte-Carlo shift matches sum(scores[mask])
        m_top = dg.select_topk_delete_mask(scores, 10, positive_only=True)
        wg_del = np.where(m_top, 0.0, wg)
        gx2 = x @ wg_del.T
        out2 = ((gx2 / (1.0 + np.exp(-gx2))) * (x @ wu.T)) @ wd.T
        mc_drop = float(np.mean((out - out2) @ t))
        exact_drop = float(np.sum(scores[m_top]))
        self.assertAlmostEqual(mc_drop, exact_drop, delta=0.02)

    def test_paper_eq8_init_confound_and_mag_matched_shuffle(self) -> None:
        rng = np.random.default_rng(42)
        imp = np.abs(rng.standard_normal((128, 64)))
        logits, stats = dg.paper_eq8_init_logits(imp, eta=1.0 / 2048.0, mu=0.03, sigma=0.01, seed=7)
        # Analytical Lu et al. Eq. 8 check: q = 0.00183686, keep_share = 0.7345
        self.assertAlmostEqual(stats["theory_deleted_frac"], 0.001837, places=5)
        self.assertAlmostEqual(stats["theory_from_keep_share"], 0.7345, places=3)
        self.assertEqual(stats["n_deleted"], int(np.sum(logits <= 0.0)))

        w = rng.standard_normal((64, 64))
        del_m = dg.select_topk_delete_mask(np.abs(w), 120, positive_only=False)
        shuf_m = dg.mag_matched_shuffle_mask(w, del_m, n_bins=16, seed=9)
        self.assertEqual(int(np.sum(shuf_m)), int(np.sum(del_m)))
        self.assertAlmostEqual(float(np.mean(np.abs(w[shuf_m]))), float(np.mean(np.abs(w[del_m]))), delta=0.15)

    def test_trajectory_forensics_and_sparse_spectrum(self) -> None:
        rng = np.random.default_rng(99)
        m0 = np.zeros((32, 32), dtype=bool)
        m1 = np.zeros((32, 32), dtype=bool)
        m2 = np.zeros((32, 32), dtype=bool)
        m0[0, :10] = True
        m1[0, :4] = True
        m1[1, :6] = True
        m2[1, 2:8] = True
        for_rep = dg.mask_trajectory_forensics(m0, m1, del_final_other_seed=m2)
        self.assertEqual(for_rep["n_retained"], 4)
        self.assertEqual(for_rep["n_restored"], 6)
        self.assertEqual(for_rep["n_newly_deleted"], 6)
        self.assertGreater(for_rep["cross_seed_neuron_jaccard"], for_rep["cross_seed_coord_jaccard"])

        w = rng.standard_normal((32, 32))
        spec = dg.sparse_deletion_spectrum(w, m1, n_mag_bins=4, seed=5)
        self.assertEqual(spec["n_deleted"], 10)
        self.assertGreater(spec["ctrl_uniform_random"]["stable_rank"], spec["target_mask"]["stable_rank"])
        # P0-12: empty arrays produce finite 0.0 stats (not NaN)
        _, empty_st = dg.differential_rollback_scores(np.zeros((0, 4)), np.zeros((0, 4)))
        self.assertEqual(empty_st["pos_frac"], 0.0)


if __name__ == "__main__":
    unittest.main()
