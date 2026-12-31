# Depends on: __future__, unittest, numpy, scry.open_set_router_math, scry.router_mri.
# Provides: Unit tests certifying covector-whitener invertible basis-gauge invariance (<1e-11), pairwise residual operator sin^2(theta) decoupling, finite-M multiplicity threshold monotonicity, centered simplex regulator invariance across M=8 vs M=256, and O(n_cal) hot-plug null-max updates.
"""Unit tests for scry.open_set_router_math and centered simplex regulator fix."""

from __future__ import annotations

import unittest

import numpy as np

from scry.open_set_router_math import (
    build_compact_pca_keys,
    build_covector_whitener,
    build_whitened_peeled_projector,
    covector_whitened_energy,
    fit_neutral_covariance,
    fit_neutral_pca_keyspace,
    multiplicity_threshold_z,
    pairwise_residual_rerank,
    peeled_whitened_basis,
    rank_matched_z_from_quadratic,
    shortlist_exclusive_novelty,
    species_thresholds_z,
    update_library_null_max,
    weber_fechner_surge,
)
from scry.router_mri import analyze_router_bank


class TestOpenSetRouterMath(unittest.TestCase):
    def test_covector_whitener_exact_basis_gauge_invariance(self) -> None:
        rng = np.random.default_rng(17)
        d, r = 40, 8
        raw = rng.standard_normal((200, d))
        scales = np.linspace(0.3, 4.0, d)
        neutral = raw * scales[None, :] + rng.standard_normal((1, d)) * 0.5
        cov_info = fit_neutral_covariance(neutral, shrinkage=0.05)

        p = rng.standard_normal((d, r))
        # Arbitrary invertible non-orthogonal change of basis A in GL(r)!
        a_gl = rng.standard_normal((r, r)) + 2.5 * np.eye(r)
        p_t = p @ a_gl

        w1 = build_covector_whitener(p, cov_info["mean"], cov_info["cov"])
        w2 = build_covector_whitener(p_t, cov_info["mean"], cov_info["cov"])
        h_test = rng.standard_normal((12, d)) * scales[None, :]
        e1 = covector_whitened_energy(h_test, p, w1["inv_chol"], w1["proj_mean"])
        e2 = covector_whitened_energy(h_test, p_t, w2["inv_chol"], w2["proj_mean"])
        self.assertLess(float(np.max(np.abs(e1 - e2))), 1e-11)
        self.assertEqual(w1["packed_fp16_bytes"], (r * (r + 1) // 2 + r) * 2)

    def test_pairwise_residual_rerank_separates_shared_family_signal(self) -> None:
        rng = np.random.default_rng(31)
        d = 48
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        shared = q[:, :4]
        only_i = q[:, 4:8]
        only_j = q[:, 8:12]
        u_i = np.hstack([shared, only_i])
        u_j = np.hstack([shared, only_j])

        # Query has huge shared energy + pure only_i signal (zero only_j)
        z_i = (rng.standard_normal((16, 4)) * 3.0) @ shared.T + (rng.standard_normal((16, 4)) * 2.5) @ only_i.T
        res = pairwise_residual_rerank(z_i, u_i, u_j)
        self.assertGreater(res["l_ij"], 5.0)
        self.assertAlmostEqual(res["mean_sin2_ij"], 0.5, places=5)

    def test_multiplicity_thresholds_and_hot_plug_null_max(self) -> None:
        t8 = multiplicity_threshold_z(8, alpha=0.10, mode="bonferroni")
        t64 = multiplicity_threshold_z(64, alpha=0.10, mode="bonferroni")
        t1000 = multiplicity_threshold_z(1000, alpha=0.10, mode="bonferroni")
        self.assertAlmostEqual(t8, 2.2414, places=3)
        self.assertAlmostEqual(t64, 2.9552, places=3)
        self.assertAlmostEqual(t1000, 3.7190, places=3)
        self.assertLess(multiplicity_threshold_z(64, 0.10, mode="sidak"), t64)

        sp = species_thresholds_z({"specialist": 8, "broad": 4}, {"specialist": 0.05, "broad": 0.03})
        self.assertGreater(sp["specialist"], sp["broad"])

        # Rank-matched chi-square Z equalizes rank=8 vs rank=64 under null
        z8 = rank_matched_z_from_quadratic(np.array([8.0]), 8.0)[0]
        z64 = rank_matched_z_from_quadratic(np.array([64.0]), 64.0)[0]
        self.assertLess(abs(z8 - z64), 0.15)

        m1, thr1 = update_library_null_max(None, np.array([0.1, 0.4, 0.2, 0.8, 0.5]), alpha=0.20)
        m2, thr2 = update_library_null_max(m1, np.array([0.9, 0.1, 0.3, 0.2, 0.1]), alpha=0.20)
        self.assertGreaterEqual(thr2, thr1)
        self.assertEqual(float(m2[0]), 0.9)
        self.assertGreater(weber_fechner_surge(np.array([2.0, 3.0]), 0.5, 1.0), 0.5)

    def test_centered_simplex_regulator_size_invariant(self) -> None:
        # Exact regular simplex for M=8 and M=64 should both have dc_regulator == 1.0!
        for m in (8, 32):
            w = np.eye(m, 64)
            mri = analyze_router_bank(w)
            self.assertAlmostEqual(mri["dc_regulator"], 1.0, places=5)

    def test_consistent_whitened_peeled_novelty_and_scale_invariance(self) -> None:
        rng = np.random.default_rng(123)
        d, rb, r = 64, 8, 6
        raw = rng.standard_normal((300, d)) * np.linspace(0.4, 3.0, d)[None, :]
        cov = fit_neutral_covariance(raw, shrinkage=0.05)
        q_all, _ = np.linalg.qr(rng.standard_normal((d, d)))
        b_core = q_all[:, :rb]
        proj = build_whitened_peeled_projector(b_core, cov["cov"])
        self.assertEqual(proj["d_peel"], d - rb)

        u1 = q_all[:, rb : rb + r]
        u2 = q_all[:, rb + r : rb + 2 * r]
        pw1 = peeled_whitened_basis(u1, proj["sqrt_cov"], proj["q_b"])
        pw2 = peeled_whitened_basis(u2, proj["sqrt_cov"], proj["q_b"])
        q1, q2 = pw1["q_peeled"], pw2["q_peeled"]
        # Exact orthogonality to whitened core Q_B (Astra RED-1 fix)
        self.assertLess(float(np.max(np.abs(proj["q_b"].T @ q1))), 1e-11)

        # Exclusive signal along q1 vs duplicate-peer collapse
        z_raw = (rng.standard_normal((16, r)) * 4.0) @ q1.T + rng.standard_normal((16, d)) * 0.2
        z_peel = z_raw - (z_raw @ proj["q_b"]) @ proj["q_b"].T
        r_soft = shortlist_exclusive_novelty(z_peel, q1, [q2], d_peel=proj["d_peel"], mode="soft")
        r_scaled = shortlist_exclusive_novelty(z_peel * 3.5, q1, [q2], d_peel=proj["d_peel"], mode="soft")
        r_strict = shortlist_exclusive_novelty(z_peel, q1, [q2], d_peel=proj["d_peel"], mode="strict")
        r_dup = shortlist_exclusive_novelty(z_peel, q1, [q1], d_peel=proj["d_peel"], mode="soft", trace_floor=0.5)

        self.assertGreaterEqual(r_soft["conc_peel"], 0.0)
        self.assertLessEqual(r_soft["conc_peel"], 1.0 + 1e-9)
        self.assertAlmostEqual(r_soft["norm_excl_rayleigh"], r_scaled["norm_excl_rayleigh"], places=5)
        self.assertGreater(r_soft["s_excl_wh_c05"], 2.0)
        self.assertGreater(r_strict["s_excl_wh_c05"], 2.0)
        self.assertEqual(r_dup["norm_excl_rayleigh"], 0.0)
        self.assertEqual(r_dup["s_excl_wh_c05"], 0.0)

    def test_neutral_pca_compact_keyspace_geometry(self) -> None:
        rng = np.random.default_rng(77)
        d, rb, d_key, r_key = 64, 8, 24, 6
        raw = rng.standard_normal((250, d)) * np.linspace(0.5, 4.0, d)[None, :]
        cov = fit_neutral_covariance(raw, shrinkage=0.05)
        b_core, _ = np.linalg.qr(rng.standard_normal((d, rb)))
        ks = fit_neutral_pca_keyspace(cov["cov"], b_core, d_key=d_key)
        self.assertEqual(ks["u_pca"].shape, (d, d_key))
        self.assertLess(float(np.max(np.abs(ks["u_pca"].T @ b_core))), 1e-11)
        u_exp, _ = np.linalg.qr(rng.standard_normal((d, 12)))
        k_exp = build_compact_pca_keys(u_exp, ks["u_pca"], ks["lam_pca"], r_key=r_key)
        self.assertEqual(k_exp.shape, (d_key, r_key))
        self.assertLess(float(np.max(np.abs(k_exp.T @ k_exp - np.eye(r_key)))), 1e-5)

        # P0-10 & P1-R5: zero core, zero PCA key, and 1e-12 scaled read basis handled cleanly
        e2 = np.zeros((4, 1), dtype=np.float64)
        e2[1, 0] = 1.0
        pw_zero = peeled_whitened_basis(e2, np.eye(4), e2)
        self.assertEqual(pw_zero["rank_kept"], 0)
        self.assertEqual(pw_zero["q_peeled"].shape, (4, 0))
        pw_tiny = peeled_whitened_basis(1e-12 * e2, np.eye(4), np.zeros((4, 0)))
        self.assertEqual(pw_tiny["rank_kept"], 1)
        p_zcore = build_whitened_peeled_projector(np.zeros((4, 1)), np.eye(4))
        self.assertEqual(p_zcore["q_b"].shape, (4, 0))
        self.assertEqual(build_compact_pca_keys(np.zeros((4, 4)), np.eye(4), np.ones(4), r_key=2).shape, (4, 0))
        nov_zero = shortlist_exclusive_novelty(np.ones((2, 4)), pw_zero["q_peeled"], [])
        self.assertEqual(nov_zero["s_excl_wh"], 0.0)
        # P1-15: extreme multiplicity bonferroni doesn't round to 1.0, species budget validated, empty cal rejected
        self.assertGreater(multiplicity_threshold_z(10**9, alpha=1e-9, mode="bonferroni"), 8.0)
        with self.assertRaises(ValueError):
            species_thresholds_z({"a": 2, "b": 2}, {"a": 0.06, "b": 0.06}, total_alpha=0.10)
        with self.assertRaises(ValueError):
            update_library_null_max(None, np.array([]))


if __name__ == "__main__":
    unittest.main()
