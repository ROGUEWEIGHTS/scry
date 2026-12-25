# Depends on: sys, pathlib, unittest, numpy, conjugacy_math.py, cross_model_conjugacy.py.
# Provides: fast pure-CPU unit tests for shared-U (QK, OV) conjugacy, geometry metrics, Haar nulls, and average-linkage clustering.
"""Pure-CPU unit tests for cross_model_conjugacy.py (< 1s, zero checkpoint I/O)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


from scry.conjugacy_math import _average_linkage_clusters, bilateral_singular_cosine  # noqa: E402
from scry.cross_model_conjugacy import (  # noqa: E402
    align_ov_pair,
    align_simultaneous_pair,
    average_linkage_clusters,
    build_simultaneous_core,
    build_standalone_core,
    compute_stratified_haar_null,
    core_geometry_metrics,
    factor_geometry_metrics,
    haar_orthogonal,
    ov_upper_bound_matrix,
    pack_cores_for_batch,
    pairwise_ov_matrix,
    pairwise_shared_matrices,
    shared_joint_upper_bound_matrix,
    spectrum_matched_haar_core,
    spectrum_matched_haar_simultaneous_core,
)


def _rand_orth_pair(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return a Haar orthogonal matrix and its opposite-determinant reflection (covers both SO(n) and O(n)\\SO(n))."""
    q = haar_orthogonal(n, rng)
    q_flip = q.copy()
    q_flip[:, 0] *= -1.0
    return q, q_flip


class TestCrossModelConjugacy(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(2026)

    def test_factor_vs_core_geometry_metrics(self) -> None:
        a = self.rng.standard_normal((8, 48))
        b = self.rng.standard_normal((8, 48))
        m_fac = factor_geometry_metrics(a, b)
        m_mat = core_geometry_metrics(a.T @ b)
        for key in ("ov_spec_conc", "sym_frac", "skew_frac", "ov_sign_strength", "rel_nonnormality"):
            self.assertAlmostEqual(m_fac[key], m_mat[key], places=10, msg=key)
        self.assertAlmostEqual(m_fac["sym_frac"] + m_fac["skew_frac"], 1.0, places=12)

        # Canonical rank-1 PSD operator
        u = np.zeros((1, 16))
        u[0, 0] = 2.0
        psd = factor_geometry_metrics(u, u)
        self.assertAlmostEqual(psd["ov_spec_conc"], 1.0, places=12)
        self.assertAlmostEqual(psd["sym_frac"], 1.0, places=12)
        self.assertAlmostEqual(psd["skew_frac"], 0.0, places=12)
        self.assertAlmostEqual(psd["ov_sign_strength"], 1.0, places=12)
        self.assertAlmostEqual(psd["rel_nonnormality"], 0.0, places=12)

        # Pure skew-symmetric operator (normal, zero trace, skew_frac=1)
        k = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, -2.0, 0.0]])
        sk = core_geometry_metrics(k)
        self.assertAlmostEqual(sk["sym_frac"], 0.0, places=12)
        self.assertAlmostEqual(sk["skew_frac"], 1.0, places=12)
        self.assertAlmostEqual(sk["ov_sign_strength"], 0.0, places=12)
        self.assertAlmostEqual(sk["rel_nonnormality"], 0.0, places=12)

        # Nilpotent shift (maximally non-normal, rel_nonnormality=1)
        nil = np.diag(np.ones(5), k=1)
        nm = core_geometry_metrics(nil)
        self.assertAlmostEqual(nm["rel_nonnormality"], 1.0, places=12)
        self.assertAlmostEqual(nm["sym_frac"], 0.5, places=12)
        self.assertAlmostEqual(nm["skew_frac"], 0.5, places=12)

        # Zero operator
        zm = factor_geometry_metrics(np.zeros((4, 16)), np.zeros((4, 16)))
        self.assertTrue(all(v == 0.0 for v in zm.values()))

    def test_ov_conjugacy_rotation_reflection_and_gl_gauge(self) -> None:
        o1 = self.rng.standard_normal((6, 48))
        v1 = self.rng.standard_normal((6, 48))
        c1 = build_standalone_core(o1, v1, max_rank=16)
        gauge = np.eye(6) + 0.25 * self.rng.standard_normal((6, 6))
        gauge_inv_t = np.linalg.inv(gauge).T
        for label, r in zip(("haar", "haar_reflected"), _rand_orth_pair(48, self.rng)):
            c2 = build_standalone_core((gauge @ o1) @ r, (gauge_inv_t @ v1) @ r, max_rank=16)
            res = align_ov_pair(c1, c2, max_iter=25)
            self.assertGreater(res["conjugacy_cosine"], 0.999, msg=label)
            self.assertGreaterEqual(res["upper_bound"] + 1e-10, res["conjugacy_cosine"])

    def test_shared_u_separates_shared_vs_independent_rotations(self) -> None:
        q, k, o, v = (self.rng.standard_normal((4, 48)) for _ in range(4))
        s1 = build_simultaneous_core(q, k, o, v, max_rank=32)
        self.assertAlmostEqual(s1["qk_retained"], 1.0, places=10)
        self.assertAlmostEqual(s1["ov_retained"], 1.0, places=10)

        # Shared orthogonal basis change R on all 4 factors -> joint shared ~ 1.0
        r_shared = haar_orthogonal(48, self.rng)
        s_same = build_simultaneous_core(q @ r_shared, k @ r_shared, o @ r_shared, v @ r_shared, max_rank=32)
        res_same = align_simultaneous_pair(s1, s_same, max_iter=30)
        self.assertGreater(res_same["sim_qk_shared"], 0.999)
        self.assertGreater(res_same["sim_ov_shared"], 0.999)
        self.assertGreater(res_same["sim_joint_shared"], 0.999)

        # Confound 1 trap: coupled (Q,K) & (O,V) rotated by independent Haar R_qk != R_ov -> standalone=1, shared-U drops!
        o_c, v_c = q + 0.15 * o, k + 0.15 * v
        s_c = build_simultaneous_core(q, k, o_c, v_c, max_rank=32)
        r_qk, r_ov = haar_orthogonal(48, self.rng), haar_orthogonal(48, self.rng)
        s_indep = build_simultaneous_core(q @ r_qk, k @ r_qk, o_c @ r_ov, v_c @ r_ov, max_rank=32)
        standalone_qk = align_ov_pair(build_standalone_core(q, k, max_rank=16),
                                      build_standalone_core(q @ r_qk, k @ r_qk, max_rank=16))
        standalone_ov = align_ov_pair(build_standalone_core(o_c, v_c, max_rank=16),
                                      build_standalone_core(o_c @ r_ov, v_c @ r_ov, max_rank=16))
        self.assertGreater(standalone_qk["conjugacy_cosine"], 0.999)
        self.assertGreater(standalone_ov["conjugacy_cosine"], 0.999)

        res_indep = align_simultaneous_pair(s_c, s_indep, max_iter=25)
        self.assertLess(res_indep["sim_joint_shared"], 0.70)
        self.assertLessEqual(res_indep["sim_joint_shared"], res_indep["ub_joint"] + 1e-8)

    def test_upper_bounds_and_screening_exactness(self) -> None:
        cores, sim_cores = [], []
        for idx in range(14):
            d_h = 4 if idx % 2 == 0 else 6
            q, k, o, v = (self.rng.standard_normal((d_h, 40)) for _ in range(4))
            if idx < 4:  # Spiky rank-1-dominated heads
                o[0] *= 8.0
                v[0] *= 8.0
            elif idx < 8:  # Near-symmetric heads
                v = o + 0.1 * v
            cores.append(build_standalone_core(o, v, max_rank=16))
            sim_cores.append(build_simultaneous_core(q, k, o, v, max_rank=16))

        packed = pack_cores_for_batch(cores)
        ub = ov_upper_bound_matrix(packed)
        sim_full, _ = pairwise_ov_matrix(cores, screen_cutoff=-1.0, max_iter=15)
        sim_scr, stats = pairwise_ov_matrix(cores, screen_cutoff=0.70, max_iter=15)
        self.assertTrue(np.all(ub + 1e-7 >= sim_full))
        high = sim_full >= 0.70
        np.testing.assert_allclose(sim_scr[high], sim_full[high], atol=1e-12)
        self.assertEqual(stats["screened_in"] + stats["pruned"], stats["total_pairs"])

        r_max = max(c["rank"] for c in sim_cores)
        pq = pack_cores_for_batch([c["qk"] for c in sim_cores], rank=r_max)
        po = pack_cores_for_batch([c["ov"] for c in sim_cores], rank=r_max)
        ub_jt = shared_joint_upper_bound_matrix(pq, po)
        _, _, m_jt_full, _ = pairwise_shared_matrices(sim_cores, screen_cutoff=-1.0, max_iter=15)
        _, _, m_jt_scr, _ = pairwise_shared_matrices(sim_cores, screen_cutoff=0.70, max_iter=15)
        self.assertTrue(np.all(ub_jt + 1e-7 >= m_jt_full))
        high_j = m_jt_full >= 0.70
        np.testing.assert_allclose(m_jt_scr[high_j], m_jt_full[high_j], atol=1e-12)

    def test_spectrum_matched_haar_null(self) -> None:
        q_orth = haar_orthogonal(12, self.rng)
        np.testing.assert_allclose(q_orth.T @ q_orth, np.eye(12), atol=1e-12)
        cores = [build_standalone_core(self.rng.standard_normal((6, 40)),
                                       self.rng.standard_normal((6, 40)), max_rank=12) for _ in range(10)]
        sim_cores = [build_simultaneous_core(*(self.rng.standard_normal((4, 40)) for _ in range(4)),
                                             max_rank=12) for _ in range(10)]
        for c in cores:
            nc = spectrum_matched_haar_core(c, self.rng)
            np.testing.assert_allclose(nc["svals"], c["svals"], atol=1e-12)
            self.assertAlmostEqual(bilateral_singular_cosine(nc["svals"], c["svals"]), 1.0, places=12)
        for sc in sim_cores:
            nsc = spectrum_matched_haar_simultaneous_core(sc, self.rng)
            np.testing.assert_allclose(nsc["qk"]["svals"], sc["qk"]["svals"], atol=1e-12)
            np.testing.assert_allclose(nsc["ov"]["svals"], sc["ov"]["svals"], atol=1e-12)

        null_ov = compute_stratified_haar_null(cores, indices=range(10), max_null_heads=10,
                                               seed=7, screen_cutoff=0.70, max_iter=12, mode="ov")
        null_jt = compute_stratified_haar_null(sim_cores, indices=range(10), max_null_heads=10,
                                               seed=7, screen_cutoff=0.70, max_iter=12, mode="shared_joint")
        self.assertEqual(null_ov["n_pairs"], 45)
        self.assertEqual(null_jt["n_pairs"], 45)
        self.assertLessEqual(null_ov["p95"], null_ov["p99"] + 1e-12)
        self.assertLessEqual(null_jt["p95"], null_jt["p99"] + 1e-12)

    def test_average_linkage_matches_naive_and_resists_chaining(self) -> None:
        # Three 4-node cliques (intra=0.95) with a bridge edge (0.92 >= 0.90) that collapses single-linkage.
        n = 12
        sim = np.full((n, n), 0.1, dtype=np.float64)
        for block in (range(0, 4), range(4, 8), range(8, 12)):
            for i in block:
                for j in block:
                    sim[i, j] = 0.96
        sim[3, 4] = sim[4, 3] = 0.92  # Bridge edge: >= 0.90 (chains in single-linkage) but < 0.96 intra-clique
        np.fill_diagonal(sim, 1.0)

        res = average_linkage_clusters(sim, (0.85, 0.90, 0.95))
        for tau in (0.85, 0.90, 0.95):
            expected = sorted(_average_linkage_clusters(sim, tau), key=lambda g: (-len(g), g[0]))
            self.assertEqual(res[tau], expected, msg=f"Mismatch at tau={tau}")
        # At tau=0.90, average-linkage MUST keep all 3 cliques separate (mean cross-clique sim ~ 0.15 << 0.90)!
        self.assertEqual(res[0.90], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
        self.assertEqual(res[0.95], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])


if __name__ == "__main__":
    unittest.main()
