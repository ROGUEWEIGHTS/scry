# Depends on: __future__, math, unittest, numpy, scry.loop_dynamics_mri.
# Provides: Pure-CPU unit tests verifying exactness, O(D) gauge invariance, centered vs uncentered rank separation, and rotation-vs-mixing identity in `scry.loop_dynamics_mri`.
"""Unit tests for pure-CPU FP64 static & trajectory loop-dynamics invariants."""

from __future__ import annotations

import unittest
import numpy as np

from scry.loop_dynamics_mri import (
    analyze_activation_rank,
    analyze_householder_gate_subspaces,
    analyze_rope_distance_coherence,
    decompose_rotation_mixing_step,
)


class TestLoopDynamicsMRI(unittest.TestCase):
    def test_rope_distance_coherence_matches_explicit_matrix_and_is_gauge_invariant(self) -> None:
        rng = np.random.default_rng(7)
        n_q, n_kv, d_h, d_model, r_dim = 4, 2, 16, 32, 8
        wq = rng.standard_normal((n_q, d_h, d_model))
        wk = rng.standard_normal((n_kv, d_h, d_model))
        res = analyze_rope_distance_coherence(
            wq, wk, rope_dim=r_dim, rope_base=10_000.0, distances=(0, 7, 64), n_perm=4, seed=3
        )
        self.assertAlmostEqual(res["by_distance"]["0"]["mean_coherence"], 1.0, places=6)
        self.assertAlmostEqual(res["by_distance"]["0"]["mean_energy_ratio"], 1.0, places=6)

        # Explicit full D x D matrix check for d=7
        inv_f = 1.0 / (10_000.0 ** (np.arange(0, r_dim, 2, dtype=np.float64) / r_dim))
        r7 = np.eye(d_h)
        h = r_dim // 2
        for i in range(h):
            c, s = np.cos(7.0 * inv_f[i]), np.sin(7.0 * inv_f[i])
            r7[i, i] = c; r7[i + h, i + h] = c; r7[i, i + h] = -s; r7[i + h, i] = s
        cohs = []
        for qi in range(n_q):
            ki = qi // (n_q // n_kv)
            m0 = wq[qi].T @ wk[ki]
            m7 = wq[qi].T @ r7 @ wk[ki]
            cohs.append(float(np.sum(m0 * m7) / (np.linalg.norm(m0) * np.linalg.norm(m7))))
        self.assertAlmostEqual(res["by_distance"]["7"]["mean_coherence"], float(np.mean(cohs)), places=6)

        # Exact O(D) orthogonal gauge invariance on residual stream
        q_orth, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
        res_rot = analyze_rope_distance_coherence(
            wq @ q_orth, wk @ q_orth, rope_dim=r_dim, rope_base=10_000.0, distances=(0, 7, 64), n_perm=4, seed=3
        )
        for d in ("0", "7", "64"):
            self.assertAlmostEqual(res["by_distance"][d]["mean_coherence"], res_rot["by_distance"][d]["mean_coherence"], places=6)
            self.assertAlmostEqual(res["by_distance"][d]["mean_energy_ratio"], res_rot["by_distance"][d]["mean_energy_ratio"], places=6)

    def test_centered_vs_uncentered_rank_detects_mean_offset(self) -> None:
        rng = np.random.default_rng(11)
        x_base = rng.standard_normal((64, 32))
        shift = np.ones((1, 32)) * 40.0
        r_raw = analyze_activation_rank(x_base)
        r_shift = analyze_activation_rank(x_base + shift)
        # Centered erank must be invariant to shared mean offset, while uncentered collapses toward 1
        self.assertAlmostEqual(r_raw["centered_erank"], r_shift["centered_erank"], places=4)
        self.assertLess(r_shift["uncentered_erank"], 1.5)
        self.assertGreater(r_shift["mean_energy_share"], 0.95)

    def test_rotation_mixing_cancellation_identity(self) -> None:
        rng = np.random.default_rng(19)
        x_in = rng.standard_normal((32, 16))
        a = rng.standard_normal((32, 16)) * 0.2
        # Pure cancellation: b = -a
        dec = decompose_rotation_mixing_step(x_in, x_in + a, x_in)
        self.assertLess(dec["identity_max_rel_err"], 1e-10)
        self.assertAlmostEqual(dec["mean_cos_ab"], -1.0, places=5)
        self.assertAlmostEqual(dec["mean_cancel_frac"], -1.0, places=5)
        self.assertAlmostEqual(dec["rel_net_dx"], 0.0, places=6)
        self.assertAlmostEqual(dec["frac_cancelling_tokens"], 1.0, places=6)

    def test_householder_gate_subspaces_detects_aligned_vs_orthogonal(self) -> None:
        rng = np.random.default_rng(23)
        u1 = rng.standard_normal((64, 16))
        # Exact copy -> proj_overlap = 1.0; well above random baseline
        res = analyze_householder_gate_subspaces(u1, u1 * 0.5, n_blocks=2, top_k=8, n_rand_trials=4, seed=5)
        self.assertAlmostEqual(res["blocks"][0]["u1_du_angles"]["proj_overlap"], 1.0, places=6)
        self.assertGreater(res["blocks"][0]["u1_du_excess_overlap"], 0.5)
        self.assertAlmostEqual(res["blocks"][0]["du_over_u1_frob"], 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
