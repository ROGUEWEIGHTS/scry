# Depends on: pathlib, sys, unittest, numpy, circuit_extras.py, gauge_invariance/gauge_invariants.py, gauge_invariance/gauge_transforms.py, xray_core.py.
# Provides: pure-CPU unit tests for unit_OV gauge invariance & W_V-bias immunity, OV push-pull sign invariance, composite/hybrid KV policies, and balanced MLP scanning.
"""Pure-CPU unit tests for 2026-12-21 X-ray toolkit upgrades (unit_OV, push-pull sign, hybrid KV, MLP)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


from scry.circuit_extras import (  # noqa: E402
    analyze_mlp_layer,
    gqa_group_balance,
    ov_spectrum_sign,
    qk_effective_rank_groups,
    split_gate_up,
)
from scry.gauge_invariants import (  # noqa: E402
    analyze_composite_bilinear,
    ov_factors_from_weights,
    qk_factors_from_weights,
)
from scry.gauge_transforms import (  # noqa: E402
    apply_global_residual_rotation,
    apply_vo_gauge,
    sample_haar_orthogonal,
    sample_vo_group_transforms,
)
from scry.mlp_gauge import (  # noqa: E402
    apply_gated_mlp_diag_scale,
    apply_gated_mlp_permutation,
    apply_gated_mlp_residual_rotation,
    sample_mlp_permutation,
    sample_positive_diag_scales,
)
from scry.xray_core import analyze_layer_qo, build_kv_budget_mask  # noqa: E402


class TestToolkitUpgrades(unittest.TestCase):
    def test_unit_ov_exact_gauge_invariance_under_gl_and_rot(self):
        rng = np.random.default_rng(20261221)
        d_model, n_h, n_kv, d_h = 64, 8, 2, 8
        wq = rng.standard_normal((n_h * d_h, d_model)) * 0.2
        wk = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
        wv = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
        wo = rng.standard_normal((d_model, n_h * d_h)) * 0.2

        a0, b0 = ov_factors_from_weights(wv, wo, n_h, n_kv)
        ref, _ = analyze_composite_bilinear(
            a0, b0, core_shape=(8, 12, 12), subspace_k=0, seed=7,
            orient_right_vectors=True, unit_normalize=True,
        )
        self.assertTrue(ref["unit_normalized"])

        # Apply simultaneous GL(d_h) with kappa=20 on V-O AND global O(D) residual rotation R
        mats = sample_vo_group_transforms(n_kv, d_h, mode="general", kappa=20.0, rng=rng)
        wv_g, wo_g = apply_vo_gauge(wv, wo, mats, n_heads=n_h, n_kv_heads=n_kv)
        r_mat = sample_haar_orthogonal(d_model, rng)
        _, _, wv_gr, wo_gr = apply_global_residual_rotation(wq, wk, wv_g, wo_g, r_mat)

        a1, b1 = ov_factors_from_weights(wv_gr, wo_gr, n_h, n_kv)
        got, _ = analyze_composite_bilinear(
            a1, b1, core_shape=(8, 12, 12), subspace_k=0, seed=7,
            orient_right_vectors=True, unit_normalize=True,
        )
        rel_cond = abs(got["raw_cond"] - ref["raw_cond"]) / max(ref["raw_cond"], 1e-12)
        self.assertLess(rel_cond, 1e-11)
        self.assertEqual(ref["cliff_team_heads"], got["cliff_team_heads"])
        np.testing.assert_allclose(ref["retention"], got["retention"], atol=1e-11)

    def test_unit_ov_defeats_gqa_wv_norm_crowding(self):
        rng = np.random.default_rng(17)
        d_model, n_h, n_kv, d_h = 96, 8, 2, 12
        u_shared, _ = np.linalg.qr(rng.standard_normal((d_model, 4)))

        # Group 0 (heads 0..3): true cross-head subspace-locked retrieval writers
        t_o = rng.standard_normal((n_h, d_h, d_model)) * 0.25
        for h in range(4):
            t_o[h] = rng.standard_normal((d_h, 4)) @ u_shared.T + 0.05 * rng.standard_normal((d_h, d_model))
        t_o /= np.linalg.norm(t_o, axis=(1, 2), keepdims=True)
        wo = t_o.reshape(n_h * d_h, d_model).T

        # Group 1 (heads 4..7): non-locked decoy with 4x larger W_V norm (16x squared energy!)
        wv = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
        wv[d_h:, :] *= 4.0

        bal = gqa_group_balance(wv, wo, n_h, n_kv)
        self.assertTrue(bal["wv_norm_bias_risk"])
        self.assertGreater(bal["ov_group_energy_ratio"], 10.0)

        a_ov, b_ov = ov_factors_from_weights(wv, wo, n_h, n_kv)
        raw_res, _ = analyze_composite_bilinear(
            a_ov, b_ov, core_shape=(8, 12, 12), subspace_k=0, seed=11,
            orient_right_vectors=True, unit_normalize=False,
        )
        unit_res, _ = analyze_composite_bilinear(
            a_ov, b_ov, core_shape=(8, 12, 12), subspace_k=0, seed=11,
            orient_right_vectors=True, unit_normalize=True,
        )
        # Raw OV gets hijacked by the 4x-norm decoy group 1; unit_OV recovers the true group 0 team!
        self.assertEqual(raw_res["cliff_team_heads"], [4, 5, 6, 7])
        self.assertEqual(unit_res["cliff_team_heads"], [0, 1, 2, 3])

    def test_ov_spectrum_sign_gauge_invariance_and_push_pull_detection(self):
        rng = np.random.default_rng(31)
        d_model, n_h, n_kv, d_h = 64, 8, 2, 8
        # Build KV group 0 with exact +I (heads 0,1) and exact -I (heads 2,3) push-pull pair
        q_orth = sample_haar_orthogonal(d_model, rng)[:, :d_h]
        wv = rng.standard_normal((n_kv * d_h, d_model)) * 0.1
        wv[:d_h, :] = q_orth.T
        wo = rng.standard_normal((d_model, n_h * d_h)) * 0.1
        wo[:, 0:d_h] = q_orth            # H0: W_V W_O = +I
        wo[:, d_h : 2 * d_h] = q_orth    # H1: W_V W_O = +I
        wo[:, 2 * d_h : 3 * d_h] = -q_orth  # H2: W_V W_O = -I
        wo[:, 3 * d_h : 4 * d_h] = -q_orth  # H3: W_V W_O = -I

        sig0 = ov_spectrum_sign(wv, wo, n_h, n_kv)
        self.assertAlmostEqual(sig0["eig_balance"][0], 1.0, places=4)
        self.assertAlmostEqual(sig0["eig_balance"][2], -1.0, places=4)
        self.assertAlmostEqual(sig0["trace_norm"][0], 1.0, places=4)
        self.assertAlmostEqual(sig0["trace_norm"][2], -1.0, places=4)
        pp_groups = [g["kv_group"] for g in sig0["push_pull_groups"]]
        self.assertIn(0, pp_groups)

        # Must be exact under GL(d_h) kappa=20 AND global O(D) residual rotation
        mats = sample_vo_group_transforms(n_kv, d_h, mode="general", kappa=20.0, rng=rng)
        wv_g, wo_g = apply_vo_gauge(wv, wo, mats, n_heads=n_h, n_kv_heads=n_kv)
        r_mat = sample_haar_orthogonal(d_model, rng)
        wq = rng.standard_normal((n_h * d_h, d_model)) * 0.1
        wk = rng.standard_normal((n_kv * d_h, d_model)) * 0.1
        _, _, wv_gr, wo_gr = apply_global_residual_rotation(wq, wk, wv_g, wo_g, r_mat)
        sig1 = ov_spectrum_sign(wv_gr, wo_gr, n_h, n_kv)
        np.testing.assert_allclose(sig0["trace_norm"], sig1["trace_norm"], atol=1e-4)
        np.testing.assert_allclose(sig0["eig_balance"], sig1["eig_balance"], atol=1e-4)

    def test_new_kv_policies_and_mlp_gauge_invariance(self):
        rng = np.random.default_rng(55)
        d_model, n_h, n_kv, d_h = 64, 8, 2, 8
        rows = []
        for l_idx in range(4):
            wq = rng.standard_normal((n_h * d_h, d_model)) * 0.2
            wk = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
            wv = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
            wo = rng.standard_normal((d_model, n_h * d_h)) * 0.2
            row, _ = analyze_layer_qo(wo, wq, n_h, n_kv, core_shape=(8, 8, 8), subspace_k=0, seed=10 + l_idx)
            a_ov, b_ov = ov_factors_from_weights(wv, wo, n_h, n_kv)
            a_qk, b_qk = qk_factors_from_weights(wq, wk, n_h, n_kv)
            row["ov"], _ = analyze_composite_bilinear(
                a_ov, b_ov, core_shape=(8, 8, 8), subspace_k=0, seed=20 + l_idx,
                orient_right_vectors=True, unit_normalize=True,
            )
            row["qk"], _ = analyze_composite_bilinear(
                a_qk, b_qk, core_shape=(8, 8, 8), subspace_k=0, seed=30 + l_idx,
                orient_right_vectors=True, unit_normalize=True,
            )
            row["qk_eff_rank"] = qk_effective_rank_groups(wq, wk, n_h, n_kv)
            rows.append(row)

        for pol in ("bidir_group", "composite_ov_qk", "unit_ov_qk", "early_hybrid"):
            m = build_kv_budget_mask(rows, full_frac=0.5, policy=pol)
            self.assertEqual(m["n_full_groups"], 4)
            self.assertEqual(m["provisional_layers"], [])

        # MLP gauge invariance under (P, D, R) + fused gate_up splitting
        d_ff = 48
        wg = rng.standard_normal((d_ff, d_model))
        wu = rng.standard_normal((d_ff, d_model))
        wd = rng.standard_normal((d_model, d_ff))
        m0 = analyze_mlp_layer(wg, wu, wd, top_k=8)
        g_sp, u_sp = split_gate_up(np.vstack([wg, wu]))
        np.testing.assert_allclose(g_sp, wg)
        np.testing.assert_allclose(u_sp, wu)

        perm = sample_mlp_permutation(d_ff, rng)
        scales = sample_positive_diag_scales(d_ff, kappa=12.0, rng=rng)
        r_mat = sample_haar_orthogonal(d_model, rng)
        wg1, wu1, wd1 = apply_gated_mlp_permutation(wg, wu, wd, perm)
        wg1, wu1, wd1 = apply_gated_mlp_diag_scale(wg1, wu1, wd1, scales)
        wg1, wu1, wd1 = apply_gated_mlp_residual_rotation(wg1, wu1, wd1, r_mat)
        m1 = analyze_mlp_layer(wg1, wu1, wd1, top_k=8)
        self.assertAlmostEqual(m0["nuclear_mass"], m1["nuclear_mass"], places=3)
        self.assertAlmostEqual(m0["trilinear_gini"], m1["trilinear_gini"], places=4)
        self.assertAlmostEqual(m0["top_k_mass_frac"], m1["top_k_mass_frac"], places=4)


if __name__ == "__main__":
    unittest.main()
