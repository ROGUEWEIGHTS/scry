# Depends on: __future__, unittest, numpy, scry.{circuit_extras,core,gauge_invariants,gauge_transforms}.
# Provides: Pure-CPU unit tests for unit_OV gauge invariance & W_V-bias immunity, OV push-pull sign invariance, analytic KV policy discrimination, and fused gate_up splitting.
"""Pure-CPU unit tests for unit_OV, push-pull sign, hybrid KV policies, and fused gate_up splitting."""

from __future__ import annotations

import unittest

import numpy as np

from scry.circuit_extras import (
    composite_kv_scores,
    gqa_group_balance,
    ov_spectrum_sign,
    split_gate_up,
)
from scry.gauge_invariants import (
    analyze_composite_bilinear,
    ov_factors_from_weights,
    qk_factors_from_weights,
)
from scry.gauge_transforms import (
    apply_global_residual_rotation,
    apply_vo_gauge,
    sample_haar_orthogonal,
    sample_vo_group_transforms,
)
from scry.core import ScalingOptions, build_kv_budget_mask


class TestUnitOvAndKv(unittest.TestCase):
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

    def test_kv_policies_discriminate_planted_groups_and_split_gate_up(self):
        def _row(layer: int, o_m2: float, q_m2: float, o_ret, q_ret, ov_m1: float, ov_ret, qk_m1: float, qk_ret, qk_er, *, unit: bool = True):
            o_g = np.asarray(o_ret, dtype=np.float64).reshape(2, 2)
            q_g = np.asarray(q_ret, dtype=np.float64).reshape(2, 2)
            return {
                "layer": layer, "n_heads": 4, "n_kv_heads": 2,
                "o_m2": o_m2, "q_m2": q_m2, "o_retention": list(o_ret), "q_retention": list(q_ret),
                "scaling": {"o": {"raw": {"converged": True}, "rotated": {"converged": True}}, "q": {"raw": {"converged": True}, "rotated": {"converged": True}}},
                "kv_groups": {
                    "o_max_ret": o_g.max(axis=1).tolist(),
                    "o_mean_ret": o_g.mean(axis=1).tolist(),
                    "q_mean_ret": q_g.mean(axis=1).tolist(),
                },
                "ov": {"raw_cond": ov_m1, "m1_collapse": ov_m1, "retention": list(ov_ret), "unit_normalized": unit, "scaling": {"raw": {"converged": True}, "rotated": {"converged": True}}},
                "qk": {"raw_cond": qk_m1, "m1_collapse": qk_m1, "retention": list(qk_ret), "unit_normalized": unit, "scaling": {"raw": {"converged": True}, "rotated": {"converged": True}}},
                "qk_eff_rank": {"group_mean_eff_rank": list(qk_er), "group_low_rank_score": [1.0 / x for x in qk_er]},
            }

        # L0: strong O/V (G0 dominant), low QK; L1: strong Q/QK (G1 dominant); L2: strong composite OV/QK (G0); L3: weak decoy.
        rows = [
            _row(0, 10.0, 1.0, [0.95, 0.90, 0.10, 0.10], [0.20, 0.20, 0.20, 0.20], 2.0, [0.3, 0.3, 0.1, 0.1], 1.0, [0.2, 0.2, 0.1, 0.1], [9.0, 1.0]),
            _row(1, 1.0, 10.0, [0.10, 0.10, 0.20, 0.20], [0.10, 0.10, 0.95, 0.90], 1.0, [0.1, 0.1, 0.2, 0.2], 9.0, [0.1, 0.1, 0.95, 0.90], [1.0, 8.0]),
            _row(2, 2.0, 2.0, [0.40, 0.40, 0.10, 0.10], [0.30, 0.30, 0.10, 0.10], 12.0, [0.95, 0.95, 0.05, 0.05], 8.0, [0.90, 0.90, 0.05, 0.05], [7.0, 1.0]),
            _row(3, 1.0, 1.0, [0.05, 0.05, 0.05, 0.05], [0.05, 0.05, 0.05, 0.05], 1.0, [0.05, 0.05, 0.05, 0.05], 1.0, [0.05, 0.05, 0.05, 0.05], [1.0, 1.0]),
        ]
        for pol in ("o_max", "o_prod", "layer_qo", "bidir_group", "composite_ov_qk", "unit_ov_qk", "early_hybrid"):
            m = build_kv_budget_mask(rows, full_frac=0.5, policy=pol)
            mask = np.asarray(m["full_kv_mask"], dtype=bool)
            self.assertEqual(m["n_full_groups"], 4, pol)
            self.assertEqual(m["provisional_layers"], [], pol)
            self.assertFalse(mask[3].any(), f"{pol} should not pick weak decoy layer 3")

        # Policy-specific discriminations:
        m_omax = np.asarray(build_kv_budget_mask(rows, full_frac=0.25, policy="o_max")["full_kv_mask"], dtype=bool)
        self.assertTrue(m_omax[0, 0])
        m_comp = np.asarray(build_kv_budget_mask(rows, full_frac=0.25, policy="composite_ov_qk")["full_kv_mask"], dtype=bool)
        self.assertTrue(m_comp[2, 0])
        m_uov = np.asarray(build_kv_budget_mask(rows, full_frac=0.25, policy="unit_ov_qk")["full_kv_mask"], dtype=bool)
        self.assertTrue(m_uov[2, 0])

        # Non-unit OV/QK must be rejected by unit_ov_qk, and unknown policies must raise.
        bad_rows = [dict(rows[0], ov=dict(rows[0]["ov"], unit_normalized=False)), *rows[1:]]
        with self.assertRaises(ValueError):
            build_kv_budget_mask(bad_rows, full_frac=0.5, policy="unit_ov_qk")
        with self.assertRaises(ValueError):
            build_kv_budget_mask(rows, full_frac=0.5, policy="not_a_policy")

        # Fused gate_up splitting + odd-row validation
        rng = np.random.default_rng(55)
        wg = rng.standard_normal((12, 16))
        wu = rng.standard_normal((12, 16))
        g_sp, u_sp = split_gate_up(np.vstack([wg, wu]))
        np.testing.assert_allclose(g_sp, wg)
        np.testing.assert_allclose(u_sp, wu)
        with self.assertRaises(ValueError):
            split_gate_up(rng.standard_normal((13, 16)))

    def test_unit_ov_qk_mask_exact_od_and_gl_invariance(self):
        rng = np.random.default_rng(77)
        d, n_h, n_kv, d_h = 24, 4, 2, 4
        solver = ScalingOptions(max_iter=200, tol=1e-9)
        r_orth = sample_haar_orthogonal(d, rng)
        rows_raw, rows_rot = [], []
        for li in range(4):
            wq = rng.standard_normal((n_h * d_h, d)) * (1.0 + 0.3 * li)
            wk = rng.standard_normal((n_kv * d_h, d)) * 0.5
            wv = rng.standard_normal((n_kv * d_h, d)) * 0.5
            wo = rng.standard_normal((d, n_h * d_h)) * (0.4 + 0.4 * li)
            if li == 2:
                # Plant a strong low-rank shared OV subspace on layer 2 to avoid near-ties
                u_p = sample_haar_orthogonal(d, rng)[:, :2]
                wo[:, : 2 * d_h] = (u_p @ rng.standard_normal((2, 2 * d_h))) * 3.0
            a_g = sample_vo_group_transforms(n_kv, d_h, mode="general", kappa=20.0, rng=rng)
            wv_g, wo_g = apply_vo_gauge(wv, wo, a_g, n_heads=n_h, n_kv_heads=n_kv)
            wq_r, wk_r, wv_r, wo_r = apply_global_residual_rotation(wq, wk, wv_g, wo_g, r_orth)
            for dst, (q_m, k_m, v_m, o_m) in ((rows_raw, (wq, wk, wv, wo)), (rows_rot, (wq_r, wk_r, wv_r, wo_r))):
                ov_r, _ = analyze_composite_bilinear(*ov_factors_from_weights(v_m, o_m, n_h, n_kv), core_shape=(4, 8, 8), seed=10 + li, unit_normalize=True, solver=solver)
                qk_r, _ = analyze_composite_bilinear(*qk_factors_from_weights(q_m, k_m, n_h, n_kv), core_shape=(4, 8, 8), seed=20 + li, unit_normalize=True, solver=solver)
                dst.append({
                    "layer": li, "n_heads": n_h, "n_kv_heads": n_kv,
                    "o_m2": 1.0, "q_m2": 1.0, "o_retention": [0.5] * n_h, "q_retention": [0.5] * n_h,
                    "kv_groups": {"o_max_ret": [0.5] * n_kv, "o_mean_ret": [0.5] * n_kv, "q_mean_ret": [0.5] * n_kv},
                    "ov": ov_r, "qk": qk_r,
                })
        s0 = composite_kv_scores(rows_raw, "unit_ov_qk")
        s1 = composite_kv_scores(rows_rot, "unit_ov_qk")
        np.testing.assert_allclose(s0, s1, rtol=1e-7, atol=1e-7)
        m0 = build_kv_budget_mask(rows_raw, full_frac=0.25, policy="unit_ov_qk")
        m1 = build_kv_budget_mask(rows_rot, full_frac=0.25, policy="unit_ov_qk")
        self.assertEqual(m0["full_kv_mask"], m1["full_kv_mask"])


if __name__ == "__main__":
    unittest.main()
