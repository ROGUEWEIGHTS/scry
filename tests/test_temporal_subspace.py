# Depends on: __future__, unittest, numpy, scry.temporal_subspace.
# Provides: Unit tests verifying exact Table-9 ReDAPT Shapley reproduction, 4-pass 24-order Shapley efficiency, O(D) gauge invariance of composed OV & cartridge output MSPC, analytic Haar null expectation, and permutation predictor evaluation.
"""Unit tests for scry.temporal_subspace."""

from __future__ import annotations

import unittest

import numpy as np

from scry.temporal_subspace import (
    cartridge_output_subspace,
    composed_ov_input_subspace,
    evaluate_timing_predictor,
    full_block_read_subspace,
    mean_squared_principal_cosine,
    predict_cartridge_timing_subspace,
    shapley_pass_attribution,
)


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


class TestTemporalSubspace(unittest.TestCase):
    def test_reproduces_redapt_table9_shapley_numbers(self) -> None:
        # Table 9 cached training loss x 1000 in order 000,100,010,110,001,101,011,111
        keys = ("000", "100", "010", "110", "001", "101", "011", "111")
        q4b = dict(zip(keys, [204.99, 196.35, 165.35, 158.88, 147.36, 141.12, 127.04, 125.18]))
        q8b = dict(zip(keys, [200.06, 192.26, 155.15, 150.12, 141.42, 135.97, 119.07, 118.26]))

        r4 = shapley_pass_attribution(q4b, k_passes=3, higher_is_better=False)
        self.assertEqual(r4["n_orders"], 6)
        self.assertLess(r4["shapley_sum_error"], 1e-10)
        self.assertAlmostEqual(r4["shapley_shares"][0], 0.0704, places=3)
        self.assertAlmostEqual(r4["shapley_shares"][1], 0.3528, places=3)
        self.assertAlmostEqual(r4["shapley_shares"][2], 0.5768, places=3)
        self.assertAlmostEqual(r4["late_shapley_share"], 0.9296, places=3)
        self.assertAlmostEqual(r4["late_mask_retention"], 0.9767, places=3)

        r8 = shapley_pass_attribution(q8b, k_passes=3, higher_is_better=False)
        self.assertLess(r8["shapley_sum_error"], 1e-10)
        self.assertAlmostEqual(r8["late_shapley_share"], 0.9435, places=3)
        self.assertAlmostEqual(r8["late_mask_retention"], 0.9901, places=3)

    def test_4pass_shapley_efficiency_and_negative_gain_safety(self) -> None:
        rng = np.random.default_rng(7)
        vals = {format(m, "04b"): float(rng.uniform(-1.0, 1.0)) for m in range(16)}
        vals["0000"] = 1.0
        vals["1111"] = 0.2  # negative gain when higher_is_better=True
        res = shapley_pass_attribution(vals, k_passes=4, higher_is_better=True)
        self.assertEqual(res["n_orders"], 24)
        self.assertLess(res["shapley_sum_error"], 1e-10)
        self.assertIsNone(res["shapley_shares"])
        self.assertIsNone(res["late_mask_retention"])

    def test_od_gauge_invariance_and_analytic_null(self) -> None:
        rng = np.random.default_rng(19)
        d_model, d_ff, n_heads, n_kv, rank = 32, 24, 4, 2, 8
        head_dim = d_model // n_heads
        wg = rng.standard_normal((d_ff, d_model))
        wu = rng.standard_normal((d_ff, d_model))
        wd = rng.standard_normal((d_model, d_ff))
        wo_ex = rng.standard_normal((d_model, d_model))
        wv_ex = rng.standard_normal((n_kv * head_dim, d_model))
        wo_co = rng.standard_normal((d_model, d_model))
        wv_co = rng.standard_normal((n_kv * head_dim, d_model))

        u_out = cartridge_output_subspace(wg, wu, wd, rank=rank)["basis"]
        v_ex = composed_ov_input_subspace(wo_ex, wv_ex, rank=rank, n_heads=n_heads, n_kv_heads=n_kv)["basis"]
        v_co = composed_ov_input_subspace(wo_co, wv_co, rank=rank, n_heads=n_heads, n_kv_heads=n_kv)["basis"]
        m_ex = mean_squared_principal_cosine(u_out, v_ex)
        m_co = mean_squared_principal_cosine(u_out, v_co)

        # Rotate residual coordinates by R in O(D) and also apply arbitrary SwiGLU neuron gauge
        rot = _rand_orth(d_model, rng)
        scales = rng.uniform(0.3, 3.0, size=d_ff)
        perm = rng.permutation(d_ff)
        wg_r = (wg @ rot.T)[perm]
        wu_r = ((wu * scales[:, None]) @ rot.T)[perm]
        wd_r = (rot @ (wd / scales[None, :]))[:, perm]
        wo_ex_r, wv_ex_r = rot @ wo_ex, wv_ex @ rot.T
        wo_co_r, wv_co_r = rot @ wo_co, wv_co @ rot.T

        u_out_r = cartridge_output_subspace(wg_r, wu_r, wd_r, rank=rank)["basis"]
        v_ex_r = composed_ov_input_subspace(wo_ex_r, wv_ex_r, rank=rank, n_heads=n_heads, n_kv_heads=n_kv)["basis"]
        v_co_r = composed_ov_input_subspace(wo_co_r, wv_co_r, rank=rank, n_heads=n_heads, n_kv_heads=n_kv)["basis"]
        self.assertAlmostEqual(mean_squared_principal_cosine(u_out_r, v_ex_r), m_ex, places=10)
        self.assertAlmostEqual(mean_squared_principal_cosine(u_out_r, v_co_r), m_co, places=10)

        # Summed OV mode and full_block_read_subspace also work and return orthonormal bases
        v_sum = composed_ov_input_subspace(wo_ex, wv_ex, rank=rank, n_heads=n_heads, n_kv_heads=n_kv, mode="summed_ov")["basis"]
        v_full = full_block_read_subspace([wv_ex], [wg, wu], rank=rank)["basis"]
        self.assertLess(np.max(np.abs(v_sum.T @ v_sum - np.eye(rank))), 1e-10)
        self.assertLess(np.max(np.abs(v_full.T @ v_full - np.eye(rank))), 1e-10)

        # Predict helper reports analytic null = rank / d_model and matches empirical Haar null closely
        pred = predict_cartridge_timing_subspace(wg, wu, wd, v_ex, v_co, rank=rank, n_random_trials=256, seed=11)
        self.assertAlmostEqual(pred["analytic_null_mspc"], rank / d_model, places=8)
        self.assertAlmostEqual(pred["random_exit_mspc_mean"], rank / d_model, delta=0.025)

    def test_evaluate_timing_predictor_detects_monotone_signal(self) -> None:
        preds = {
            f"c{i}": {"exit_minus_core": float(i) * 0.01, "output_erank": float(5 - i), "random_diff_mean": 0.0}
            for i in range(6)
        }
        obs = {f"c{i}": float(i) * 0.1 for i in range(6)}
        ev = evaluate_timing_predictor(preds, obs, n_permutations=500, seed=3)
        self.assertAlmostEqual(ev["predictors"]["exit_minus_core"]["spearman_rho"], 1.0, places=6)
        self.assertLess(ev["predictors"]["exit_minus_core"]["perm_p_one_sided_pos"], 0.01)
        self.assertAlmostEqual(ev["predictors"]["output_erank"]["spearman_rho"], -1.0, places=6)

        # P0-11: zero cartridge must be flagged unidentifiable (not exit_mspc == 1.0!)
        z4 = np.zeros((4, 4), dtype=np.float64)
        e1 = np.array([[1.0], [0.0], [0.0], [0.0]])
        e2 = np.array([[0.0], [1.0], [0.0], [0.0]])
        pred_z = predict_cartridge_timing_subspace(z4, z4, z4, e1, e2, rank=1)
        self.assertFalse(pred_z["identifiable"])
        self.assertIsNone(pred_z["exit_mspc"])
        self.assertIsNone(pred_z["z_diff_vs_random"])
        # P0-R2: degenerate singular boundary (I_4 at rank=1) flagged unidentifiable; P1-R6: evaluator handles cleanly
        i4 = np.eye(4, dtype=np.float64)
        pred_deg = predict_cartridge_timing_subspace(i4, i4, i4, e1, e2, rank=1)
        self.assertFalse(pred_deg["identifiable"])
        self.assertEqual(pred_deg["reason"], "spectral_boundary_degenerate")
        with self.assertRaises(ValueError):
            evaluate_timing_predictor({"a": pred_z, "b": pred_deg, "c": pred_z}, {"a": 1.0, "b": 2.0, "c": 3.0})
        # Pass-3 P1-3 & P1-4: propagate unidentifiable OV dict & filter single None prediction without dropping valid features
        pred_ov_deg = predict_cartridge_timing_subspace(
            np.diag([4.0, 3.0, 2.0, 1.0]), np.eye(4), np.eye(4),
            {"basis": e1, "identifiable": False}, {"basis": e2, "identifiable": True}, rank=1,
        )
        self.assertFalse(pred_ov_deg["identifiable"])
        ev_mix = evaluate_timing_predictor(
            {"a": {"exit_minus_core": 0.1}, "b": {"exit_minus_core": 0.2}, "c": {"exit_minus_core": 0.3}, "bad": {"exit_minus_core": None}},
            {"a": 1.0, "b": 2.0, "c": 3.0, "bad": 4.0}, n_permutations=50,
        )
        self.assertEqual(ev_mix["n_excluded"], 1)
        self.assertAlmostEqual(ev_mix["predictors"]["exit_minus_core"]["spearman_rho"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
