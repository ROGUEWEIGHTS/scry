# Depends on: __future__, math, unittest, numpy, scry.attention_reuse_mri.
# Provides: Pure-CPU FP64 unit tests for `scry.attention_reuse_mri` certifying exact chunk recombination with single Softmax1 sink, Jensen non-negativity of missed log-mass, Taylor agreement with `0.5*Var_p(delta)` and `Cov_p(v,delta)`, winner-miss detection, and layer predictor controls.
"""Unit tests for pure-CPU FP64 `scry.attention_reuse_mri`."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry.attention_reuse_mri import (
    analyze_chunk_reuse_step,
    build_chunk_summaries,
    evaluate_layer_reuse_predictors,
    partition_distant_chunks,
    recombine_exact_chunks,
    summarize_layer_reuse_steps,
)


def _dense_attention_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    sink_logit: np.ndarray | None = None,
) -> np.ndarray:
    n_q, d_k = q.shape
    h_kv = k.shape[0]
    k_e = np.repeat(k, n_q // h_kv, axis=0)
    v_e = np.repeat(v, n_q // h_kv, axis=0)
    scores = np.einsum("hld,hd->hl", k_e, q) / math.sqrt(d_k)
    if sink_logit is not None:
        s = np.asarray(sink_logit, dtype=np.float64).reshape(n_q, 1)
        scores_all = np.concatenate([scores, s], axis=1)
        scores_all -= np.max(scores_all, axis=1, keepdims=True)
        w = np.exp(scores_all)
        w = (w / np.sum(w, axis=1, keepdims=True))[:, :-1]
    else:
        scores -= np.max(scores, axis=1, keepdims=True)
        w = np.exp(scores)
        w = w / np.sum(w, axis=1, keepdims=True)
    return np.einsum("hl,hld->hd", w, v_e)


class TestAttentionReuseMRI(unittest.TestCase):
    def test_exact_chunk_recombination_partial_chunks_short_prefix_and_single_sink(self) -> None:
        rng = np.random.default_rng(7)
        n_q, n_kv, d = 8, 2, 16
        q = rng.normal(size=(n_q, d))
        sink = rng.normal(loc=0.5, scale=0.8, size=(n_q,))

        for n_dist, n_near, g in ((0, 5, 32), (3, 4, 32), (71, 64, 16), (129, 1, 64)):
            k_dist = rng.normal(size=(n_kv, n_dist, d))
            v_dist = rng.normal(size=(n_kv, n_dist, d))
            k_near = rng.normal(size=(n_kv, n_near, d))
            v_near = rng.normal(size=(n_kv, n_near, d))
            chunks = partition_distant_chunks(n_dist, g)
            y_chunk = recombine_exact_chunks(
                q, k_dist, v_dist, chunks, k_near=k_near, v_near=v_near, sink_logit=sink,
            )
            k_all = np.concatenate([k_dist, k_near], axis=1)
            v_all = np.concatenate([v_dist, v_near], axis=1)
            y_dense = _dense_attention_fp64(q, k_all, v_all, sink_logit=sink)
            self.assertLess(float(np.max(np.abs(y_chunk - y_dense))), 1e-12)

            # Verify Softmax1 sink is counted ONCE (not per-chunk!): huge sink drives output -> 0
            y_big_sink = recombine_exact_chunks(
                q, k_dist, v_dist, chunks, k_near=k_near, v_near=v_near, sink_logit=np.full((n_q,), 40.0),
            )
            self.assertLess(float(np.max(np.abs(y_big_sink))), 1e-10)

    def test_zero_query_shift_gives_exact_zero_error_and_common_shift_is_harmless(self) -> None:
        rng = np.random.default_rng(11)
        n_q, n_kv, d = 4, 2, 16
        q0 = rng.normal(size=(n_q, d))
        k_dist = rng.normal(size=(n_kv, 64, d))
        v_dist = rng.normal(size=(n_kv, 64, d))
        chunks = partition_distant_chunks(64, 8)
        res0 = analyze_chunk_reuse_step(q0, q0, k_dist, v_dist, chunks)
        self.assertAlmostEqual(res0["missed_log_mass_mean"], 0.0, places=14)
        self.assertAlmostEqual(res0["half_var_delta_mean"], 0.0, places=14)
        self.assertAlmostEqual(res0["cov_v_delta_norm_mean"], 0.0, places=14)
        self.assertAlmostEqual(res0["winner_miss_rate"], 0.0, places=14)
        self.assertLess(res0["rel_err_rolm_combined"], 1e-13)

        # Constant keys inside each chunk -> common score shift delta_j = const -> missed_log_mass == 0, Cov == 0!
        k_const = np.repeat(rng.normal(size=(n_kv, 8, d)), 8, axis=1)
        q1 = q0 + 1.5 * rng.normal(size=(n_q, d))
        res_c = analyze_chunk_reuse_step(q0, q1, k_const, v_dist, chunks)
        self.assertLess(res_c["missed_log_mass_mean"], 1e-12)
        self.assertLess(res_c["half_var_delta_mean"], 1e-12)
        self.assertLess(res_c["cov_v_delta_norm_mean"], 1e-12)
        self.assertAlmostEqual(res_c["winner_miss_rate"], 0.0, places=14)
        self.assertLess(res_c["rel_err_mass_only"], 1e-12)
        self.assertGreater(res_c["rel_err_frozen"], 0.01)

    def test_taylor_asymptotics_small_dq_and_hidden_winner_miss(self) -> None:
        rng = np.random.default_rng(23)
        n_q, n_kv, d = 6, 3, 24
        q0 = rng.normal(size=(n_q, d))
        dq_unit = rng.normal(size=(n_q, d))
        k_dist = rng.normal(size=(n_kv, 96, d))
        v_dist = rng.normal(size=(n_kv, 96, d))
        chunks = partition_distant_chunks(96, 12)
        # Small perturbation: missed_log_mass ~ 0.5*Var_p(delta) and exact_drift ~ Cov_p(v, delta)
        eps = 1e-3
        res = analyze_chunk_reuse_step(q0, q0 + eps * dq_unit, k_dist, v_dist, chunks)
        self.assertGreater(res["missed_log_mass_mean"], 0.0)
        ratio = res["half_var_delta_mean"] / res["missed_log_mass_mean"]
        self.assertAlmostEqual(ratio, 1.0, places=2)
        self.assertGreater(res["content_taylor_cos_mean"], 0.999)
        self.assertAlmostEqual(res["cov_v_delta_norm_mean"] / res["exact_content_drift_mean"], 1.0, places=2)

        # Hidden winner inside a dispersed chunk: anchor favors chunk 0, key 7 in chunk 1 has tiny anchor p0
        k_hid = np.zeros((1, 8, 4), dtype=np.float64)
        k_hid[0, 0:4, 0] = 2.0  # chunk 0 aligned with e0
        k_hid[0, 4:7, 0] = 0.5
        k_hid[0, 7, 0] = -4.0   # suppressed under q_anchor -> tiny anchor p0!
        k_hid[0, 7, 1] = 8.0    # hidden key aligned with e1
        v_hid = rng.normal(size=(1, 8, 4))
        q_anchor = np.array([[2.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        q_new = np.array([[2.0, 4.0, 0.0, 0.0]], dtype=np.float64)
        res_h = analyze_chunk_reuse_step(q_anchor, q_new, k_hid, v_hid, [(0, 4), (4, 8)])
        self.assertAlmostEqual(res_h["winner_miss_rate"], 1.0, places=12)
        self.assertGreater(res_h["missed_log_mass_weighted"], 1.0)
        self.assertGreater(res_h["winner_log_mass_gap_mean"], 1.0)

        # Verify build_chunk_summaries keys & shapes
        summ = build_chunk_summaries(q0, k_dist, v_dist, chunks)
        self.assertEqual(summ["ell"].shape, (n_q, 12))
        self.assertEqual(summ["o"].shape, (n_q, 12, d))
        self.assertEqual(summ["g"].shape, (n_q, 12, d))

    def test_layer_summary_and_predictor_controls(self) -> None:
        s1 = {
            "query_cosine_mean": 0.95, "query_rel_drift_mean": 0.2,
            "missed_log_mass_mean": 0.01, "missed_log_mass_weighted": 0.02,
            "half_var_delta_mean": 0.01, "half_var_delta_weighted": 0.02,
            "cov_v_delta_norm_mean": 0.03, "cov_v_delta_norm_weighted": 0.04,
            "exact_content_drift_mean": 0.03, "exact_content_drift_weighted": 0.04,
            "content_taylor_cos_mean": 0.99, "winner_miss_rate": 0.1,
            "winner_log_mass_gap_mean": 0.05, "rel_err_frozen": 0.3,
            "rel_err_mass_only": 0.1, "rel_err_winner_only": 0.2, "rel_err_rolm_combined": 0.05,
        }
        agg = summarize_layer_reuse_steps([s1, s1])
        self.assertEqual(agg["n_samples"], 2)
        self.assertAlmostEqual(agg["rel_err_rolm_combined"], 0.05, places=12)
        self.assertAlmostEqual(agg["rel_err_rolm_combined_se"], 0.0, places=12)

        recs = [
            {"layer_idx": 0, "rel_err_rolm_combined": 0.08, "rope_excess": 0.005, "has_nope_tap": True, "v_lambda": 0.02},
            {"layer_idx": 1, "rel_err_rolm_combined": 0.06, "rope_excess": 0.001, "has_nope_tap": False, "v_lambda": 0.01},
            {"layer_idx": 2, "rel_err_rolm_combined": 0.03, "rope_excess": 0.012, "has_nope_tap": True, "v_lambda": 0.12},
            {"layer_idx": 3, "rel_err_rolm_combined": 0.11, "rope_excess": -0.002, "has_nope_tap": False, "v_lambda": 0.05},
        ]
        ev = evaluate_layer_reuse_predictors(recs, seed=3, n_shuffles=50)
        self.assertTrue(ev["core2_vs_core3"]["a_more_tolerant"])
        self.assertTrue(ev["matched_nope_core2_vs_core0"]["a_more_tolerant"])
        self.assertFalse(ev["matched_plain_core3_vs_core1"]["a_more_tolerant"])
        self.assertAlmostEqual(ev["spearman_with_error"]["neg_rope_excess"], 0.8, places=4)

        # P1-09: underflow-safe exact attention reference when anchor p0 underflows
        q0_u = np.array([[1.0]], dtype=np.float64)
        q1_u = np.array([[-1.0]], dtype=np.float64)
        k_u = np.array([[[0.0], [-1000.0]]], dtype=np.float64)
        v_u = np.array([[[1.0], [2.0]]], dtype=np.float64)
        res_u = analyze_chunk_reuse_step(q0_u, q1_u, k_u, v_u, [(0, 2)])
        self.assertAlmostEqual(res_u["rel_err_frozen"], 0.5, places=6)
        # P1-10: empty distant + None near returns zeros cleanly
        y_empty = recombine_exact_chunks(np.ones((2, 4)), np.zeros((2, 0, 4)), np.zeros((2, 0, 6)), [])
        self.assertEqual(y_empty.shape, (2, 6))


if __name__ == "__main__":
    unittest.main()
