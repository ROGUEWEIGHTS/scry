# Depends on: __future__, time, unittest, numpy, scry.head_controls.
# Provides: Pure-CPU unit tests certifying stratified multi-feature head-control partitioning (`partition_head_controls`, `evaluate_head_control_split`, `benchmark_head_control_methods`) including 8-head scalar exact parity, strict GQA KV-group + RoPE/NoPE stratification, joint OV-norm + copy/anti-copy trace balancing, and fast scalability up to 64 heads.
"""Pure-CPU unit tests for scry.head_controls (stratified multi-feature matched head controls)."""

from __future__ import annotations

import time
import unittest

import numpy as np

from scry.head_controls import (
    benchmark_head_control_methods,
    evaluate_head_control_split,
    partition_head_controls,
)


class TestHeadControls(unittest.TestCase):
    def test_scalar_eight_head_dealing_and_exact_optimum(self) -> None:
        weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        deal = partition_head_controls(weights, method="dealing")
        exact = partition_head_controls(weights, method="exact")
        self.assertEqual(deal["method_used"], "dealing")
        self.assertEqual(exact["method_used"], "exact")
        self.assertAlmostEqual(deal["fit_metrics"]["ov_fro_rel_imbalance"], 4.0 / 36.0, places=6)
        self.assertEqual(exact["fit_metrics"]["ov_fro_rel_imbalance"], 0.0)

        bench = benchmark_head_control_methods(weights, weights)
        self.assertGreater(bench["random"]["ov_fro_rel_imbalance"], bench["dealing"]["ov_fro_rel_imbalance"])
        self.assertEqual(bench["matched"]["ov_fro_rel_imbalance"], 0.0)
        self.assertEqual(bench["oracle"]["ov_fro_rel_imbalance"], 0.0)

    def test_stratified_gqa_and_rope_constraints_exact(self) -> None:
        rng = np.random.default_rng(17)
        ov_fro = rng.uniform(0.6, 1.8, size=16)
        ov_tr = rng.uniform(-0.3, 0.3, size=16)
        kv_groups = [h // 4 for h in range(16)]
        is_rope = [(h % 2 == 0) for h in range(16)]

        res = partition_head_controls(ov_fro, ov_tr=ov_tr, kv_groups=kv_groups, is_rope=is_rope)
        m = res["fit_metrics"]
        self.assertTrue(m["exact_stratified"])
        self.assertEqual(m["kv_group_l1_mismatch"], 0)
        self.assertEqual(m["rope_mismatch"], 0)
        self.assertEqual(len(res["group_a"]), 8)
        self.assertEqual(len(res["group_b"]), 8)

    def test_joint_ov_trace_matching_prevents_copy_sign_confounding(self) -> None:
        # Four identical-norm copy heads (+0.4) and four identical-norm anti-copy heads (-0.4).
        # Scalar OV-norm matching cannot tell them apart; joint (ov_fro, ov_tr) must split 2+2.
        ov_fro = [1.001, 1.001, 1.001, 1.001, 1.000, 1.000, 1.000, 1.000]
        ov_tr = [0.4, 0.4, 0.4, 0.4, -0.4, -0.4, -0.4, -0.4]
        res = partition_head_controls(ov_fro, ov_tr=ov_tr, method="exact")
        self.assertLess(res["fit_metrics"]["ov_fro_rel_imbalance"], 1e-3)
        self.assertEqual(res["fit_metrics"]["ov_tr_abs_diff"], 0.0)
        self.assertEqual(res["fit_metrics"]["ov_tr_rel_imbalance"], 0.0)

    def test_scales_cleanly_to_24_and_64_heads_with_gqa(self) -> None:
        rng = np.random.default_rng(2026)
        t0 = time.perf_counter()
        for n_heads, n_kv in ((24, 6), (64, 8)):
            ov_fro = rng.lognormal(mean=0.0, sigma=0.25, size=n_heads)
            ov_tr = rng.normal(0.0, 0.15, size=n_heads)
            kv_groups = [h // (n_heads // n_kv) for h in range(n_heads)]
            is_rope = [(h % 4) != 3 for h in range(n_heads)]
            res = partition_head_controls(ov_fro, ov_tr=ov_tr, kv_groups=kv_groups, is_rope=is_rope)
            m = res["fit_metrics"]
            self.assertEqual(m["kv_group_l1_mismatch"], 0)
            self.assertEqual(m["rope_mismatch"], 0)
            self.assertLess(m["ov_fro_rel_imbalance"], 0.05)
            self.assertLess(m["ov_tr_rel_imbalance"], 0.10)
        self.assertLess(time.perf_counter() - t0, 1.0)

    def test_odd_stratum_sizes_and_input_validation(self) -> None:
        # Two strata of size 3 (total 6 heads) -> each stratum split 2/1 with equal 3/3 global size.
        res = partition_head_controls([1.0, 2.0, 3.0, 1.5, 2.5, 3.5], strata=["a", "a", "a", "b", "b", "b"])
        self.assertEqual(len(res["group_a"]), 3)
        self.assertEqual(len(res["group_b"]), 3)
        with self.assertRaises(ValueError):
            partition_head_controls([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            evaluate_head_control_split([0, 1], [1, 2], [1.0, 2.0, 3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
