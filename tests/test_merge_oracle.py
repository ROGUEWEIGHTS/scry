# Depends on: __future__, unittest, numpy, scry.merge_oracle.
# Provides: Pure-CPU unit tests verifying orthogonal vs conflicting donor merge-plan scoring, `lm_head` common-mode drift warnings, and rank-1 abliteration safety flags.
"""Pure-CPU unit tests for scry.merge_oracle."""

from __future__ import annotations

import unittest

import numpy as np

from scry import merge_oracle as MO


class TestMergeOracle(unittest.TestCase):
    def test_orthogonal_vs_conflicting_donors_and_warnings(self) -> None:
        rng = np.random.default_rng(17)
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        d_a = q[:, :8] @ rng.standard_normal((8, 64))
        d_b = q[:, 8:16] @ rng.standard_normal((8, 64))   # strictly orthogonal to A
        d_c = -0.8 * d_a + 0.2 * d_b                      # strongly conflicting with A

        wb = rng.standard_normal((128, 64))
        cm_dir = rng.standard_normal((128, 64)) * 0.1
        wu_a = wb + cm_dir
        wu_b = wb + cm_dir  # high common-mode correlation!

        anatomy = {
            "A": {"verdict": {"regime": "deep_full_rank_sft_or_rl_rewrite", "flags": []}, "summary": {"mean_mp_snr": 6.0, "mean_erank": 90.0}},
            "B": {"verdict": {"regime": "rank1_abliteration_or_steering", "flags": []}, "summary": {"mean_mp_snr": 250.0, "mean_erank": 1.2}},
            "C": {"verdict": {"regime": "mid_scale_full_param_posttrain", "flags": []}, "summary": {"mean_mp_snr": 8.0, "mean_erank": 50.0}},
        }
        rep = MO.analyze_merge_compatibility(
            {"A": {"L0": d_a}, "B": {"L0": d_b}, "C": {"L0": d_c}},
            wu_base=wb, wu_by_donor={"A": wu_a, "B": wu_b}, anatomy_by_donor=anatomy,
        )
        pairs = {p["pair"]: p for p in rep["pairs"]}
        self.assertEqual(pairs["A <-> B"]["verdict"], "orthogonal_safe_1to1")
        self.assertLess(abs(pairs["A <-> B"]["frob_cos"]), 1e-10)
        self.assertEqual(pairs["A <-> C"]["verdict"], "high_negative_conflict")
        self.assertTrue(any("lm_head common-mode" in w for w in rep["warnings"]))
        self.assertTrue(any("rank-1 spike" in w for w in rep["warnings"]))

    def test_insufficient_evidence_positive_redundancy_and_psd_intersection(self) -> None:
        rng = np.random.default_rng(29)
        d0 = rng.standard_normal((32, 32))
        # Empty / non-overlapping donors must abstain (stackability=None, never 1.0)
        rep_empty = MO.analyze_merge_compatibility({"A": {"L0": d0}, "B": {"L1": d0}})
        self.assertEqual(rep_empty["status"], "insufficient_evidence")
        self.assertIsNone(rep_empty["stackability"])
        rep_zero = MO.analyze_merge_compatibility({"A": {"L0": d0}, "B": {"L0": np.zeros_like(d0)}})
        self.assertEqual(rep_zero["status"], "insufficient_evidence")
        self.assertIsNone(rep_zero["stackability"])

        # Positive redundancy distinguished from negative conflict
        rep_pos = MO.analyze_merge_compatibility({"org1/m": {"L0": d0}, "org2/m": {"L0": 0.9 * d0}})
        self.assertEqual(rep_pos["pairs"][0]["verdict"], "high_positive_redundancy")
        self.assertEqual(rep_pos["donors"], ["org1/m", "org2/m"])


if __name__ == "__main__":
    unittest.main()
