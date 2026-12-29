# Depends on: __future__, unittest, numpy, scry.base_registry.
# Provides: Pure-CPU unit tests verifying compact base-index serialization (`wu_sketch` preserving Gram CKA > 0.99 under O(D) rotation) and exact blind identification of rotated/perturbed child models.
"""Pure-CPU unit tests for scry.base_registry."""

from __future__ import annotations

import unittest

import numpy as np

from scry import base_registry as BR


class TestBaseRegistry(unittest.TestCase):
    def test_serialize_and_identify_rotated_child(self) -> None:
        rng = np.random.default_rng(123)
        sp_a = np.sort(np.exp(-np.linspace(0.0, 2.0, 32)))[::-1]; sp_a /= np.linalg.norm(sp_a)
        sp_b = np.sort(np.exp(-np.linspace(0.0, 4.5, 32)))[::-1]; sp_b /= np.linalg.norm(sp_b)
        ov_a = np.sort(rng.uniform(-0.2, 0.3, size=16))
        ov_b = np.sort(rng.uniform(-0.5, 0.0, size=16))
        # Full-rank isotropic W_U (hardest realistic case!) to prove matched-rank Gram sketch hits CKA > 0.99
        wu_a = rng.standard_normal((96, 64))
        wu_b = rng.standard_normal((96, 64))

        rec_a = BR.serialize_fingerprint({"repo": "Org/Base-A", "spectra": {"probe_0_o": sp_a}, "ov_signs": {"probe_0": ov_a}, "swiglu": {}, "wu_rows": wu_a})
        rec_b = BR.serialize_fingerprint({"repo": "Org/Base-B", "spectra": {"probe_0_o": sp_b}, "ov_signs": {"probe_0": ov_b}, "swiglu": {}, "wu_rows": wu_b})
        idx = [BR.deserialize_fingerprint(rec_a), BR.deserialize_fingerprint(rec_b)]

        # Apply arbitrary O(64) rotation + tiny fine-tune noise to Base-A!
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        q_fp = {
            "repo": "Anon/Mystery-Model",
            "spectra": {"probe_0_o": sp_a},
            "ov_signs": {"probe_0": ov_a + 1e-4},
            "swiglu": {},
            "wu_rows": (wu_a @ q + 0.005 * rng.standard_normal((96, 64))).astype(np.float32),
        }
        res = BR.identify_fingerprint(q_fp, idx)
        self.assertEqual(res["best_match"]["base_repo"], "Org/Base-A")
        self.assertTrue(res["best_match"]["same_base"])
        self.assertEqual(res["best_match"]["lineage_tier"], "direct_derivative")
        self.assertGreater(res["best_match"]["wu_cka"], 0.99)

    def test_degenerate_identity_gram_strict_od_invariance_and_empty_abstain(self) -> None:
        rng = np.random.default_rng(7)
        w_eye = np.eye(64, dtype=np.float32)
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        rec_a = BR.serialize_fingerprint({"repo": "Org/Eye", "spectra": {}, "ov_signs": {}, "swiglu": {}, "wu_rows": w_eye})
        idx = [BR.deserialize_fingerprint(rec_a)]
        res = BR.identify_fingerprint({"repo": "Anon/EyeRot", "spectra": {}, "ov_signs": {}, "swiglu": {}, "wu_rows": (w_eye @ q).astype(np.float32)}, idx)
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["best_match"]["same_base"])
        self.assertGreater(res["best_match"]["wu_cka"], 0.99999)
        self.assertGreater(res["best_match"]["wu_pearson"], 0.9999)

        res_empty = BR.identify_fingerprint({"repo": "Anon/Empty", "spectra": {}, "ov_signs": {}, "swiglu": {}}, idx)
        self.assertEqual(res_empty["status"], "insufficient_evidence")
        self.assertIsNone(res_empty["best_match"])


if __name__ == "__main__":
    unittest.main()
