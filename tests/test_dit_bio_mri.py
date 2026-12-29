# Depends on: __future__, unittest, numpy, scry.dit_bio_mri.
# Provides: Pure-CPU unit tests verifying Q^T K symmetry fraction, compact-QR OV copy/anti-copy traces, DiT attn2->attn1 coupling, depth reuse, and head-score AUROC alignment.
"""Pure-CPU unit tests for scry.dit_bio_mri."""

from __future__ import annotations

import unittest

import numpy as np

from scry import dit_bio_mri as DB


class TestDitBioMri(unittest.TestCase):
    def test_qk_symmetry_fraction_exact_bounds(self) -> None:
        rng = np.random.default_rng(3)
        q = rng.standard_normal((8, 32))
        _, _, sym_same = DB.qk_symmetry_fraction(q, q)
        self.assertAlmostEqual(sym_same, 1.0, places=12)

        # Skew-symmetric M = Q^T K has exact 0.0 symmetry fraction
        u, _ = np.linalg.qr(rng.standard_normal((32, 8)))
        q_sk = u.T
        j_skew = np.zeros((8, 8))
        for i in range(0, 8, 2):
            j_skew[i, i + 1] = 1.0
            j_skew[i + 1, i] = -1.0
        k_sk = j_skew @ u.T
        _, _, sym_skew = DB.qk_symmetry_fraction(q_sk, k_sk)
        self.assertAlmostEqual(sym_skew, 0.0, places=12)

    def test_mha_trace_and_head_score_auroc(self) -> None:
        rng = np.random.default_rng(17)
        d, nh, hd = 32, 4, 8
        wq = np.zeros((nh * hd, d))
        wk = np.zeros((nh * hd, d))
        wv = np.zeros((nh * hd, d))
        wo = np.zeros((d, nh * hd))
        for h in range(nh):
            sl = slice(h * hd, (h + 1) * hd)
            wv[sl, sl] = np.eye(hd)
            wo[sl, sl] = (1.0 if h < 2 else -1.0) * np.eye(hd)
            if h == 0:
                # Plant symmetric contact head at head 0
                q0 = rng.standard_normal((hd, d))
                wq[sl], wk[sl] = q0, q0
            else:
                wq[sl], wk[sl] = rng.standard_normal((hd, d)), rng.standard_normal((hd, d))

        summary, rows, ov_sk, qk_sk = DB.analyze_mha_symmetry_and_trace(wq, wk, wv, wo, nh, hd)
        self.assertEqual(summary["n_copy_gt005"], 2)
        self.assertEqual(summary["n_anti_lt_m005"], 2)
        self.assertAlmostEqual(rows[0]["qk_sym_frac"], 1.0, places=6)

        target_w = np.array([10.0, 0.1, 0.05, 0.02])
        au = DB.audit_head_score_alignment(rows, target_w)
        self.assertAlmostEqual(au["qk_sym_frac"]["auroc_top10pct"], 1.0, places=6)

        reuse = DB.depth_reuse_summary([ov_sk, ov_sk.copy()], [qk_sk, qk_sk.copy()])
        self.assertAlmostEqual(reuse["max_layer_pair_ov_cos"], 1.0, places=4)
        self.assertAlmostEqual(reuse["max_layer_pair_qk_cos"], 1.0, places=4)

    def test_cross_attn_coupling_planted_subspace(self) -> None:
        rng = np.random.default_rng(29)
        d = 64
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        u_txt, u_orth = q[:, :8], q[:, 8:16]
        wo_cross = u_txt @ rng.standard_normal((8, 16))
        wo_self = u_orth @ rng.standard_normal((8, 16))
        wq_self = rng.standard_normal((16, 8)) @ u_txt.T
        wk_self = rng.standard_normal((16, 8)) @ u_orth.T
        wv_self = rng.standard_normal((16, 8)) @ u_orth.T
        cp = DB.analyze_cross_attn_coupling(wo_cross, wq_self, wk_self, wv_self, wo_self, rank=8)
        self.assertGreater(cp["attn2_to_attn1_QKV_enr"][0], 7.5)
        self.assertLess(cp["attn2_to_attn1_QKV_enr"][1], 1e-6)


if __name__ == "__main__":
    unittest.main()
