# Depends on: __future__, unittest, numpy, scry.mtp_mri.
# Provides: Pure-CPU unit tests verifying zero-data MTP head geometry, transplant drift, 24-element Sinkhorn mHC, and S_4 equivariance.
"""Pure-CPU unit tests for scry.mtp_mri."""

from __future__ import annotations

import unittest

import numpy as np

from scry import mtp_mri as M


class TestMtpMri(unittest.TestCase):
    def test_fc_dual_bus_orthogonality_and_energy(self) -> None:
        rng = np.random.default_rng(1)
        d = 64
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        u_emb_out, u_hid_out = q[:, :16], q[:, 16:32]
        u_we, u_l63 = q[:, 32:48], q[:, 48:64]
        w_emb = (u_emb_out @ rng.standard_normal((16, 16)) @ u_we.T) * 1.0
        w_hid = (u_hid_out @ rng.standard_normal((16, 16)) @ u_l63.T) * 3.0
        w_fc = np.concatenate([w_emb, w_hid], axis=1)
        rep = M.analyze_fc_dual_bus(w_fc, np.zeros(d), np.zeros(d), {"W_E": u_we, "L63": u_l63})
        self.assertGreater(rep["folded_energy_split"]["hid_frac"], 0.85)
        self.assertGreater(rep["W_emb_in_enrichment"]["W_E"], 3.5)
        self.assertGreater(rep["W_hid_in_enrichment"]["L63"], 3.5)
        self.assertLess(rep["W_hid_in_enrichment"]["W_E"], 1e-6)

    def test_gated_attn_copy_vs_anticopy_signs(self) -> None:
        d, nh, nkv, hd = 32, 4, 2, 8
        wq = np.zeros((2 * nh * hd, d))
        wk = np.eye(nkv * hd, d)
        wv = np.zeros((nkv * hd, d))
        wo = np.zeros((d, nh * hd))
        for kv in range(nkv):
            wv[kv * hd : (kv + 1) * hd, kv * hd : (kv + 1) * hd] = np.eye(hd)
        for h in range(nh):
            kv = h // (nh // nkv)
            sign = 1.0 if h < 2 else -1.0
            wo[kv * hd : (kv + 1) * hd, h * hd : (h + 1) * hd] = sign * np.eye(hd)
        rep = M.analyze_gated_attn_block(wq, wk, wv, wo, np.zeros(hd), np.zeros(hd), np.zeros(d), hd, {})
        self.assertEqual(rep["n_copy_heads_gt005"], 2)
        self.assertEqual(rep["n_anticopy_heads_lt_m005"], 2)
        self.assertAlmostEqual(rep["ov_tr_norm_per_head"][0], 1.0, places=4)
        self.assertAlmostEqual(rep["ov_tr_norm_per_head"][2], -1.0, places=4)

    def test_mhc_24_and_s4_equivariance(self) -> None:
        h_eq = 0.7 * np.eye(4) + 0.1 * (np.ones((4, 4)) - np.eye(4))
        rep = M.analyze_s4_mhc_equivariance(h_eq)
        self.assertAlmostEqual(rep["s4_equivariance_frac"], 1.0, places=5)
        self.assertAlmostEqual(rep["cross_irrep_leak_frac"], 0.0, places=5)

        logits = 3.0 * np.eye(4)
        vec24 = np.concatenate([np.ones(4), np.full(4, 0.5), logits.reshape(-1)])
        m24 = M.analyze_mhc_base_24(vec24)
        self.assertEqual(m24["layout"], "pre4_post4_h16")
        self.assertAlmostEqual(m24["s4_equivariance_frac"], 1.0, places=5)
        self.assertAlmostEqual(sum(m24["h_res_sinkhorn_diag"]) / 4.0, m24["diag_mean"], places=3)

    def test_transplant_drift_and_vocab_cka(self) -> None:
        rng = np.random.default_rng(42)
        d = 64
        w_hid = rng.standard_normal((d, d))
        wb = rng.standard_normal((d, 32))
        wd = wb + 0.01 * rng.standard_normal((d, 32))
        td = M.analyze_transplant_drift(w_hid, {"o_proj": wb}, {"o_proj": wd}, np.zeros(d), np.full(d, 0.005))
        self.assertLess(td["per_matrix"]["o_proj"]["rel_bulk_pct"], 2.0)
        self.assertGreater(td["final_norm_cos"], 0.999)

        a = rng.standard_normal((128, 32))
        q, _ = np.linalg.qr(rng.standard_normal((64, 32)))
        b = a @ q.T
        rep = M.analyze_vocab_gram_alignment(a, b)
        self.assertGreater(rep["linear_cka"], 0.9999)
        self.assertGreater(rep["gram_pearson"], 0.9999)


if __name__ == "__main__":
    unittest.main()
