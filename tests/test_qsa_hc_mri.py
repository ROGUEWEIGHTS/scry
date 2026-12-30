# Depends on: __future__, unittest, numpy, scry.{forensics_cli,qsa_hc_mri}.
# Provides: Pure-CPU unit tests certifying O(D) gauge invariance and exact bus/indexer/PLE/sphere math in `scry.qsa_hc_mri` plus MoE fallback in `scry.forensics_cli`.
"""Unit tests for `scry.qsa_hc_mri` and MoE forensics support."""

from __future__ import annotations

import unittest

import numpy as np

from scry.forensics_cli import _diff_keys, build_lineage_fingerprint_from_tensors
from scry.qsa_hc_mri import (
    analyze_embedding_sphere,
    analyze_gated_hc_bus,
    analyze_ple_static_bus,
    analyze_qsa_sparse_indexer,
)


class TestQsaHcMri(unittest.TestCase):
    def test_sparse_indexer_od_invariance_and_symmetry(self) -> None:
        rng = np.random.default_rng(11)
        d, dh, nh, nkv = 64, 16, 4, 1
        # Symmetric head 0 (Q0 == K0), skew-like head 1, random heads 2..3
        k_base = rng.standard_normal((dh, d))
        q0 = k_base.copy()
        q1 = rng.standard_normal((dh, d))
        q2 = rng.standard_normal((dh, d))
        q3 = rng.standard_normal((dh, d))
        idx_w = np.vstack([q0, q1, q2, q3, k_base])
        q_ln = np.zeros(dh)
        k_ln = np.zeros(dh)
        wq_full = rng.standard_normal((8 * 32, d))
        wk_full = rng.standard_normal((2 * 32, d))
        wv_full = rng.standard_normal((2 * 32, d))
        u_we, _ = np.linalg.qr(rng.standard_normal((d, 16)))

        r1 = analyze_qsa_sparse_indexer(
            idx_w, q_ln, k_ln, wq_full, wk_full, wv_full, 32, {"W_E": u_we},
            n_idx_heads=nh, n_idx_kv=nkv, idx_head_dim=dh,
        )
        # Head 0 has Q == K -> M = K^T K is strictly symmetric (sym_frac == 1.0)!
        self.assertAlmostEqual(r1["head_qk_sym_frac"][0], 1.0, places=5)

        # Orthogonal rotation O(D) must preserve symmetry, erank, Frobenius, and alignment!
        rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
        r2 = analyze_qsa_sparse_indexer(
            idx_w @ rot, q_ln, k_ln, wq_full @ rot, wk_full @ rot, wv_full @ rot, 32,
            {"W_E": rot.T @ u_we},
            n_idx_heads=nh, n_idx_kv=nkv, idx_head_dim=dh,
        )
        for h in range(nh):
            self.assertAlmostEqual(r1["head_qk_sym_frac"][h], r2["head_qk_sym_frac"][h], places=5)
            self.assertAlmostEqual(r1["head_qk_erank"][h], r2["head_qk_erank"][h], places=2)
            self.assertAlmostEqual(r1["head_qk_fro"][h], r2["head_qk_fro"][h], places=4)
        self.assertAlmostEqual(r1["base_enrichment"]["W_E"]["idxK"], r2["base_enrichment"]["W_E"]["idxK"], places=4)

    def test_gated_hc_bus_detects_locked_and_dominant_buses(self) -> None:
        rng = np.random.default_rng(19)
        b, d, r = 4, 32, 8
        hc_norm = np.zeros((b, d))
        hc_norm[1] = -0.9  # suppress bus s1 gain to 0.1
        hc_norm[3] = 1.0   # boost bus s3 gain to 2.0
        mix_down = rng.standard_normal((r, b, d)) * 0.1
        mix_down[:, 3, :] *= 5.0
        mix_up = rng.standard_normal((b, d, r)) * 0.1
        mix_up[0] *= 4.0
        bi = np.zeros((b, b, d))
        bi[2, 1, :] = 1.0  # exclusively injects into s2 conditioned on s1
        u_vis, _ = np.linalg.qr(rng.standard_normal((d, 8)))

        rep = analyze_gated_hc_bus(
            hc_norm.reshape(-1), mix_down.reshape(r, b * d), mix_up.reshape(b * d, r),
            bi.reshape(b, b * d), {"U_vis": u_vis}, hc_count=b,
        )
        self.assertAlmostEqual(rep["hc_norm_rms"][1], 0.1, places=4)
        self.assertAlmostEqual(rep["hc_norm_rms"][3], 2.0, places=4)
        self.assertGreater(rep["mix_down_energy_frac"][3], 0.90)
        self.assertGreater(rep["mix_up_energy_frac"][0], 0.80)
        self.assertAlmostEqual(rep["block_inject"]["out_bus_energy_frac"][2], 1.0, places=5)
        self.assertAlmostEqual(rep["block_inject"]["in_bus_energy_frac"][1], 1.0, places=5)

    def test_ple_static_bus_and_embedding_sphere(self) -> None:
        rng = np.random.default_rng(23)
        b, d = 4, 32
        wk = np.zeros((b, d, d))
        wk[1] = rng.standard_normal((d, d)) * 4.0
        wk[0] = rng.standard_normal((d, d)) * 0.2
        wv = rng.standard_normal((d, d))
        conv = np.zeros((b, d, 4))
        conv[1, :, 3] = 1.0
        u_we, _ = np.linalg.qr(rng.standard_normal((d, 8)))
        ple = analyze_ple_static_bus(wk.reshape(b * d, d), wv, None, None, conv.reshape(b * d, 1, 4), None, {"W_E": u_we}, hc_count=b)
        self.assertGreater(ple["key_proj_raw_bus_frac"][1], 0.99)
        self.assertAlmostEqual(ple["conv1d"]["bus_energy_frac"][1], 1.0, places=5)
        self.assertAlmostEqual(ple["conv1d"]["tap_energy_frac"][3], 1.0, places=5)

        raw = rng.standard_normal((512, d))
        sphere = raw / np.linalg.norm(raw, axis=1, keepdims=True) * np.sqrt(d)
        sp = analyze_embedding_sphere(sphere, sample_rows=512)
        self.assertAlmostEqual(sp["radius_over_sqrt_d"], 1.0, places=4)
        self.assertLess(sp["radius_cv"], 1e-5)

    def test_forensics_cli_moe_shared_expert_fallback(self) -> None:
        p = "model.language_model.layers."
        lay = {"prefix": p, "fa_picks": [3, 39], "lin_picks": [20], "n_heads": 4, "n_kv": 2, "head_dim": 8}
        wmap = {
            f"{p}3.self_attn.o_proj.weight": "s0",
            f"{p}39.self_attn.o_proj.weight": "s0",
            f"{p}3.mlp.shared_expert.down_proj.weight": "s0",
            f"{p}39.mlp.shared_expert.down_proj.weight": "s0",
            f"{p}3.mlp.gate.weight": "s0",
            f"{p}39.mlp.gate.weight": "s0",
            f"{p}20.linear_attn.out_proj.weight": "s0",
        }
        attn, mlp, lin = _diff_keys(lay, wmap)
        self.assertEqual(len(attn), 2)
        self.assertEqual(len(mlp), 4)
        self.assertEqual(len(lin), 1)

        rng = np.random.default_rng(31)
        ws = {
            f"{p}39.self_attn.v_proj.weight": rng.standard_normal((16, 32)),
            f"{p}39.self_attn.o_proj.weight": rng.standard_normal((32, 32)),
            f"{p}39.mlp.shared_expert.gate_proj.weight": rng.standard_normal((24, 32)),
            f"{p}39.mlp.shared_expert.up_proj.weight": rng.standard_normal((24, 32)),
            f"{p}39.mlp.shared_expert.down_proj.weight": rng.standard_normal((32, 24)),
        }
        fp = build_lineage_fingerprint_from_tensors(ws, lay, [39], rng.standard_normal((16, 32)), repo="moe-test")
        self.assertIn("probe_0_ov", fp["spectra"])
        self.assertIn("probe_0", fp["swiglu"])


if __name__ == "__main__":
    unittest.main()
