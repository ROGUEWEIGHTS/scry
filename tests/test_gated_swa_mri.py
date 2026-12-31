# Depends on: __future__, unittest, numpy, scry.{dflash_mri,gated_swa_mri}.
# Provides: Unit and exact O(D)/permutation gauge-invariance tests for `scry.gated_swa_mri` and `scry.dflash_mri`.
"""Tests for pure-FP64 gated SWA/NoPE attention, Post-Norm SwiGLU, and DFlash2 MRI."""

from __future__ import annotations

import unittest

import numpy as np

from scry.dflash_mri import analyze_dflash2_conv, analyze_dflash2_fc, analyze_dflash2_selector
from scry.gated_swa_mri import analyze_gated_attn_layer, analyze_postnorm_swiglu_layer


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return q


class TestGatedSwaMri(unittest.TestCase):
    def test_gated_attn_od_invariance_and_sign_split(self) -> None:
        rng = np.random.default_rng(42)
        d_model, head_dim, n_heads, n_kv = 32, 8, 4, 1
        d_attn = n_heads * head_dim
        wq = rng.standard_normal((d_attn, d_model)) * 0.2
        wk = rng.standard_normal((n_kv * head_dim, d_model)) * 0.2
        wv = rng.standard_normal((n_kv * head_dim, d_model)) * 0.2
        wo = rng.standard_normal((d_model, d_attn)) * 0.2
        # Construct explicit copy head 0 and anti-copy head 1 sharing KV group 0
        wo[:, 0:head_dim] = wv.T
        wo[:, head_dim : 2 * head_dim] = -wv.T
        wg = rng.standard_normal((d_attn, d_model)) * 0.2
        base_u = _rand_orth(d_model, rng)[:, :8]

        r1 = analyze_gated_attn_layer(
            wq, wk, wv, wo, w_gate=wg, head_dim=head_dim, bases={"B": base_u}, svd_rank=16, seed=11
        )
        self.assertGreaterEqual(r1["n_copy_heads_gt005"], 1)
        self.assertGreaterEqual(r1["n_anticopy_heads_lt_m005"], 1)
        self.assertEqual(r1["gqa_groups_with_sign_split"], 1)

        # Rotate residual basis by random orthogonal R in O(D)
        rot = _rand_orth(d_model, rng)
        r2 = analyze_gated_attn_layer(
            wq @ rot,
            wk @ rot,
            wv @ rot,
            rot.T @ wo,
            w_gate=wg @ rot,
            head_dim=head_dim,
            bases={"B": rot.T @ base_u},
            svd_rank=16,
            seed=11,
        )
        for key in (
            "ov_fro_mean",
            "ov_tr_norm_mean",
            "ov_eig_bal_mean",
            "ov_erank_mean",
            "qk_fro_mean",
            "qk_sym_frac_mean",
            "qk_erank_mean",
            "gqa_group_o_subspace_rms_cos",
        ):
            self.assertAlmostEqual(r1[key], r2[key], places=4, msg=f"O(D) drift on {key}")
        self.assertAlmostEqual(r1["gate"]["fro"], r2["gate"]["fro"], places=4)
        self.assertAlmostEqual(r1["gate"]["row_cos_with_q"], r2["gate"]["row_cos_with_q"], places=4)
        self.assertAlmostEqual(r1["base_enrichment"]["B"]["Gate"], r2["base_enrichment"]["B"]["Gate"], places=3)

    def test_postnorm_swiglu_od_and_perm_invariance(self) -> None:
        rng = np.random.default_rng(7)
        d_model, d_ff = 24, 48
        wg = rng.standard_normal((d_ff, d_model)) * 0.2
        wu = wg * 0.8 + rng.standard_normal((d_ff, d_model)) * 0.1
        wd = rng.standard_normal((d_model, d_ff)) * 0.3
        rot = _rand_orth(d_model, rng)
        perm = rng.permutation(d_ff)

        r1 = analyze_postnorm_swiglu_layer(wg, wu, wd, svd_rank=16, seed=5)
        r2 = analyze_postnorm_swiglu_layer(wg[perm] @ rot, wu[perm] @ rot, rot.T @ wd[:, perm], svd_rank=16, seed=5)
        for key in (
            "fro_gate",
            "fro_up",
            "fro_down",
            "wd_erank_sub",
            "wd_wu_ratio_median",
            "wg_wu_ratio_median",
            "gate_up_cos_mean",
            "down_up_cos_mean",
            "neuron_energy_gini",
        ):
            self.assertAlmostEqual(r1[key], r2[key], places=4, msg=f"Invariance drift on {key}")
        self.assertGreater(r1["gate_up_cos_mean"], 0.7)

    def test_dflash2_components(self) -> None:
        rng = np.random.default_rng(99)
        d = 16
        # FC with dominant L50 block
        b0 = rng.standard_normal((d, d)) * 0.1
        b1 = rng.standard_normal((d, d)) * 0.5
        fc = np.concatenate([b0, b1], axis=1)
        rf = analyze_dflash2_fc(fc, [2, 50], rank=8)
        self.assertGreater(rf["per_layer"][1]["energy_frac"], 0.9)

        # Conv base with tap0=1, tap1=0.5 on side 0
        cb = np.zeros((d, 2, 2), dtype=np.float64)
        cb[:, 0, 0] = 1.0
        cb[:, 1, 0] = 0.5
        cb[:, 0, 1] = 1.0
        cb[:, 1, 1] = 0.0
        rc = analyze_dflash2_conv(cb, rng.standard_normal((8, d)))
        self.assertAlmostEqual(rc["sides"]["side_0"]["tap1_over_tap0_energy"], 0.25, places=4)
        self.assertAlmostEqual(rc["sides"]["side_1"]["tap1_over_tap0_energy"], 0.0, places=4)

        # Symmetric vs anti-symmetric bigram selector
        wh = rng.standard_normal((8, d))
        wp = rng.standard_normal((100, 8))
        rs_sym = analyze_dflash2_selector(wh, wp, wp.copy())
        self.assertAlmostEqual(rs_sym["bigram_sym_frac"], 1.0, places=4)
        rs_asym = analyze_dflash2_selector(wh, wp, rng.standard_normal((100, 8)))
        self.assertLess(rs_asym["bigram_sym_frac"], 0.75)


if __name__ == "__main__":
    unittest.main()
