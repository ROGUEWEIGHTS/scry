# Depends on: __future__, unittest, numpy, scry.{forensics_cli,forensics_math,remote_fetch}.
# Provides: Pure-CPU unit tests for post-training forensics classification, lm_head common-mode analysis, probe layout discovery, stratified row bands, summary formatting, and exact gauge-invariant lineage detection.
"""Pure-CPU unit tests for scry.forensics_math, scry.forensics_cli, and scry.remote_fetch."""

from __future__ import annotations

import unittest

import numpy as np

from scry import forensics_cli as FC
from scry import forensics_math as F
from scry import remote_fetch as RF


class TestForensicsMath(unittest.TestCase):
    def test_posttrain_regime_classification(self) -> None:
        rng = np.random.default_rng(7)
        wb = rng.standard_normal((128, 128)) / np.sqrt(128)

        r_verb = F.analyze_delta_matrix(wb, wb.copy())
        self.assertEqual(
            F.classify_posttrain_signature({"mean_rel_frob_pct": r_verb["rel_frob_pct"]})["regime"],
            "verbatim_copy",
        )

        w_noise = wb + 0.03 * rng.standard_normal((128, 128)) / np.sqrt(128)
        r_noise = F.analyze_delta_matrix(wb, w_noise)
        c_noise = F.classify_posttrain_signature({
            "mean_rel_frob_pct": r_noise["rel_frob_pct"],
            "mean_top1_e": r_noise["top1_e"],
            "mean_top4_e": r_noise["top4_e"],
            "mean_top16_e": r_noise["top16_e"],
            "mean_top64_e": r_noise["top64_e"],
            "mean_mp_snr": r_noise["mp_snr"],
            "mean_mp_spikes": r_noise["mp_spikes_gt13"],
            "mean_erank": r_noise["erank"],
        })
        self.assertEqual(c_noise["regime"], "quant_or_isotropic_noise_floor")

        # Exact rank-1 delta with vanishing noise floor (mp_edge == 0) must still classify as rank-1!
        u = rng.standard_normal((128, 1))
        v = rng.standard_normal((1, 128))
        w_abl = wb + 0.02 * (u @ v) / np.linalg.norm(u @ v)
        r_abl = F.analyze_delta_matrix(wb, w_abl)
        self.assertGreater(r_abl["mp_snr"], 100.0)
        self.assertEqual(r_abl["mp_spikes_gt13"], 1)
        c_abl = F.classify_posttrain_signature({
            "mean_rel_frob_pct": r_abl["rel_frob_pct"],
            "mean_top1_e": r_abl["top1_e"],
            "mean_top4_e": r_abl["top4_e"],
            "mean_top16_e": r_abl["top16_e"],
            "mean_top64_e": r_abl["top64_e"],
            "mean_mp_snr": r_abl["mp_snr"],
            "mean_mp_spikes": r_abl["mp_spikes_gt13"],
            "mean_erank": r_abl["erank"],
        })
        self.assertEqual(c_abl["regime"], "rank1_abliteration_or_steering")

        a = rng.standard_normal((128, 8))
        b = rng.standard_normal((8, 128))
        w_lora = wb + 0.05 * (a @ b) / np.linalg.norm(a @ b)
        r_lora = F.analyze_delta_matrix(wb, w_lora)
        c_lora = F.classify_posttrain_signature({
            "mean_rel_frob_pct": r_lora["rel_frob_pct"],
            "mean_top1_e": r_lora["top1_e"],
            "mean_top4_e": r_lora["top4_e"],
            "mean_top16_e": r_lora["top16_e"],
            "mean_top64_e": r_lora["top64_e"],
            "mean_mp_snr": r_lora["mp_snr"],
            "mean_mp_spikes": r_lora["mp_spikes_gt13"],
            "mean_erank": r_lora["erank"],
        })
        self.assertEqual(c_lora["regime"], "low_rank_lora_or_distill_collapse")

    def test_lineage_strict_gauge_invariance(self) -> None:
        rng = np.random.default_rng(123)
        d, nh, nkv, hd, dff = 64, 4, 2, 16, 96
        wv = rng.standard_normal((nkv * hd, d))
        wo = rng.standard_normal((d, nh * hd))
        wg = rng.standard_normal((dff, d))
        wu = rng.standard_normal((dff, d))
        wd = rng.standard_normal((d, dff))
        w_u_rows = rng.standard_normal((128, d))

        r_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
        perm = rng.permutation(dff)
        s_mono = np.exp(rng.uniform(-1.0, 1.0, size=dff))
        gl = [rng.standard_normal((hd, hd)) + 2.0 * np.eye(hd) for _ in range(nkv)]

        wv_t = wv.reshape(nkv, hd, d)
        wo_t = wo.reshape(d, nh, hd)
        wv2 = np.stack([gl[g] @ wv_t[g] @ r_orth for g in range(nkv)], axis=0).reshape(nkv * hd, d)
        wo2 = np.stack(
            [r_orth.T @ wo_t[:, h, :] @ np.linalg.inv(gl[h // (nh // nkv)]) for h in range(nh)],
            axis=1,
        ).reshape(d, nh * hd)
        wg2 = (wg @ r_orth)[perm, :]
        wu2 = ((wu @ r_orth) * s_mono[:, None])[perm, :]
        wd2 = ((r_orth.T @ wd) / s_mono[None, :])[:, perm]
        w_u_rows2 = w_u_rows @ r_orth

        fp_a = FC.build_lineage_fingerprint_from_tensors(
            {
                "model.layers.0.self_attn.v_proj.weight": wv,
                "model.layers.0.self_attn.o_proj.weight": wo,
                "model.layers.0.mlp.gate_proj.weight": wg,
                "model.layers.0.mlp.up_proj.weight": wu,
                "model.layers.0.mlp.down_proj.weight": wd,
            },
            {"prefix": "model.layers.", "n_heads": nh, "n_kv": nkv, "head_dim": hd},
            [0],
            w_u_rows,
            repo="org/base",
        )
        fp_b = FC.build_lineage_fingerprint_from_tensors(
            {
                "model.layers.0.self_attn.v_proj.weight": wv2,
                "model.layers.0.self_attn.o_proj.weight": wo2,
                "model.layers.0.mlp.gate_proj.weight": wg2,
                "model.layers.0.mlp.up_proj.weight": wu2,
                "model.layers.0.mlp.down_proj.weight": wd2,
            },
            {"prefix": "model.layers.", "n_heads": nh, "n_kv": nkv, "head_dim": hd},
            [0],
            w_u_rows2,
            repo="org/gauge-obfuscated",
        )
        cmp = F.compare_lineage_fingerprints(fp_a, fp_b)
        self.assertTrue(cmp["same_base_lineage_call"])
        self.assertEqual(cmp["lineage_tier"], "direct_derivative")
        self.assertLess(cmp["lineage_distance"], 1e-10)
        self.assertLess(cmp["bilateral_spec_log_l1"], 1e-10)
        self.assertLess(cmp["ov_sign_profile_l1"], 1e-10)
        self.assertLess(cmp["swiglu_energy_l1"], 1e-12)
        self.assertGreater(cmp["wu_gram_alignment"]["linear_cka"], 0.999999)

        # High-D random matrices (128 x 1024) must NOT trigger a CKA false positive!
        r_hi_a = rng.standard_normal((128, 1024))
        r_hi_b = rng.standard_normal((128, 1024))
        cmp_hi = F.compare_lineage_fingerprints({"spectra": {}, "ov_signs": {}, "swiglu": {}, "wu_rows": r_hi_a}, {"spectra": {}, "ov_signs": {}, "swiglu": {}, "wu_rows": r_hi_b})
        self.assertFalse(cmp_hi["same_base_lineage_call"])
        self.assertEqual(cmp_hi["lineage_tier"], "different_base")

        # Empty fingerprints must abstain cleanly
        cmp_empty = F.compare_lineage_fingerprints({"spectra": {}, "ov_signs": {}, "swiglu": {}}, {"spectra": {}, "ov_signs": {}, "swiglu": {}})
        self.assertEqual(cmp_empty["lineage_tier"], "insufficient_evidence")
        self.assertFalse(cmp_empty["same_base_lineage_call"])

        fp_rand = FC.build_lineage_fingerprint_from_tensors(
            {
                "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((nkv * hd, d)),
                "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((d, nh * hd)),
                "model.layers.0.mlp.gate_proj.weight": rng.standard_normal((dff, d)) * np.linspace(1, 5, d)[None, :],
                "model.layers.0.mlp.up_proj.weight": rng.standard_normal((dff, d)),
                "model.layers.0.mlp.down_proj.weight": rng.standard_normal((d, dff)),
            },
            {"prefix": "model.layers.", "n_heads": nh, "n_kv": nkv, "head_dim": hd},
            [0],
            rng.standard_normal((128, d)),
            repo="org/unrelated",
        )
        cmp_neg = F.compare_lineage_fingerprints(fp_a, fp_rand)
        self.assertFalse(cmp_neg["same_base_lineage_call"])

    def test_discover_probe_layout_nested_hybrid(self) -> None:
        wmap = {
            "lm_head.weight": "s0.safetensors",
            "model.language_model.layers.0.linear_attn.out_proj.weight": "s0.safetensors",
            "model.language_model.layers.3.self_attn.o_proj.weight": "s0.safetensors",
            "model.language_model.layers.7.self_attn.o_proj.weight": "s0.safetensors",
            "model.language_model.layers.11.self_attn.o_proj.weight": "s0.safetensors",
        }
        cfg = {"text_config": {"num_hidden_layers": 12, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 64}}
        lay = FC.discover_probe_layout(wmap, cfg)
        self.assertEqual(lay["prefix"], "model.language_model.layers.")
        self.assertEqual(lay["fa_picks"], [3, 7, 11])
        self.assertEqual(lay["lin_picks"], [0])
        self.assertEqual(lay["wu_key"], "lm_head.weight")

    def test_stratified_bands_quant_error_and_summary_formatting(self) -> None:
        # 32K vocab should produce 4 distinct non-overlapping bands with no duplicate tail clamp
        b32 = FC._stratified_row_starts(32000, 256, fixed_lineage=False)
        self.assertEqual(len(b32), 4)
        self.assertEqual(len(set(b32)), 4)
        for a, b in zip(b32, b32[1:]):
            self.assertGreaterEqual(b - a, 256)
        self.assertEqual(FC._stratified_row_starts(128, 256, fixed_lineage=False), [0])
        self.assertEqual(FC._stratified_row_starts(32000, 256, fixed_lineage=True), [0, 4096, 16384, 24576])
        self.assertEqual(FC._stratified_row_starts(10000, 256, fixed_lineage=True), [0, 4096])

        with self.assertRaisesRegex(ValueError, "floating-point"):
            RF.decode_tensor_bytes(b"\x00\x00", "F8_E4M3", (2,))

        diff_txt = FC.format_diff_summary({
            "base": "org/base", "target": "org/tuned", "elapsed_s": 11.2, "mb_streamed": 148.5,
            "verdict": {"regime": "surgical_grpo_or_micro_rl", "flags": ["high_mp_signal_to_noise"]},
            "summary": {
                "mean_rel_frob_pct": 0.072, "attn_mean_rel_pct": 0.055, "mlp_mean_rel_pct": 0.088,
                "attn_to_mlp_rel_ratio": 0.63, "mean_erank": 71.2, "mean_top1_e": 0.033,
                "mean_top4_e": 0.071, "mean_top16_e": 0.111, "mean_top64_e": 0.186,
                "mean_mp_snr": 8.21, "mean_mp_spikes": 42.0,
            },
            "lm_head_shift": {"rel_frob_pct": 0.039, "row_rel_median_pct": 0.012, "row_shift_gini": 0.73},
        })
        self.assertIn("surgical_grpo_or_micro_rl", diff_txt)
        self.assertIn("148.5 MB", diff_txt)
        self.assertIn("lm_head", diff_txt)

        lin_txt = FC.format_lineage_summary(
            "org/a", "org/b",
            {"same_base_lineage_call": True, "bilateral_spec_log_l1": 0.00011, "ov_sign_profile_l1": 0.00002,
             "swiglu_energy_l1": 0.00001, "wu_gram_alignment": {"linear_cka": 0.99999}},
            92.4, 9.8,
        )
        self.assertIn("SAME BASE LINEAGE", lin_txt)
        self.assertIn("0.99999", lin_txt)

    def test_lineage_fused_qkv_fallback_without_ov_profile(self) -> None:
        rng = np.random.default_rng(77)
        w = rng.standard_normal((64, 64))
        wu = rng.standard_normal((128, 64))
        r_orth, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        fp_a = {"spectra": {"probe_0_o": F.compute_bilateral_spectrum(w, 48)}, "ov_signs": {}, "swiglu": {}, "wu_rows": wu}
        fp_b = {"spectra": {"probe_0_o": F.compute_bilateral_spectrum(r_orth.T @ w @ r_orth, 48)}, "ov_signs": {}, "swiglu": {}, "wu_rows": wu @ r_orth}
        fp_diff = {"spectra": {"probe_0_o": F.compute_bilateral_spectrum(rng.standard_normal((64, 64)) * np.linspace(1, 5, 64)[None, :], 48)}, "ov_signs": {}, "swiglu": {}, "wu_rows": rng.standard_normal((128, 64))}

        pos = F.compare_lineage_fingerprints(fp_a, fp_b)
        self.assertTrue(pos["same_base_lineage_call"])
        self.assertIsNone(pos["ov_sign_profile_l1"])
        neg = F.compare_lineage_fingerprints(fp_a, fp_diff)
        self.assertFalse(neg["same_base_lineage_call"])


if __name__ == "__main__":
    unittest.main()
