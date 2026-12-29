# Depends on: __future__, unittest, numpy, scry.{forensics_cli,forensics_math}.
# Provides: Pure-CPU unit tests for post-training forensics classification, lm_head common-mode analysis, probe layout discovery, and exact gauge-invariant lineage detection.
"""Pure-CPU unit tests for scry.forensics_math and scry.forensics_cli."""

from __future__ import annotations

import unittest

import numpy as np

from scry import forensics_cli as FC
from scry import forensics_math as F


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

        u = rng.standard_normal((128, 1))
        v = rng.standard_normal((1, 128))
        w_abl = wb + 0.02 * (u @ v) / np.linalg.norm(u @ v)
        r_abl = F.analyze_delta_matrix(wb, w_abl)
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

        fp_a = {
            "spectra": {"wg": F.compute_bilateral_spectrum(wg, 48)},
            "ov_signs": {"L0": F.compute_ov_sign_profile(wv, wo, nh, nkv, hd)},
            "swiglu": {"L0": F.compute_swiglu_invariant_profile(wg, wu, wd)},
            "wu_rows": w_u_rows,
        }
        fp_b = {
            "spectra": {"wg": F.compute_bilateral_spectrum(wg2, 48)},
            "ov_signs": {"L0": F.compute_ov_sign_profile(wv2, wo2, nh, nkv, hd)},
            "swiglu": {"L0": F.compute_swiglu_invariant_profile(wg2, wu2, wd2)},
            "wu_rows": w_u_rows2,
        }
        cmp = F.compare_lineage_fingerprints(fp_a, fp_b)
        self.assertTrue(cmp["same_base_lineage_call"])
        self.assertLess(cmp["bilateral_spec_log_l1"], 1e-10)
        self.assertLess(cmp["ov_sign_profile_l1"], 1e-10)
        self.assertLess(cmp["swiglu_energy_l1"], 1e-12)
        self.assertGreater(cmp["wu_gram_alignment"]["linear_cka"], 0.999999)

        fp_rand = {
            "spectra": {"wg": F.compute_bilateral_spectrum(rng.standard_normal((dff, d)) * np.linspace(1, 5, d)[None, :], 48)},
            "ov_signs": {"L0": F.compute_ov_sign_profile(rng.standard_normal((nkv * hd, d)), rng.standard_normal((d, nh * hd)), nh, nkv, hd)},
            "swiglu": {"L0": F.compute_swiglu_invariant_profile(rng.standard_normal((dff, d)), rng.standard_normal((dff, d)), rng.standard_normal((d, dff)))},
            "wu_rows": rng.standard_normal((128, d)),
        }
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


if __name__ == "__main__":
    unittest.main()
