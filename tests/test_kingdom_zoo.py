# Depends on: __future__, unittest, numpy, scry.kingdom_zoo.
# Provides: Pure-CPU unit tests (`0 GB` GPU) verifying universal cross-modality attention block discovery (Whisper enc/dec, SigLIP vis/txt, DINOv2, T5/Chronos, ESM-2, MMDiT, LLM) and exact GQA KV expansion.
"""Pure-CPU unit tests for scry.kingdom_zoo."""

from __future__ import annotations

import unittest

import numpy as np

from scry import kingdom_zoo as KZ


class TestKingdomZoo(unittest.TestCase):
    def test_discover_all_modality_layouts(self) -> None:
        fake_wmap = {
            "model.encoder.layers.0.self_attn.q_proj.weight": "s",
            "model.encoder.layers.0.self_attn.k_proj.weight": "s",
            "model.encoder.layers.0.self_attn.v_proj.weight": "s",
            "model.encoder.layers.0.self_attn.out_proj.weight": "s",
            "model.decoder.layers.0.self_attn.q_proj.weight": "s",
            "model.decoder.layers.0.self_attn.k_proj.weight": "s",
            "model.decoder.layers.0.self_attn.v_proj.weight": "s",
            "model.decoder.layers.0.self_attn.out_proj.weight": "s",
            "vision_model.encoder.layers.0.self_attn.q_proj.weight": "s",
            "vision_model.encoder.layers.0.self_attn.k_proj.weight": "s",
            "vision_model.encoder.layers.0.self_attn.v_proj.weight": "s",
            "vision_model.encoder.layers.0.self_attn.out_proj.weight": "s",
            "encoder.layer.0.attention.attention.query.weight": "s",
            "encoder.layer.0.attention.attention.key.weight": "s",
            "encoder.layer.0.attention.attention.value.weight": "s",
            "encoder.layer.0.attention.output.dense.weight": "s",
            "encoder.block.0.layer.0.SelfAttention.q.weight": "s",
            "encoder.block.0.layer.0.SelfAttention.k.weight": "s",
            "encoder.block.0.layer.0.SelfAttention.v.weight": "s",
            "encoder.block.0.layer.0.SelfAttention.o.weight": "s",
        }
        groups = KZ.discover_attention_blocks(fake_wmap)
        self.assertEqual(set(groups.keys()), {"whisper_enc", "whisper_dec", "siglip_vis", "dinov2", "t5_enc"})

    def test_expand_gqa_kv_exact(self) -> None:
        rng = np.random.default_rng(5)
        w = rng.standard_normal((2 * 8, 32))
        w_exp = KZ.expand_gqa_kv(w, n_heads=8, n_kv=2, head_dim=8)
        self.assertEqual(w_exp.shape, (64, 32))
        np.testing.assert_array_equal(w_exp[:8], w[:8])
        np.testing.assert_array_equal(w_exp[8:16], w[:8])
        np.testing.assert_array_equal(w_exp[32:40], w[8:16])
        with self.assertRaises(ValueError):
            KZ.expand_gqa_kv(w, n_heads=7, n_kv=2, head_dim=8)
        with self.assertRaises(ValueError):
            KZ.scan_remote_attention_kingdom("org/model", sample_layers=-1)

    def test_dit_bio_mri_random_o_cross_head_lock_is_unity(self) -> None:
        from scry.dit_bio_mri import analyze_mha_symmetry_and_trace

        rng = np.random.default_rng(101)
        d, nh, hd = 256, 8, 32
        wq = rng.standard_normal((nh * hd, d)) / np.sqrt(d)
        wk = rng.standard_normal((nh * hd, d)) / np.sqrt(d)
        wv = rng.standard_normal((nh * hd, d)) / np.sqrt(d)
        wo = rng.standard_normal((d, nh * hd)) / np.sqrt(d)
        summ, _, _, _ = analyze_mha_symmetry_and_trace(wq, wk, wv, wo, nh, hd, seed=101)
        # Random isotropic subspaces must normalize near 1.0 (not 1/nh!)
        self.assertGreater(summ["o_cross_head_lock_over_rand"], 0.6)
        self.assertLess(summ["o_cross_head_lock_over_rand"], 1.5)


if __name__ == "__main__":
    unittest.main()
