# Depends on: __future__, unittest, numpy, scry.dpo_dial.
# Provides: Pure-CPU unit tests for `scry.dpo_dial` certifying exact rank-r spike recovery, alpha=0/1 reversibility, and scope-based key discovery (`all`, `global`, `qk_exit`).
"""Unit tests for `scry.dpo_dial`."""

from __future__ import annotations

import unittest

import numpy as np

from scry.dpo_dial import apply_lowrank_dial_np, extract_lowrank_dial_factors, select_dpo_dial_keys


class TestDpoDial(unittest.TestCase):
    def test_exact_lowrank_recovery_and_reversibility(self) -> None:
        rng = np.random.default_rng(19)
        m, n = 48, 32
        w_pre = rng.standard_normal((m, n)) * 0.2
        u0, _ = np.linalg.qr(rng.standard_normal((m, 3)))
        v0, _ = np.linalg.qr(rng.standard_normal((n, 3)))
        s0 = np.array([2.5, 1.2, 0.6], dtype=np.float64)
        dw = (u0 * s0[None, :]) @ v0.T
        w_post = w_pre + dw

        fac = extract_lowrank_dial_factors(w_pre, w_post, rank=3)
        self.assertAlmostEqual(fac["top_r_e"], 1.0, places=4)
        self.assertGreater(fac["top1_e"], 0.70)

        w_a0 = apply_lowrank_dial_np(w_post, fac["u"], fac["s"], fac["v"], alpha=0.0)
        self.assertLess(float(np.max(np.abs(w_a0 - w_post))), 1e-12)

        w_a1 = apply_lowrank_dial_np(w_post, fac["u"], fac["s"], fac["v"], alpha=1.0)
        self.assertLess(float(np.max(np.abs(w_a1 - w_pre))), 1e-5)

        w_r1 = apply_lowrank_dial_np(w_post, fac["u"], fac["s"], fac["v"], alpha=1.0, rank=1)
        self.assertLess(float(np.linalg.norm(w_r1 - w_pre)), float(np.linalg.norm(dw)))

    def test_scope_key_selection_hybrid_attention(self) -> None:
        cfg = {
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "num_attention_heads": 8,
            "hidden_size": 64,
        }
        wmap = {
            f"model.layers.{i}.{m}.weight": "s.safetensors"
            for i in range(4)
            for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.down_proj")
        }
        k_all = select_dpo_dial_keys(wmap, cfg, scope="all")
        k_glob = select_dpo_dial_keys(wmap, cfg, scope="global")
        k_qke = select_dpo_dial_keys(wmap, cfg, scope="qk_exit")
        self.assertEqual(len(k_all), 16)
        self.assertEqual(len(k_glob), 12)  # layers 1, 2 (exit-2), 3 (global & exit-1)
        self.assertEqual(len(k_qke), 8)    # L1/L3 q,k (4) + L2/L3 o,down (4)
        self.assertNotIn("model.layers.0.self_attn.q_proj.weight", k_glob)
        self.assertIn("model.layers.1.self_attn.q_proj.weight", k_qke)


if __name__ == "__main__":
    unittest.main()
