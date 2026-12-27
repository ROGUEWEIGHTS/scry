# Depends on: __future__, json, pathlib, tempfile, unittest, numpy, scry.{cli,core,metrics}.
# Provides: Pure-CPU unittest suite for core 3D writer/receiver scanning, KV masks, bus coupling, and config parsing.
"""Unit tests for the core zero-data 3D tensor-geometry scanner and config parsing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scry.cli import parse_model_config
from scry.core import analyze_layer_qo, build_kv_budget_mask, scan_bus_coupling
from scry.metrics import ScalingOptions


class TestCoreScanner(unittest.TestCase):
    def test_planted_writer_and_receiver_scan(self) -> None:
        """Verify analyze_layer_qo separates planted Writer (O_M2) and Receiver (Q_M2) layers."""
        rng = np.random.default_rng(123)
        n_heads, n_kv, d_h, d_model = 8, 2, 16, 128
        q_shared, _ = np.linalg.qr(rng.standard_normal((d_model, 4)))

        t_o_writer = rng.standard_normal((n_heads, d_h, d_model))
        for h in range(4):
            t_o_writer[h] = rng.standard_normal((d_h, 4)) @ q_shared.T
        t_o_writer /= np.linalg.norm(t_o_writer, axis=(1, 2), keepdims=True)
        w_o_writer = t_o_writer.reshape(n_heads * d_h, d_model).T
        w_q_flat = rng.standard_normal((n_heads * d_h, d_model))
        w_q_flat /= np.linalg.norm(w_q_flat)

        t_q_recv = rng.standard_normal((n_heads, d_h, d_model))
        for h in range(6):
            t_q_recv[h] = rng.standard_normal((d_h, 4)) @ q_shared.T
        t_q_recv /= np.linalg.norm(t_q_recv, axis=(1, 2), keepdims=True)
        w_q_recv = t_q_recv.reshape(n_heads * d_h, d_model)
        w_o_flat = rng.standard_normal((d_model, n_heads * d_h))
        w_o_flat /= np.linalg.norm(w_o_flat)

        solver = ScalingOptions(max_iter=300, tol=1e-6)
        row_w, u_w = analyze_layer_qo(w_o_writer, w_q_flat, n_heads, n_kv, core_shape=(8, 8, 8), subspace_k=4, seed=10, solver=solver)
        row_r, u_r = analyze_layer_qo(w_o_flat, w_q_recv, n_heads, n_kv, core_shape=(8, 8, 8), subspace_k=4, seed=20, solver=solver)
        row_c, _ = analyze_layer_qo(w_o_flat, w_q_flat, n_heads, n_kv, core_shape=(8, 8, 8), subspace_k=4, seed=30, solver=solver)

        self.assertEqual(row_w["cliff_team_heads"], [0, 1, 2, 3])
        self.assertGreater(row_w["o_m2"], 2.0)
        self.assertGreater(row_r["q_m2"], 2.0)
        self.assertLess(row_c["o_m2"], 1.5)
        self.assertLess(row_c["q_m2"], 1.5)

        mask_info = build_kv_budget_mask([row_w, row_r, row_c], full_frac=0.5, policy="bidir_group")
        mask = np.asarray(mask_info["full_kv_mask"], dtype=bool)
        self.assertTrue(mask[0, 0])
        self.assertTrue(mask[1].any())
        self.assertFalse(mask[2].any())

        w_k_rand = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
        w_v_rand = rng.standard_normal((n_kv * d_h, d_model)) * 0.2
        bus, u_pull = scan_bus_coupling(u_w, w_q_recv, w_k_rand, w_v_rand, u_dst=u_r, pullback_k=4)
        self.assertEqual(bus["classification"], "serial_address_bus")
        self.assertGreater(bus["q_enrichment"], 5.0)
        self.assertEqual(u_pull.shape, (d_model, 4))

        bus_par, _ = scan_bus_coupling(u_w, w_q_flat, w_k_rand, w_v_rand, u_dst=u_w, pullback_k=4)
        self.assertEqual(bus_par["classification"], "parallel_write_bus")

    def test_synthetic_model_config_parsing(self) -> None:
        """Verify parse_model_config across dense, NoPE, and hybrid multimodal config schemas."""
        specs = [
            (
                {"model_type": "mistral", "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096},
                list(range(32)), "model.layers", 32, 8, False, None,
            ),
            (
                {"model_type": "smollm3", "num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 4, "hidden_size": 2048},
                list(range(36)), "model.layers", 16, 4, False, 4,
            ),
            (
                {
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "num_hidden_layers": 8,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "hidden_size": 2048,
                        "attn_output_gate": True,
                        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
                    },
                },
                [3, 7], "model.language_model.layers", 16, 4, True, None,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, (cfg, exp_layers, exp_prefix, exp_h, exp_kv, exp_gated, exp_nope) in enumerate(specs):
                d = Path(tmp) / f"m{idx}"
                d.mkdir()
                (d / "config.json").write_text(json.dumps(cfg))
                m = parse_model_config(d)
                self.assertEqual(m["full_attention_layers"], exp_layers)
                self.assertEqual(m["layer_prefix"], exp_prefix)
                self.assertEqual(m["n_heads"], exp_h)
                self.assertEqual(m["n_kv_heads"], exp_kv)
                self.assertIs(m["split_gated_q"], exp_gated)
                self.assertEqual(m["no_rope_layer_interval"], exp_nope)


if __name__ == "__main__":
    unittest.main()
