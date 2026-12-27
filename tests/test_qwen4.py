# Depends on: contextlib, io, json, numpy, pathlib, scry, unittest.
# Provides: Synthetic Qwen4 layout and end-to-end scanner checks using NumPy and a mock checkpoint.
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scry import cli
from scry.attention_layout import check_projection
from scry.scan_layers import query_weights


class Qwen4Tests(unittest.TestCase):
    def setUp(self):
        self.text = dict(model_type="qwen4_moe_text", num_hidden_layers=40,
                         hidden_size=32, num_attention_heads=16, num_key_value_heads=2,
                         head_dim=4, output_gate_type="sigmoid",
                         layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10)
        self.cfg = dict(model_type="qwen4_moe", text_config=self.text)
        self.layers = list(range(3, 40, 4))
        rng = np.random.default_rng(20)
        self.weights = {key: rng.normal(size=shape) for key, shape in
                        [("q_proj", (128, 32)), ("k_proj", (8, 32)),
                         ("v_proj", (8, 32)), ("o_proj", (32, 64))]}
        self.x = rng.normal(size=(3, 32))

    def parse(self):
        with patch.object(Path, "read_text", return_value=json.dumps(self.cfg)):
            return cli.parse_model_config(Path("."))

    def load(self, _, key):
        prefix, layer, component, name, weight = key.rsplit(".", 4)
        self.assertEqual((prefix, component, weight), ("model.language_model.layers", "self_attn", "weight"))
        self.assertIn(int(layer), self.layers)
        return self.weights[name]

    def scan(self, **opts):
        with patch.object(Path, "read_text", return_value=json.dumps(self.cfg)), \
                patch.object(cli, "load_tensor_f32", side_effect=self.load), redirect_stdout(io.StringIO()):
            return cli.run_scan(Path("."), **opts)

    def test_per_head_query(self):
        raw = self.weights["q_proj"]
        q = query_weights(raw, self.parse())
        reference = (self.x @ raw.T).reshape(3, 16, 8)[:, :, :4].reshape(3, 64)
        np.testing.assert_allclose(self.x @ q.T, reference, rtol=0, atol=1e-12)
        self.assertFalse(np.array_equal(q, raw[:64]))
        ungated = {**self.parse(), "split_gated_q": False}
        np.testing.assert_array_equal(query_weights(raw[:64], ungated), raw[:64])

    def test_gate_only_change(self):
        # Exceed the 32-wide core so retention can select an edge source instead of tying.
        self.text.update(num_hidden_layers=8, layer_types=self.text["layer_types"][:8], hidden_size=40)
        rng = np.random.default_rng(20)
        self.x = rng.normal(size=(3, 40))
        for name, w in self.weights.items():
            self.weights[name] = rng.normal(size=(40, 64) if name == "o_proj" else (w.shape[0], 40))
        opts = dict(compare=True, unit_composites=True, all_edges=True, source_rank=8,
                    subspace_k=4, policy="unit_ov_qk", solver=cli.ScalingOptions(50, 1e-5))
        def gated_output():
            gate = (self.x @ self.weights["q_proj"].T).reshape(3, 16, 8)[:, :, 4:]
            return (1 / (1 + np.exp(-gate.reshape(3, 64)))) @ self.weights["o_proj"].T
        before = self.scan(**opts)
        output = gated_output()
        self.weights["q_proj"].reshape(16, 8, 40)[:, 4:] *= -1
        after = self.scan(**opts)
        self.assertFalse(np.allclose(output, gated_output()))
        self.assertEqual(before["scan"]["tested_edges"], 1)
        for field in ("layers", "cross_layer_buses", "kv_budget"):
            self.assertEqual(before[field], after[field])

    def test_sparse_layer_ids_and_budget(self):
        report = self.scan(top_bus_sources=0, solver=cli.ScalingOptions(1, 1e-9))
        self.assertEqual([row["layer"] for row in report["layers"]], self.layers)
        budget = report["kv_budget"]
        self.assertEqual(budget["layer_indices"], self.layers)
        self.assertEqual(np.shape(budget["full_kv_mask"]), (10, 2))
        self.assertEqual(budget["n_full_groups"], 7)
        self.assertIn("hypothetical", report["scan"]["scope"]["kv_budget"])

    def test_invalid_config(self):
        for key, value in [("attn_output_gate", False), ("output_gate_type", "silu"),
                           ("head_dim", None), ("layer_types", None), ("model_type", "phi3"),
                           ("quantization", {"bits": 4})]:
            with self.subTest(key=key), patch.dict(self.text, {key: value}), self.assertRaises(ValueError):
                self.parse()

    def test_unsupported_modes_before_reads(self):
        with patch.object(self, "load", side_effect=AssertionError("unexpected read")):
            with self.assertRaisesRegex(ValueError, "MoE"):
                self.scan(include_mlp=True)
            with self.assertRaisesRegex(ValueError, "RoPE"):
                self.scan(lags=(1,), split_half_theta=1e7)

    def test_wrong_orientation_and_gate_width(self):
        for name, array in self.weights.items():
            bad = array[:64] if name == "q_proj" else array.T
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"layers.3.*{name}.*expected.*got"):
                check_projection(bad, f"layers.3.self_attn.{name}.weight", name, self.parse())
