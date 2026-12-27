# Depends on: unittest, json, struct, tempfile, types, numpy, inkling_qk_math.py, inkling_math.py, inkling_scan.py.
# Provides: fast synthetic unit tests for Goodfire QK-neuron projections, static geometry, and MLX parity.
"""Synthetic unit tests for Inkling QK-neuron math, safetensors streaming, and optional MLX parity."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import types
import unittest

import numpy as np

from scry import cli  # Register shared safetensors helper path.
from scry.inkling_math import layout
from scry.inkling_qk_math import (
    dictionary_head_metrics,
    gate_axis_metrics,
    pairwise_qk_route,
    qk_config,
    qk_coupling_stats,
    qk_neuron_forward_np,
    summarize_qk_activations,
)
from scry.inkling_scan import scan_qk_layer


def _write_safetensors_bf16(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write BF16 safetensors directly from float32 NumPy arrays without torch/mlx."""
    header = {}
    blobs = []
    offset = 0
    for key, arr in arrays.items():
        u16 = (np.asarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
        raw = u16.tobytes()
        header[key] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for raw in blobs:
            f.write(raw)


def _base_inkling_config() -> dict:
    loop = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False)
    text = dict(
        model_type="inkling2_loop_text",
        num_hidden_layers=24,
        hidden_size=2304,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        n_routed_experts=128,
        num_experts_per_tok=8,
        intermediate_size=1152,
        loop_config=loop,
        local_layer_ids=[],
        sliding_window_size=1024,
        unpadded_vocab_size=200058,
    )
    return dict(
        model_type="inkling2_loop",
        text_config=text,
        quantization_config=dict(quant_algo="NVFP4", quant_method="modelopt"),
    )


class InklingQKTests(unittest.TestCase):
    def test_qk_config_validation(self):
        cfg = _base_inkling_config()
        self.assertIsNone(qk_config(cfg))
        self.assertNotIn("qk_neurons", layout(cfg))

        cfg["qk_neurons_config"] = dict(
            architecture="tga2x_split_sign_ica_relu",
            checkpoint_version="cap7_2x_patkl8k_opd",
            neurons_per_head=256,
            num_query_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            num_physical_layers=24,
            rate_cap=0.07,
            weights_file="qk_neurons.safetensors",
        )
        parsed = layout(cfg)["qk_neurons"]
        self.assertEqual(parsed["neurons_per_head"], 256)
        self.assertEqual(parsed["weights_file"], "qk_neurons.safetensors")

        cfg["qk_neurons_config"]["num_query_heads"] = 16
        with self.assertRaises(ValueError):
            qk_config(cfg)

    def test_dictionary_coupling_and_gate_axes(self):
        rng = np.random.default_rng(11)
        d_in, n_qh, n_kvh, m_head, hd = 16, 4, 2, 8, 4
        wq = rng.normal(size=(n_qh * m_head, d_in)).astype(np.float32)
        dec_q = rng.normal(size=(n_qh, m_head, hd)).astype(np.float32)
        lin_exact = np.stack([dec_q[h].T @ wq[h * m_head:(h + 1) * m_head] for h in range(n_qh)])
        lin_exact = lin_exact.reshape(n_qh * hd, d_in)
        metrics = dictionary_head_metrics(wq, dec_q, lin_exact)
        np.testing.assert_allclose(metrics["linear_subspace_overlap_per_head"], np.ones(n_qh), atol=1e-6)

        dec_k = np.zeros((n_kvh, m_head, hd), dtype=np.float32)
        dec_q_one = np.zeros((n_qh, m_head, hd), dtype=np.float32)
        dec_q_one[:, 0, 0] = 2.0
        dec_k[:, 1, 0] = 3.0
        coup = qk_coupling_stats(dec_q_one, dec_k)
        np.testing.assert_allclose(coup["top1_pair_energy_mean"], 1.0, atol=1e-6)
        np.testing.assert_allclose(coup["coupling_frob_mean"], 6.0, atol=1e-6)

        scales = np.linspace(1.0, 4.0, hd)
        w_o = np.zeros((d_in, n_qh * hd), dtype=np.float64)
        w_g = np.zeros((n_qh * hd, d_in), dtype=np.float64)
        for h in range(n_qh):
            for c in range(hd):
                w_o[c, h * hd + c] = scales[c]
                w_g[h * hd + c, c] = scales[c]
        ga = gate_axis_metrics(w_o, w_g, n_qh, hd)
        np.testing.assert_allclose(ga["o_gate_axis_corr_mean"], 1.0, atol=1e-6)

    def test_activation_summary_and_pairwise_asymmetry(self):
        n_qh, n_kvh, m_head, hd = 2, 1, 4, 3
        v1 = np.array([[1.0, 0, 0, 0, 0, 2.0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], np.float32)
        v2 = np.array([[1.0, 0, 0, 0, 0, 0, 2.0, 0], [0, 1.0, 0, 0, 0, 0, 0, 0]], np.float32)
        v3 = v1.copy()
        summary = summarize_qk_activations([v1, v2, v3], n_qh, m_head)
        self.assertEqual(summary["visits"][0][0]["active_count"], 2)
        np.testing.assert_allclose(summary["pairs"]["1-3"][0]["jaccard"], 1.0)
        np.testing.assert_allclose(summary["pairs"]["1-2"][0]["jaccard"], 1.0 / 3.0)

        rng = np.random.default_rng(23)
        dec_q = rng.normal(size=(n_qh, m_head, hd)).astype(np.float32)
        dec_k = rng.normal(size=(n_kvh, m_head, hd)).astype(np.float32)
        z_q = np.zeros((2, n_qh * m_head), dtype=np.float32)
        z_k = np.zeros((2, n_kvh * m_head), dtype=np.float32)
        z_q[0, 1] = 2.0
        z_k[1, 2] = 3.0
        route = pairwise_qk_route(z_q, z_k, dec_q, dec_k, q_pos=0, k_pos=1, top_k=4)
        expected = float(2.0 * 3.0 * np.dot(dec_q[0, 1], dec_k[0, 2]))
        np.testing.assert_allclose(route["forward_per_head"][0], expected, atol=1e-5)
        np.testing.assert_allclose(route["reverse_total"], 0.0, atol=1e-6)
        np.testing.assert_allclose(route["asymmetry_per_head"][0], expected, atol=1e-5)

    def test_bf16_safetensors_stream(self):
        rng = np.random.default_rng(31)
        d_in, n_qh, n_kvh, m_head, hd = 8, 2, 1, 4, 2
        tensors = {
            "layers.0.wq": rng.normal(size=(n_qh * m_head, d_in)).astype(np.float32),
            "layers.0.bq": rng.normal(size=(n_qh * m_head,)).astype(np.float32),
            "layers.0.dec_q": rng.normal(size=(n_qh, m_head, hd)).astype(np.float32),
            "layers.0.wk": rng.normal(size=(n_kvh * m_head, d_in)).astype(np.float32),
            "layers.0.bk": rng.normal(size=(n_kvh * m_head,)).astype(np.float32),
            "layers.0.dec_k": rng.normal(size=(n_kvh, m_head, hd)).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            st = Path(tmp) / "qk_neurons.safetensors"
            _write_safetensors_bf16(st, tensors)
            scanned = scan_qk_layer(st, 0)
            def _bf16_rt(a: np.ndarray) -> np.ndarray:
                u = a.astype(np.float32).view(np.uint32)
                return ((u >> 16) << 16).view(np.float32)
            ref_q = dictionary_head_metrics(_bf16_rt(tensors["layers.0.wq"]), _bf16_rt(tensors["layers.0.dec_q"]))
            ref_k = dictionary_head_metrics(_bf16_rt(tensors["layers.0.wk"]), _bf16_rt(tensors["layers.0.dec_k"]))
            np.testing.assert_allclose(scanned["q"]["dec_erank_per_head"], ref_q["dec_erank_per_head"], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(scanned["k"]["dec_erank_per_head"], ref_k["dec_erank_per_head"], rtol=1e-5, atol=1e-5)
            self.assertAlmostEqual(scanned["q"]["enc_erank_mean"], ref_q["enc_erank_mean"], places=4)
            self.assertEqual(len(scanned["coupling"]["coupling_erank_per_head"]), n_qh)
            self.assertTrue(np.all(np.isfinite(scanned["coupling"]["coupling_erank_per_head"])))

    def test_mlx_parity_and_install(self):
        try:
            import mlx.core as mx
            from scry.inkling_trace import QKNeuronProjection, install_qk_neurons
        except ImportError as exc:
            self.skipTest(f"MLX unavailable in current environment: {exc}")

        rng = np.random.default_rng(7)
        b, t, d_in, nh, n_kvh, m_head, hd = 2, 5, 16, 4, 2, 8, 4
        x = rng.normal(size=(b, t, d_in)).astype(np.float32)
        wq = rng.normal(scale=0.3, size=(nh * m_head, d_in)).astype(np.float32)
        bq = rng.normal(scale=0.1, size=(nh * m_head,)).astype(np.float32)
        dec_q = rng.normal(scale=0.3, size=(nh, m_head, hd)).astype(np.float32)
        wk = rng.normal(scale=0.3, size=(n_kvh * m_head, d_in)).astype(np.float32)
        bk = rng.normal(scale=0.1, size=(n_kvh * m_head,)).astype(np.float32)
        dec_k = rng.normal(scale=0.3, size=(n_kvh, m_head, hd)).astype(np.float32)

        ref_y, ref_z = qk_neuron_forward_np(x, wq, bq, dec_q)
        proj = QKNeuronProjection(mx.array(wq), mx.array(bq), mx.array(dec_q), nh, m_head, hd)
        seen = []
        orig_relu = proj.relu
        proj.relu = lambda arr: (seen.append(orig_relu(arr)) or seen[-1])
        with mx.stream(mx.cpu):
            cpu_y = proj(mx.array(x))
            mx.eval(cpu_y, seen[-1])
        np.testing.assert_allclose(np.array(cpu_y), ref_y, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.array(seen[-1]), ref_z, atol=1e-5, rtol=1e-5)

        gpu_y = proj(mx.array(x))
        mx.eval(gpu_y, seen[-1])
        np.testing.assert_allclose(np.array(gpu_y), ref_y, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(np.array(seen[-1]), ref_z, atol=2e-2, rtol=2e-2)

        with tempfile.TemporaryDirectory() as tmp:
            st = Path(tmp) / "qk_neurons.safetensors"
            _write_safetensors_bf16(st, {
                "layers.0.wq": wq, "layers.0.bq": bq, "layers.0.dec_q": dec_q,
                "layers.0.wk": wk, "layers.0.bk": bk, "layers.0.dec_k": dec_k,
            })
            dummy_attn = types.SimpleNamespace(
                q_proj=types.SimpleNamespace(weight=mx.zeros((nh * hd, d_in), dtype=mx.bfloat16)),
                k_proj=types.SimpleNamespace(weight=mx.zeros((n_kvh * hd, d_in), dtype=mx.bfloat16)),
            )
            dummy_model = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    language_model=types.SimpleNamespace(
                        layers=[types.SimpleNamespace(self_attn=dummy_attn)]
                    )
                )
            )
            cfg = dict(num_physical_layers=1, num_query_heads=nh,
                       num_key_value_heads=n_kvh, neurons_per_head=m_head, head_dim=hd)
            install_qk_neurons(dummy_model, st, cfg)
            self.assertIsInstance(dummy_attn.q_proj, QKNeuronProjection)
            self.assertIsInstance(dummy_attn.k_proj, QKNeuronProjection)
            x_bf = mx.ones((1, 3, d_in), dtype=mx.bfloat16)
            yq = dummy_attn.q_proj(x_bf)
            yk = dummy_attn.k_proj(x_bf)
            mx.eval(yq, yk)
            self.assertEqual(tuple(yq.shape), (1, 3, nh * hd))
            self.assertEqual(tuple(yk.shape), (1, 3, n_kvh * hd))
            self.assertEqual(yq.dtype, mx.bfloat16)
            self.assertEqual(yk.dtype, mx.bfloat16)
            ref_yq, _ = qk_neuron_forward_np(np.ones((1, 3, d_in), dtype=np.float32), wq, bq, dec_q)
            ref_yk, _ = qk_neuron_forward_np(np.ones((1, 3, d_in), dtype=np.float32), wk, bk, dec_k)
            np.testing.assert_allclose(np.array(yq.astype(mx.float32)), ref_yq, atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(np.array(yk.astype(mx.float32)), ref_yk, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
