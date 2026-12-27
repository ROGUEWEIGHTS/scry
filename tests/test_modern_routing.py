# Depends on: contextlib, io, json, tempfile, unittest, pathlib, numpy, safetensors.numpy, scry.
# Provides: pure-CPU unit tests for header layout discovery, attention norm folding, Value-Residual OV scanning, attention gates, and Block AttnRes geometry.
"""Pure-CPU unit tests for modern routing diagnostics and layout auto-discovery in scry."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from scry.gauge_transforms import sample_haar_orthogonal
from scry.io_safetensors import list_tensor_keys
from scry.metrics import ScalingOptions
from scry.modern_routing import (
    analyze_attn_gate,
    analyze_block_attn_res,
    analyze_value_residual_layer,
    discover_checkpoint_layout,
    summarize_value_residual,
)
from scry.norm_fold import fold_attn_norms, resolve_attn_norms_from_loader, resolve_mlp_norms_from_loader
from scry.cli import parse_model_config, run_scan


class TestModernRouting(unittest.TestCase):
    def test_discover_checkpoint_layout_custom_and_standard(self):
        custom_keys = {
            "inner.tok_emb.weight",
            "inner.layers.0.attn.q_proj.weight",
            "inner.layers.0.attn.k_proj.weight",
            "inner.layers.0.attn.v_proj.weight",
            "inner.layers.0.attn.o_proj.weight",
            "inner.layers.0.attn.g_proj.weight",
            "inner.layers.1.attn.q_proj.weight",
            "inner.layers.1.attn.v_lambda",
            "inner.layers.0.mlp.gate_proj.weight",
            "inner.layers.0.attn_res_a.query",
            "inner.final_attn_res.query",
        }
        got = discover_checkpoint_layout(custom_keys, {"model_type": "reasoning_lm"})
        self.assertEqual(got["layer_prefix"], "inner.layers")
        self.assertEqual(got["attn_subpath"], "attn")
        self.assertEqual(got["mlp_subpath"], "mlp")
        self.assertEqual(got["value_residual_suffix"], "v_lambda")
        self.assertEqual(got["attn_gate_suffix"], "g_proj.weight")
        self.assertTrue(got["has_block_attn_res"])
        self.assertFalse(got["fused_qkv"])

        fused_keys = {
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
        }
        got_fused = discover_checkpoint_layout(fused_keys, {"model_type": "custom"})
        self.assertEqual(got_fused["layer_prefix"], "model.layers")
        self.assertEqual(got_fused["attn_subpath"], "self_attn")
        self.assertTrue(got_fused["fused_qkv"])
        self.assertTrue(got_fused["fused_gate_up"])
        self.assertIsNone(got_fused["value_residual_suffix"])
        self.assertFalse(got_fused["has_block_attn_res"])

    def test_fold_attn_norms_exact_bilinear_equivalence(self):
        rng = np.random.default_rng(7)
        d, n_h, n_kv, d_h = 32, 4, 2, 8
        wq = rng.standard_normal((n_h * d_h, d))
        wk = rng.standard_normal((n_kv * d_h, d))
        wv = rng.standard_normal((n_kv * d_h, d))
        wo = rng.standard_normal((d, n_h * d_h))
        pre = np.exp(rng.standard_normal(d) * 0.3)
        post = np.exp(rng.standard_normal(d) * 0.4)
        qn = np.exp(rng.standard_normal(d_h) * 0.25)
        kn = np.exp(rng.standard_normal(d_h) * 0.25)

        qf, kf, vf, of = fold_attn_norms(
            wq, wk, wv, wo, n_h, n_kv, pre_norm=pre, post_norm=post, q_norm=qn, k_norm=kn
        )
        # Explicit head-0 bilinear forms must match folded Q^T K and O V identically.
        x = rng.standard_normal((d, 5))
        q0_explicit = (qn[:, None] * (wq[:d_h] @ (pre[:, None] * x)))
        k0_explicit = (kn[:, None] * (wk[:d_h] @ (pre[:, None] * x)))
        np.testing.assert_allclose(qf[:d_h] @ x, q0_explicit, atol=1e-12)
        np.testing.assert_allclose(kf[:d_h] @ x, k0_explicit, atol=1e-12)
        v0_explicit = wv[:d_h] @ (pre[:, None] * x)
        o0_explicit = post[:, None] * (wo[:, :d_h] @ v0_explicit)
        np.testing.assert_allclose(of[:, :d_h] @ (vf[:d_h] @ x), o0_explicit, atol=1e-12)

        # Gemma (1 + w) unit offset check
        qf_g, _, _, of_g = fold_attn_norms(
            wq, wk, wv, wo, n_h, n_kv, pre_norm=np.zeros(d), post_norm=np.zeros(d), gemma_unit_offset=True
        )
        np.testing.assert_allclose(qf_g, wq, atol=1e-12)
        np.testing.assert_allclose(of_g, wo, atol=1e-12)

    def test_norm_resolution_sandwich_vs_llama_prenorm(self):
        # Standard Llama PreNorm: post_attention_layernorm is pre-MLP, NOT post-attn!
        llama_tensors = {
            "model.layers.0.input_layernorm.weight": np.ones(16),
            "model.layers.0.post_attention_layernorm.weight": np.full(16, 2.0),
        }
        meta_llama = {"layer_prefix": "model.layers", "attn_subpath": "self_attn", "model_type": "llama"}
        a_llama = resolve_attn_norms_from_loader(llama_tensors.get, 0, meta_llama)
        m_llama = resolve_mlp_norms_from_loader(llama_tensors.get, 0, meta_llama)
        self.assertEqual(a_llama["pre_norm_name"], "input_layernorm")
        self.assertIsNone(a_llama["post_norm_name"])
        self.assertEqual(m_llama["pre_norm_name"], "post_attention_layernorm")

        # Sandwich-Norm (SI-1 style): distinct attn_norm/post_attn_norm & mlp_norm/post_mlp_norm + QK norms
        si_tensors = {
            "inner.layers.0.attn_norm.weight": np.ones(16),
            "inner.layers.0.post_attn_norm.weight": np.full(16, 1.5),
            "inner.layers.0.mlp_norm.weight": np.ones(16),
            "inner.layers.0.post_mlp_norm.weight": np.full(16, 2.5),
            "inner.layers.0.attn.q_norm.weight": np.ones(4),
            "inner.layers.0.attn.k_norm.weight": np.ones(4),
        }
        meta_si = {"layer_prefix": "inner.layers", "attn_subpath": "attn", "model_type": "reasoning_lm"}
        a_si = resolve_attn_norms_from_loader(si_tensors.get, 0, meta_si)
        m_si = resolve_mlp_norms_from_loader(si_tensors.get, 0, meta_si)
        self.assertEqual(a_si["pre_norm_name"], "attn_norm")
        self.assertEqual(a_si["post_norm_name"], "post_attn_norm")
        self.assertEqual(a_si["q_norm_name"], "q_norm")
        self.assertEqual(a_si["k_norm_name"], "k_norm")
        self.assertEqual(m_si["pre_norm_name"], "mlp_norm")
        self.assertEqual(m_si["post_norm_name"], "post_mlp_norm")

    def test_value_residual_detects_v0_push_pull_and_phase_transition(self):
        rng = np.random.default_rng(19)
        d, n_h, n_kv, d_h = 64, 8, 2, 8
        q_orth = sample_haar_orthogonal(d, rng)[:, :d_h]
        v0 = rng.standard_normal((n_kv * d_h, d)) * 0.1
        v0[:d_h] = q_orth.T
        wo = rng.standard_normal((d, n_h * d_h)) * 0.05
        wo[:, 0:d_h] = q_orth            # H0: pure +I copy off V0
        wo[:, d_h : 2 * d_h] = -q_orth   # H1: pure -I suppress off V0

        vr = analyze_value_residual_layer(
            v0, wo, 1.7, n_h, n_kv, compare=True, unit_composites=True,
            solver=ScalingOptions(max_iter=200, tol=1e-6),
        )
        self.assertAlmostEqual(vr["effective_v0_share"], 1.0 / (1.0 + np.exp(-1.7)), places=5)
        self.assertIn(0, vr["v0_copy_heads"])
        self.assertIn(1, vr["v0_suppress_heads"])
        self.assertTrue(vr["ov_v0"]["unit_normalized"])
        self.assertEqual(len(vr["ov_v0"]["retention"]), n_h)

        rows = [
            {"layer": 1, "value_residual": {"effective_v0_share": 0.02, "v0_copy_heads": [], "v0_suppress_heads": []}},
            {"layer": 2, "value_residual": {"effective_v0_share": 0.05, "v0_copy_heads": [], "v0_suppress_heads": []}},
            {"layer": 3, "value_residual": vr},
        ]
        summary = summarize_value_residual(rows)
        self.assertEqual(summary["phase_transition_layer"], 3)
        self.assertEqual(summary["high_v0_layers"], [3])
        self.assertEqual(summary["v0_push_pull_layers"], [3])
        self.assertTrue(summary["l00_v0_load_bearing"])

    def test_attn_gate_and_block_attn_res(self):
        rng = np.random.default_rng(23)
        d, n_h, d_h = 32, 4, 8
        wq = rng.standard_normal((n_h * d_h, d))
        _, _, vh0 = np.linalg.svd(wq[:d_h], full_matrices=False)
        gp = rng.standard_normal((n_h, d)) * 0.5
        gp[0] = vh0[0] * 2.0  # Exact alignment with H0's top right singular vector
        gate = analyze_attn_gate(gp, n_h, w_q=wq)
        self.assertAlmostEqual(gate["head_norms"][0], 2.0, places=4)
        self.assertAlmostEqual(gate["q_top_sv_abs_cosine"][0], 1.0, places=4)

        # Rank-1 aligned Block AttnRes highway -> effective_rank ~ 1.0, cosine ~ 1.0
        v_dir = np.ones(d)
        res_aligned = analyze_block_attn_res(
            [("L00.attn_res_a", v_dir), ("L01.attn_res_a", 2.0 * v_dir), ("final_attn_res", 3.0 * v_dir)],
            key_norms=[("L00.attn_res_a", np.full(d, 1.25))],
        )
        self.assertAlmostEqual(res_aligned["query_effective_rank"], 1.0, places=4)
        self.assertAlmostEqual(res_aligned["mean_offdiag_cosine"], 1.0, places=4)
        self.assertAlmostEqual(res_aligned["key_norm_rms"]["L00.attn_res_a"], 1.25, places=4)

    def test_end_to_end_custom_checkpoint_run_scan(self):
        rng = np.random.default_rng(42)
        d, n_h, n_kv, d_h, d_ff, n_layers = 32, 4, 2, 8, 48, 3
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            cfg = {
                "model_type": "reasoning_lm",
                "hidden_size": d,
                "num_hidden_layers": n_layers,
                "num_attention_heads": n_h,
                "num_key_value_heads": n_kv,
                "intermediate_size": d_ff,
            }
            (mdir / "config.json").write_text(json.dumps(cfg))
            tensors: dict[str, np.ndarray] = {}
            q_orth = sample_haar_orthogonal(d, rng)[:, :d_h].astype(np.float32)
            for L in range(n_layers):
                p = f"inner.layers.{L}"
                tensors[f"{p}.attn.q_proj.weight"] = (rng.standard_normal((n_h * d_h, d)) * 0.2).astype(np.float32)
                tensors[f"{p}.attn.k_proj.weight"] = (rng.standard_normal((n_kv * d_h, d)) * 0.2).astype(np.float32)
                wv = (rng.standard_normal((n_kv * d_h, d)) * 0.2).astype(np.float32)
                wo = (rng.standard_normal((d, n_h * d_h)) * 0.2).astype(np.float32)
                if L == 0:
                    wv[:d_h] = q_orth.T
                if L == 2:
                    wo[:, :d_h] = q_orth  # Pure +I V0 copy head at L2
                tensors[f"{p}.attn.v_proj.weight"] = wv
                tensors[f"{p}.attn.o_proj.weight"] = wo
                tensors[f"{p}.attn.g_proj.weight"] = (rng.standard_normal((n_h, d)) * 0.3).astype(np.float32)
                tensors[f"{p}.attn.q_norm.weight"] = np.ones(d_h, dtype=np.float32)
                tensors[f"{p}.attn.k_norm.weight"] = np.ones(d_h, dtype=np.float32)
                tensors[f"{p}.attn_norm.weight"] = np.ones(d, dtype=np.float32)
                tensors[f"{p}.post_attn_norm.weight"] = np.full(d, 0.5 * (L + 1), dtype=np.float32)
                tensors[f"{p}.mlp_norm.weight"] = np.ones(d, dtype=np.float32)
                tensors[f"{p}.post_mlp_norm.weight"] = np.full(d, 1.0 + L, dtype=np.float32)
                tensors[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((d_ff, d)) * 0.2).astype(np.float32)
                tensors[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((d_ff, d)) * 0.2).astype(np.float32)
                tensors[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((d, d_ff)) * 0.2).astype(np.float32)
                if L > 0:
                    tensors[f"{p}.attn.v_lambda"] = np.array(-3.0 if L == 1 else 2.0, dtype=np.float32)
                tensors[f"{p}.attn_res_a.query"] = np.ones(d, dtype=np.float32) * (L + 1)
                tensors[f"{p}.attn_res_a.key_norm.weight"] = np.ones(d, dtype=np.float32)
            tensors["inner.final_attn_res.query"] = np.ones(d, dtype=np.float32) * 4.0
            save_file(tensors, str(mdir / "model.safetensors"))

            self.assertIn("inner.layers.2.attn.v_lambda", list_tensor_keys(mdir))
            meta = parse_model_config(mdir)
            self.assertEqual(meta["layer_prefix"], "inner.layers")
            self.assertEqual(meta["attn_subpath"], "attn")

            with redirect_stdout(io.StringIO()):
                report = run_scan(
                    mdir, budget=0.5, policy="unit_ov_qk", top_bus_sources=2, subspace_k=4,
                    source_rank=8, compare=True, unit_composites=True, include_mlp=True,
                    fold_attn_norms=True, min_team_size=2, solver=ScalingOptions(max_iter=100, tol=1e-5),
                )
            self.assertEqual(len(report["layers"]), 3)
            self.assertTrue(report["layers"][0]["attn_norms"]["folded"])
            self.assertIn("attn_gate", report["layers"][0])
            self.assertIn("value_residual", report["layers"][2])
            self.assertIn(0, report["layers"][2]["value_residual"]["v0_copy_heads"])
            self.assertEqual(report["value_residual_summary"]["phase_transition_layer"], 2)
            self.assertEqual(report["block_attn_res"]["n_queries"], 4)
            self.assertAlmostEqual(report["block_attn_res"]["mean_offdiag_cosine"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
