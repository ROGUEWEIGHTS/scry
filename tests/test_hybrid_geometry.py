# Depends on: contextlib, hashlib, io, json, math, pathlib, struct, sys, tempfile, unittest, numpy, safetensors.numpy, tokenizers (optional), hybrid_geometry.py, scan_hybrid.py, diagnostics.py, core.py.
# Provides: fast synthetic pure-CPU unit tests for Gated DeltaNet gauge invariance, decay/conv math, hybrid bus coupling, readout alignment, head prediction controls, and end-to-end CLI scans.
"""Fast pure-CPU synthetic unit tests for hybrid_geometry.py and scan_hybrid.py."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from safetensors.numpy import save_file


from scry.diagnostics import prepare_readers  # noqa: E402
from scry.hybrid_geometry import (  # noqa: E402
    analyze_full_attn_extras,
    analyze_gated_deltanet_layer,
    analyze_readout_alignment,
    orthonormal_row_basis,
    prepare_indexer_readers,
    scan_hybrid_bus_coupling,
    select_head_predictions,
)
from scry import scan_hybrid  # noqa: E402
from scry.core import ScalingOptions  # noqa: E402


def _write_bf16_safetensors(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a valid BF16 safetensors file directly from float32/64 numpy arrays."""
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for key, arr in arrays.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        u16 = (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        header[key] = {"dtype": "BF16", "shape": list(f32.shape), "data_offsets": [offset, offset + len(u16)]}
        chunks.append(u16)
        offset += len(u16)
    h_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(h_bytes)))
        f.write(h_bytes)
        for c in chunks:
            f.write(c)


def _write_synthetic_tokenizer(path: Path) -> bool:
    """Create a tiny valid HuggingFace tokenizer.json covering letters and whitespace tokens."""
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Split
    except ImportError:
        path.write_text("{}", encoding="utf-8")
        return False
    vocab = {"<unk>": 0}
    tokens = [chr(c) for c in range(97, 123)] + [chr(c) for c in range(65, 91)] + ["\n", " ", "\n\n", "\t"]
    for t in tokens:
        vocab[t] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Split(pattern="", behavior="isolated")
    tok.save(str(path))
    return True


def _make_hybrid_checkpoint(
    root: Path, *, qwen4: bool, bf16: bool = False, seed: int = 11,
) -> Path:
    """Create a tiny synthetic Qwen4-like or Qwen3.5-like safetensors checkpoint on disk."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    d_model = 24
    n_k, d_k, n_v, d_v, k_len = 2, 4, 4, 3, 4
    n_heads, n_kv, head_dim = 4, 2, 4
    key_dim, val_dim = n_k * d_k, n_v * d_v
    layer_types = ["linear_attention", "linear_attention", "full_attention"]
    prefix = "model.language_model.layers" if qwen4 else "model.layers"

    tcfg = {
        "model_type": "qwen4_moe_text" if qwen4 else "qwen3_5_text",
        "num_hidden_layers": len(layer_types), "hidden_size": d_model, "layer_types": layer_types,
        "linear_num_key_heads": n_k, "linear_key_head_dim": d_k,
        "linear_num_value_heads": n_v, "linear_value_head_dim": d_v, "linear_conv_kernel_dim": k_len,
        "num_attention_heads": n_heads, "num_key_value_heads": n_kv, "head_dim": head_dim,
        "output_gate_type": "sigmoid" if qwen4 else None,
        "attn_output_gate": True if qwen4 else False,
    }
    if qwen4:
        tcfg.update(indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=4)
        cfg = {"model_type": "qwen4_moe", "text_config": tcfg}
    else:
        cfg = tcfg
    (root / "config.json").write_text(json.dumps(cfg))

    tensors: dict[str, np.ndarray] = {}
    for l_idx, ltype in enumerate(layer_types):
        if ltype == "linear_attention":
            lp = f"{prefix}.{l_idx}.linear_attn."
            tensors[lp + "in_proj_qkv.weight"] = rng.normal(0, 0.2, size=(2 * key_dim + val_dim, d_model)).astype(np.float32)
            tensors[lp + "out_proj.weight"] = rng.normal(0, 0.2, size=(d_model, val_dim)).astype(np.float32)
            tensors[lp + "A_log"] = rng.uniform(-2.0, -0.2, size=(n_v,)).astype(np.float32)
            tensors[lp + "dt_bias"] = rng.uniform(-1.0, 0.5, size=(n_v,)).astype(np.float32)
            tensors[lp + "conv1d.weight"] = rng.normal(0, 0.3, size=(2 * key_dim + val_dim, 1, k_len)).astype(np.float32)
            tensors[lp + "in_proj_z.weight"] = rng.normal(0, 0.2, size=(val_dim, d_model)).astype(np.float32)
            tensors[lp + "in_proj_a.weight"] = rng.normal(0, 0.2, size=(n_v, d_model)).astype(np.float32)
            tensors[lp + "in_proj_b.weight"] = rng.normal(0, 0.2, size=(n_v, d_model)).astype(np.float32)
        else:
            sp = f"{prefix}.{l_idx}.self_attn."
            q_rows = (2 if qwen4 else 1) * n_heads * head_dim
            tensors[sp + "q_proj.weight"] = rng.normal(0, 0.2, size=(q_rows, d_model)).astype(np.float32)
            tensors[sp + "k_proj.weight"] = rng.normal(0, 0.2, size=(n_kv * head_dim, d_model)).astype(np.float32)
            tensors[sp + "v_proj.weight"] = rng.normal(0, 0.2, size=(n_kv * head_dim, d_model)).astype(np.float32)
            tensors[sp + "o_proj.weight"] = rng.normal(0, 0.2, size=(d_model, n_heads * head_dim)).astype(np.float32)
            if qwen4:
                tensors[sp + "indexer.index_qk_proj.weight"] = rng.normal(0, 0.2, size=((2 + 1) * 4, d_model)).astype(np.float32)

    tensors["lm_head.weight"] = rng.normal(0, 0.2, size=(64, d_model)).astype(np.float32)
    if bf16:
        _write_bf16_safetensors(root / "model.safetensors", tensors)
    else:
        save_file(tensors, str(root / "model.safetensors"))
    if qwen4:
        _write_synthetic_tokenizer(root / "tokenizer.json")
    return root


class HybridGeometryTests(unittest.TestCase):
    def test_gauge_invariance_od_and_gldv(self):
        rng = np.random.default_rng(101)
        n_k, d_k, n_v, d_v, d_model = 2, 4, 4, 3, 12
        key_dim, val_dim = n_k * d_k, n_v * d_v
        w_qkv = rng.normal(size=(2 * key_dim + val_dim, d_model))
        w_o = rng.normal(size=(d_model, val_dim))
        a_log = rng.uniform(-2.0, 0.0, size=(n_v,))
        dt_bias = rng.uniform(-1.0, 1.0, size=(n_v,))
        solver = ScalingOptions(max_iter=800, tol=1e-10)

        base, _ = analyze_gated_deltanet_layer(
            w_qkv, w_o, a_log, dt_bias, n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v,
            subspace_k=4, seed=42, solver=solver,
        )
        self.assertTrue(base["unit_ov"]["scaling"]["raw"]["converged"])
        # Apply arbitrary per-head GL(d_v) gauge: W_{O,h} -> W_{O,h} G_h^{-1}, W_{V,h} -> G_h W_{V,h}.
        wo_gl = w_o.reshape(d_model, n_v, d_v).copy()
        wv_gl = w_qkv[2 * key_dim :].reshape(n_v, d_v, d_model).copy()
        for h in range(n_v):
            g = rng.normal(size=(d_v, d_v)) + 2.5 * np.eye(d_v)
            wo_gl[:, h, :] = wo_gl[:, h, :] @ np.linalg.inv(g)
            wv_gl[h, :, :] = g @ wv_gl[h, :, :]
        wqkv_gl = np.vstack([w_qkv[: 2 * key_dim], wv_gl.reshape(val_dim, d_model)])
        res_gl, _ = analyze_gated_deltanet_layer(
            wqkv_gl, wo_gl.reshape(d_model, val_dim), a_log, dt_bias,
            n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v, subspace_k=4, seed=42, solver=solver,
        )
        rel = lambda a, b: abs(a - b) / max(abs(a), 1.0)
        self.assertLess(rel(base["unit_ov"]["raw_cond"], res_gl["unit_ov"]["raw_cond"]), 1e-10)
        self.assertLess(rel(base["unit_ov"]["m1_collapse"], res_gl["unit_ov"]["m1_collapse"]), 1e-10)
        np.testing.assert_allclose(base["unit_ov"]["retention"], res_gl["unit_ov"]["retention"], atol=1e-10)
        np.testing.assert_allclose(base["ov_frob"], res_gl["ov_frob"], atol=1e-11)
        np.testing.assert_allclose(base["head_bus_score"], res_gl["head_bus_score"], atol=1e-10)
        np.testing.assert_allclose(base["head_unified_ov_score"], res_gl["head_unified_ov_score"], atol=1e-10)
        np.testing.assert_allclose(base["ov_sign"]["trace_norm"], res_gl["ov_sign"]["trace_norm"], atol=1e-11)
        np.testing.assert_allclose(base["ov_sign"]["eig_balance"], res_gl["ov_sign"]["eig_balance"], atol=1e-11)

        # Also apply simultaneous O(D) residual rotation + GL(d_v).
        r_mat, _ = np.linalg.qr(rng.normal(size=(d_model, d_model)))
        wo_od = r_mat @ wo_gl.reshape(d_model, val_dim)
        wqkv_od = wqkv_gl @ r_mat.T
        res_od, _ = analyze_gated_deltanet_layer(
            wqkv_od, wo_od, a_log, dt_bias, n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v,
            subspace_k=4, seed=42, solver=solver,
        )
        self.assertLess(rel(base["unit_ov"]["raw_cond"], res_od["unit_ov"]["raw_cond"]), 1e-10)
        np.testing.assert_allclose(base["unit_ov"]["retention"], res_od["unit_ov"]["retention"], atol=1e-10)
        np.testing.assert_allclose(base["ov_frob"], res_od["ov_frob"], atol=1e-11)
        np.testing.assert_allclose(base["head_bus_score"], res_od["head_bus_score"], atol=1e-10)
        np.testing.assert_allclose(base["head_unified_ov_score"], res_od["head_unified_ov_score"], atol=1e-10)
        np.testing.assert_allclose(base["ov_sign"]["trace_norm"], res_od["ov_sign"]["trace_norm"], atol=1e-11)
        np.testing.assert_allclose(base["ov_sign"]["eig_balance"], res_od["ov_sign"]["eig_balance"], atol=1e-11)

    def test_decay_and_conv1d_math(self):
        rng = np.random.default_rng(7)
        n_k, d_k, n_v, d_v, d_model, k_len = 2, 4, 4, 4, 16, 4
        key_dim, val_dim = n_k * d_k, n_v * d_v
        w_qkv = rng.normal(size=(2 * key_dim + val_dim, d_model))
        w_o = rng.normal(size=(d_model, val_dim))
        # Analytic points: softplus(0)=ln(2), softplus(ln(e-1))=1.0, softplus(ln(e^2-1))=2.0
        a_log = np.array([0.0, math.log(0.5), -10.0, math.log(2.0)])
        dt_bias = np.array([0.0, math.log(math.e - 1.0), 0.0, math.log(math.e**2 - 1.0)])

        conv = np.zeros((2 * key_dim + val_dim, 1, k_len))
        conv[:key_dim, 0, -1] = 1.0  # Q: 100% current token -> 0 history
        conv[key_dim : 2 * key_dim, 0, 0] = 2.0  # K: 100% oldest tap -> 1.0 history
        # V heads: h0 pure current, h1 pure history, h2 75% history / 25% current, h3 uniform
        conv[2 * key_dim + 0 * d_v : 2 * key_dim + 1 * d_v, 0, 3] = 1.0
        conv[2 * key_dim + 1 * d_v : 2 * key_dim + 2 * d_v, 0, 1] = 1.0
        conv[2 * key_dim + 2 * d_v : 2 * key_dim + 3 * d_v, 0, 0] = math.sqrt(3.0)
        conv[2 * key_dim + 2 * d_v : 2 * key_dim + 3 * d_v, 0, 3] = 1.0
        conv[2 * key_dim + 3 * d_v : 2 * key_dim + 4 * d_v, 0, :] = 1.0

        row, _ = analyze_gated_deltanet_layer(
            w_qkv, w_o, a_log, dt_bias, n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v,
            conv_weight=conv, subspace_k=4, solver=ScalingOptions(max_iter=5, tol=1e-2),
        )
        # Head 0: rate=ln(2), alpha=0.5, hl=1.0; Head 1: rate=0.5, hl=2*ln(2); Head 3: rate=4.0, hl=ln(2)/4
        self.assertAlmostEqual(row["decay"]["decay_rate_0"][0], math.log(2.0), places=12)
        self.assertAlmostEqual(row["decay"]["alpha_0"][0], 0.5, places=12)
        self.assertAlmostEqual(row["decay"]["half_life_tokens"][0], 1.0, places=12)
        self.assertAlmostEqual(row["decay"]["survival_6tok"][0], 0.5**6, places=12)
        self.assertAlmostEqual(row["decay"]["decay_rate_0"][1], 0.5, places=12)
        self.assertAlmostEqual(row["decay"]["half_life_tokens"][1], 2.0 * math.log(2.0), places=12)
        self.assertAlmostEqual(row["decay"]["decay_rate_0"][3], 4.0, places=12)
        self.assertGreater(row["decay"]["half_life_tokens"][2], 1e4)
        self.assertAlmostEqual(row["conv1d"]["q_history_energy_frac"], 0.0, places=6)
        self.assertAlmostEqual(row["conv1d"]["k_history_energy_frac"], 1.0, places=6)
        np.testing.assert_allclose(row["conv1d"]["v_history_energy_frac"], [0.0, 1.0, 0.75, 0.75], atol=1e-6)

    def test_planted_bus_coupling_and_indexer_extras(self):
        rng = np.random.default_rng(23)
        d_model, rank = 128, 6
        q_orth, _ = np.linalg.qr(rng.normal(size=(d_model, 2 * rank)))
        u_planted, u_null = q_orth[:, :rank], q_orth[:, rank:]

        # Planted full-attn Q & indexer Q/K reading strongly from u_planted; V stays isotropic.
        n_heads, n_kv, head_dim = 8, 2, 8
        idx_h, idx_kv, idx_d = 4, 1, 8
        w_q = 0.02 * rng.normal(size=(n_heads * head_dim, d_model))
        w_q[:rank] += 2.0 * u_planted.T
        w_gate = 0.5 * rng.normal(size=(n_heads * head_dim, d_model))
        w_q_full = np.concatenate([w_q.reshape(n_heads, head_dim, d_model), w_gate.reshape(n_heads, head_dim, d_model)], axis=1).reshape(2 * n_heads * head_dim, d_model)
        w_k = 0.02 * rng.normal(size=(n_kv * head_dim, d_model))
        w_k[:rank] += 2.0 * u_planted.T
        w_v = rng.normal(size=(n_kv * head_dim, d_model))
        w_o = rng.normal(size=(d_model, n_heads * head_dim))

        w_idx = 0.02 * rng.normal(size=((idx_h + idx_kv) * idx_d, d_model))
        w_idx[:rank] += 2.0 * u_planted.T
        w_idx[idx_h * idx_d : idx_h * idx_d + rank] += 2.0 * u_planted.T

        rec_bases = {1: {"u_all": u_planted, "u_long": u_planted}, 2: {"u_all": u_null, "u_long": u_null}}
        res = scan_hybrid_bus_coupling(
            rec_bases, {3: prepare_readers(w_q, w_k, w_v)},
            {3: prepare_indexer_readers(w_idx, idx_h, idx_kv, idx_d)}, pullback_k=rank,
        )
        by_src = {e["source_layer"]: e["u_long"] for e in res["edges"]}
        self.assertGreater(by_src[1]["q_enrichment"], 10.0)
        self.assertGreater(by_src[1]["k_enrichment"], 10.0)
        self.assertGreater(by_src[1]["indexer_enrichment"], 10.0)
        self.assertLess(by_src[2]["q_enrichment"], 2.0)
        self.assertLess(by_src[2]["indexer_enrichment"], 2.0)

        extras = analyze_full_attn_extras(
            w_q_full, w_k, w_v, w_o, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim,
            split_gated_q=True, w_index_qk=w_idx,
            indexer_n_heads=idx_h, indexer_kv_heads=idx_kv, indexer_head_dim=idx_d,
        )
        self.assertEqual(len(extras["gate_to_query_ratio"]), n_heads)
        self.assertGreater(extras["indexer"]["kv_group_overlap"][0]["q_enrichment"], 5.0)
        self.assertGreater(extras["indexer"]["kv_group_overlap"][0]["k_enrichment"], 5.0)

    def test_readout_alignment_and_norm_matched_predictions(self):
        rng = np.random.default_rng(31)
        d_model, n_v, d_v = 96, 8, 4
        q_orth, _ = np.linalg.qr(rng.normal(size=(d_model, 12)))
        u_let, u_ws = orthonormal_row_basis(q_orth[:, :8].T), orthonormal_row_basis(q_orth[:, 8:12].T)
        wo_h = 0.02 * rng.normal(size=(d_model, n_v, d_v))
        wo_h[:, 0, :] = u_let[:, :d_v] * 3.0  # head 0 writes pure letters
        wo_h[:, 1, :] = u_ws[:, :d_v] * 3.0   # head 1 writes pure whitespace
        align = analyze_readout_alignment(wo_h.reshape(d_model, n_v * d_v), n_v, {"letters": u_let, "whitespace": u_ws})
        self.assertGreater(align["groups"]["letters"]["head_enrichment"][0], 8.0)
        self.assertGreater(align["groups"]["whitespace"]["head_enrichment"][1], 15.0)
        self.assertIsNone(align["contrasts"]["letters_vs_whitespace"]["head_ratio"][0])

        # Verify norm-matched controls skip dead/zero-norm heads that bottom-score selection picks.
        fake_row = {
            "layer": 25,
            "head_bus_score": [0.95, 0.90, 0.85, 0.80, 0.50, 0.45, 0.40, 0.35, 0.12, 0.11, 0.10, 0.09, 0.04, 0.03, 0.02, 0.01],
            "o_frob":         [10.0, 10.0, 10.0, 10.0,  9.0,  9.0,  9.0,  9.0, 10.1,  9.9, 10.0,  9.8, 0.01, 0.01, 0.01, 0.01],
        }
        pred_nm = select_head_predictions(fake_row, top_k=4, control_strategy="norm_matched")
        pred_bot = select_head_predictions(fake_row, top_k=4, control_strategy="bottom")
        self.assertEqual(pred_nm["candidate_heads"], [0, 1, 2, 3])
        self.assertEqual(pred_bot["control_heads"], [15, 14, 13, 12])
        self.assertEqual(set(pred_nm["control_heads"]), {8, 9, 10, 11})
        self.assertTrue(set(pred_nm["candidate_heads"]).isdisjoint(pred_nm["control_heads"]))
        self.assertAlmostEqual(pred_nm["o_frob_ratio"], 0.995, places=3)
        self.assertLess(pred_bot["o_frob_ratio"], 0.01)

    def test_end_to_end_cli_qwen4_bf16_and_qwen35(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            q4_dir = _make_hybrid_checkpoint(tmp_path / "qwen4", qwen4=True, bf16=True)
            out_json = tmp_path / "report.json"
            pred_path = tmp_path / "preds.json"
            argv = [
                "scan_hybrid.py", "--model-dir", str(q4_dir), "--out", str(out_json),
                "--max-iter", "80", "--tol", "1e-5", "--subspace-k", "4",
                "--freeze-predictions", str(pred_path), "--target-layers", "0", "1", "--top-k", "2",
            ]
            with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                scan_hybrid.main()
            rep4 = json.loads(out_json.read_text())
            self.assertEqual(rep4["schema_version"], "hybrid_geometry_scan.v1")
            self.assertEqual(rep4["config"]["layer_prefix"], "model.language_model.layers")
            self.assertTrue(rep4["config"]["has_indexer"])
            try:
                import tokenizers as _tok_mod  # noqa: F401
                has_tok = True
            except ImportError:
                has_tok = False
            self.assertEqual(rep4["lm_head_alignment"]["status"], "ok" if has_tok else "skipped_missing_tokenizers")
            self.assertEqual(len(rep4["linear_layers"]), 2)
            self.assertEqual(len(rep4["full_layers"]), 1)
            self.assertIsNotNone(rep4["full_layers"][0]["indexer"])
            self.assertEqual(rep4["bus_coupling"]["tested_pairs"], 2)
            self.assertIn("indexer_enrichment", rep4["bus_coupling"]["edges"][0]["u_long"])
            if has_tok:
                self.assertIn("readout_alignment", rep4["linear_layers"][0])

            # Verify missing tokenizers and Windows (resource=None) degrade cleanly without crashing
            with mock.patch.dict(sys.modules, {"tokenizers": None}), mock.patch.object(scan_hybrid, "resource", None):
                with redirect_stdout(io.StringIO()):
                    rep_no_tok = scan_hybrid.run_hybrid_scan(
                        q4_dir, subspace_k=4, pullback_k=4, seed=11, solver=ScalingOptions(max_iter=80, tol=1e-5),
                    )
            self.assertEqual(rep_no_tok["lm_head_alignment"]["status"], "skipped_missing_tokenizers")
            self.assertIsNone(rep_no_tok["timing_and_memory"]["peak_rss_mb"])

            # Verify --out colliding with --freeze-predictions fails fast
            bad_argv = ["scan_hybrid.py", "--model-dir", str(q4_dir), "--out", str(pred_path), "--freeze-predictions", str(pred_path)]
            with mock.patch.object(sys, "argv", bad_argv):
                with self.assertRaises(ValueError):
                    scan_hybrid.main()

            # Verify SHA-256 sidecar matches frozen predictions byte-for-byte.
            sha_path = Path(rep4["frozen_predictions"]["sha256_path"])
            self.assertTrue(pred_path.exists() and sha_path.exists())
            actual_sha = hashlib.sha256(pred_path.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, rep4["frozen_predictions"]["sha256"])
            self.assertTrue(sha_path.read_text().startswith(actual_sha + "  preds.json"))

            q35_dir = _make_hybrid_checkpoint(tmp_path / "qwen35", qwen4=False, bf16=False)
            with redirect_stdout(io.StringIO()):
                rep35 = scan_hybrid.run_hybrid_scan(
                    q35_dir, subspace_k=4, pullback_k=4, seed=99,
                    solver=ScalingOptions(max_iter=80, tol=1e-5), skip_lm_head=True,
                )
            self.assertEqual(rep35["config"]["layer_prefix"], "model.layers")
            self.assertFalse(rep35["config"]["has_indexer"])
            self.assertFalse(rep35["config"]["split_gated_q"])
            self.assertIsNone(rep35["full_layers"][0]["indexer"])
            self.assertEqual(rep35["lm_head_alignment"]["status"], "skipped_by_flag")


if __name__ == "__main__":
    unittest.main()
