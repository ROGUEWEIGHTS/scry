# Depends on: io, json, math, pathlib, unittest, numpy, norm_fold.py, conjugacy_math.py, swiglu_tensor.py, cli.py, functional_math.py.
# Provides: fast synthetic CPU unit tests for MLP gauge & conjugacy upgrades (norm-folded mlp_gauge, conjugacy equivalence, and 3-site SwiGLU [SDW] invariant).
"""Pure-CPU synthetic unit tests for MLP gauge & conjugacy math upgrades."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


from scry.circuit_extras import analyze_mlp_layer
from scry.conjugacy_math import (
    analyze_depth_conjugacy,
    bilateral_operator_cosine,
    compact_endomorphism,
    conjugacy_operator_cosine,
    count_distinct_primitives,
    random_operator_conjugacy_null,
)
from scry.depth_reuse import conjugacy_fingerprint
from scry.functional_math import compare_functions, head_products
from scry.norm_fold import (
    analyze_norm_folded_mlp_gauge,
    is_gemma_unit_offset,
    resolve_mlp_norm_arrays,
)
from scry.swiglu_tensor import analyze_swiglu_3tensor, entropic_scaling_f_theta
from scry import cli


def _haar_orth(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


class TestMlpGaugeAndConjugacy(unittest.TestCase):
    def test_norm_folded_gemma3_recovers_hidden_planted_neurons(self):
        rng = np.random.default_rng(20260801)
        d_model, d_ff = 64, 128
        planted = list(range(16))

        # Construct uniform-norm W_gate, W_up, W_down so raw mlp_gauge is completely flat/uninformative.
        w_gate = rng.standard_normal((d_ff, d_model))
        w_gate /= np.linalg.norm(w_gate, axis=1, keepdims=True)
        w_up = rng.standard_normal((d_ff, d_model))
        w_up /= np.linalg.norm(w_up, axis=1, keepdims=True)

        # Planted neurons write strictly to channels 0..7; background writes strictly to channels 8..63.
        w_down = np.zeros((d_model, d_ff), dtype=np.float64)
        for j in planted:
            v = rng.standard_normal(8)
            w_down[:8, j] = v / np.linalg.norm(v)
        for j in range(16, d_ff):
            v = rng.standard_normal(d_model - 8)
            w_down[8:, j] = v / np.linalg.norm(v)

        # Gemma-3 ZeroCenteredRMSNorm: scale = 1 + w_post.
        # Channels 0..7 have w_post = +7.0 (scale = 8.0); channels 8..63 have w_post = -0.5 (scale = 0.5).
        w_post = np.full(d_model, -0.5, dtype=np.float64)
        w_post[:8] = 7.0

        res = analyze_norm_folded_mlp_gauge(
            w_gate, w_up, w_down,
            post_norm=w_post,
            post_norm_name="post_feedforward_layernorm",
            gemma_unit_offset=is_gemma_unit_offset("gemma3_text"),
            top_k=16,
        )
        self.assertTrue(res["norm_folded_mlp_gauge"]["gemma_unit_offset"])
        self.assertTrue(res["norm_folded_mlp_gauge"]["post_norm_folded"])
        self.assertEqual(res["norm_folded_mlp_gauge"]["post_norm_name"], "post_feedforward_layernorm")
        # Raw mlp_gauge is completely uniform (gini ~ 0); norm-folded recovers 16/16 planted neurons!
        self.assertLess(res["raw_mlp_gauge"]["gini"], 1e-6)
        self.assertGreater(res["norm_folded_mlp_gauge"]["gini"], 0.4)
        self.assertEqual(set(res["norm_folded_mlp_gauge"]["top_64_indices"]), set(planted))

        # Verify architectural norm resolution rules for Gemma-3, OLMo-2, and SmolLM3.
        ones = np.ones(d_model)
        gemma_r = resolve_mlp_norm_arrays(
            {"pre_feedforward_layernorm": ones, "post_feedforward_layernorm": ones, "post_attention_layernorm": ones},
            model_type="gemma3_text",
        )
        self.assertTrue(gemma_r["gemma_unit_offset"])
        self.assertEqual(gemma_r["pre_norm_name"], "pre_feedforward_layernorm")
        self.assertEqual(gemma_r["post_norm_name"], "post_feedforward_layernorm")

        olmo_r = resolve_mlp_norm_arrays(
            {"post_feedforward_layernorm": ones, "post_attention_layernorm": ones},
            model_type="olmo2",
        )
        self.assertFalse(olmo_r["gemma_unit_offset"])
        self.assertIsNone(olmo_r["pre_norm_name"])
        self.assertEqual(olmo_r["post_norm_name"], "post_feedforward_layernorm")

        smol_r = resolve_mlp_norm_arrays(
            {"post_attention_layernorm": ones},
            model_type="smollm3",
        )
        self.assertFalse(smol_r["gemma_unit_offset"])
        self.assertEqual(smol_r["pre_norm_name"], "post_attention_layernorm")
        self.assertIsNone(smol_r["post_norm_name"])

    def test_conjugacy_recovers_rotated_operator_and_counts_exact_primitives(self):
        rng = np.random.default_rng(20260802)
        d_model, d_h = 64, 8
        a1 = rng.standard_normal((d_h, d_model))
        b1 = rng.standard_normal((d_h, d_model))
        q_rot = _haar_orth(d_model, rng)
        # T2 = Q T1 Q^T => left2 = left1 @ Q^T, right2 = right1 @ Q^T
        a2, b2 = a1 @ q_rot.T, b1 @ q_rot.T

        t1, t2 = a1.T @ b1, a2.T @ b2
        raw_cos = float(np.sum(t1 * t2) / (np.linalg.norm(t1) * np.linalg.norm(t2)))
        self.assertLess(abs(raw_cos), 0.3)

        conj = conjugacy_operator_cosine(a1, b1, a2, b2)
        self.assertGreaterEqual(conj["conjugacy_cosine"], 0.99)
        self.assertGreaterEqual(conj["bilateral_cosine"], 0.9999)
        self.assertGreaterEqual(bilateral_operator_cosine(a1, b1, a2, b2), 0.9999)

        # Calibrated random null: independent operators share Wigner symmetric spectra (~0.80-0.88),
        # staying strictly below true conjugacy (>= 0.99) by > 0.10 margin.
        null_scores = random_operator_conjugacy_null(16, 12, n_ops=8, seed=99)
        self.assertLess(max(null_scores), 0.90)
        self.assertGreater(conj["conjugacy_cosine"] - max(null_scores), 0.10)

        # Plant 3 algebraically distinct structural primitives (copy +I, suppression -I, skew rotation)
        # replicated across 4 layers x 4 heads (= 16 heads) in independent random residual bases.
        u0 = _haar_orth(d_model, rng)[:, :d_h]
        v0 = _haar_orth(d_model, rng)[:, :d_h]
        skew_j = np.zeros((d_h, d_h), dtype=np.float64)
        for p in range(0, d_h, 2):
            skew_j[p, p + 1] = 1.0
            skew_j[p + 1, p] = -1.0
        templates = [
            (u0.T, u0.T, u0.T, u0.T),              # Primitive 0: +I copy/match head
            (u0.T, -u0.T, u0.T, -u0.T),            # Primitive 1: -I anti-copy/suppression head
            (u0.T, skew_j @ u0.T, u0.T, v0.T),     # Primitive 2: skew QK + orthogonal-shift OV head
        ]

        assignments = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
        layer_weights = {}
        head_cores = {}
        for l_idx in range(4):
            qs, ks, vs, os_ = [], [], [], []
            for h in range(4):
                p_idx = assignments[l_idx * 4 + h]
                rot = _haar_orth(d_model, rng)
                qt, kt, vt, ot = templates[p_idx]
                qs.append(qt @ rot.T)
                ks.append(kt @ rot.T)
                vs.append(vt @ rot.T)
                os_.append(ot @ rot.T)
            wq = np.vstack(qs)
            wk = np.vstack(ks)
            wv = np.vstack(vs)
            wo = np.vstack(os_).T
            layer_weights[l_idx] = (wq, wk, wv, wo)
            head_cores[l_idx] = conjugacy_fingerprint(wq, wk, wv, wo, 4, 4)

        report = analyze_depth_conjugacy(
            [0, 1, 2, 3], head_cores, thresholds=(0.7, 0.8, 0.9), d_model=d_model, head_dim=d_h, seed=12
        )
        for kind in ("joint", "qk", "ov"):
            curve = {c["tau"]: c for c in report["primitives"][kind]["curve"]}
            self.assertEqual(curve[0.8]["n_primitives_avg_linkage"], 3)
            self.assertEqual(curve[0.9]["n_primitives_connected"], 3)

        # End-to-end CLI --reuse-only --conjugacy check (using mocked weights).
        cfg = dict(
            num_hidden_layers=4, hidden_size=d_model, head_dim=d_h,
            num_attention_heads=4, num_key_value_heads=4,
        )
        name_map = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}

        def _mock_load(_, key):
            parts = key.split(".")
            l_id = int(parts[2])
            return layer_weights[l_id][name_map[parts[4]]].astype(np.float32)

        with patch.object(Path, "read_text", return_value=json.dumps(cfg)), \
                patch.object(cli, "load_tensor_f32", side_effect=_mock_load), \
                redirect_stdout(io.StringIO()):
            out = cli.run_scan(Path("."), reuse_only=True, conjugacy=True)
        self.assertIn("conjugacy", out["reuse"])
        joint_curve = {c["tau"]: c for c in out["reuse"]["conjugacy"]["primitives"]["joint"]["curve"]}
        self.assertEqual(joint_curve[0.8]["n_primitives_avg_linkage"], 3)
        json.dumps(out, allow_nan=False)

    def test_functional_math_bilateral_and_conjugacy_additive_fields(self):
        rng = np.random.default_rng(20260803)
        d = 6
        t1 = rng.standard_normal((d, d))
        q = _haar_orth(d, rng)
        t2 = q @ t1 @ q.T
        res = compare_functions(lambda x: x @ t1.T, lambda x: x @ t2.T, d, seed=5, count=24)
        self.assertGreaterEqual(res["bilateral_spectrum_cosine"], 0.99)
        self.assertGreaterEqual(res["bilateral_aligned_cosine"], 0.99)
        self.assertGreaterEqual(res["conjugacy_operator_cosine"], 0.98)

        # head_products also reports bilateral & conjugacy cosines on conjugated heads.
        a = {k: rng.standard_normal((1, 4, 16)) for k in "qkvo"}
        rot = _haar_orth(16, rng)
        b = {k: a[k] @ rot.T for k in "qkvo"}
        hp = head_products(a, b)
        self.assertGreaterEqual(hp["qk_conjugacy_cosine"], 0.98)
        self.assertGreaterEqual(hp["ov_conjugacy_cosine"], 0.98)
        self.assertGreaterEqual(hp["qk_bilateral_cosine"], 0.999)
        self.assertGreaterEqual(hp["ov_bilateral_cosine"], 0.999)

    def test_sdw_entropic_scaling_exact_identities_and_swiglu_separation(self):
        # 1. Exact GHZ diagonal tensor D_3(4) => F_theta = 4.0
        ghz = np.zeros((4, 4, 4), dtype=np.float64)
        for i in range(4):
            ghz[i, i, i] = 1.0
        s_ghz = entropic_scaling_f_theta(ghz)
        self.assertAlmostEqual(s_ghz["f_theta"], 4.0, places=4)

        # 2. Exact W-tensor |100>+|010>+|001> => F_theta = 2^{h_2(1/3)} ~ 1.88988 < 2.0
        w_t = np.zeros((2, 2, 2), dtype=np.float64)
        w_t[1, 0, 0] = w_t[0, 1, 0] = w_t[0, 0, 1] = 1.0
        expected_w = 2.0 ** (-(1.0 / 3.0) * math.log2(1.0 / 3.0) - (2.0 / 3.0) * math.log2(2.0 / 3.0))
        s_w = entropic_scaling_f_theta(w_t, max_iter=200)
        self.assertAlmostEqual(s_w["f_theta"], expected_w, places=3)
        self.assertLess(s_w["f_theta"], 1.95)

        # 3. Planted structured bilinear circuit vs norm- & 1D-mlp_gauge-matched high-rank lookup table.
        rng = np.random.default_rng(20260804)
        d_model, d_ff, k_alg = 48, 192, 4
        basis = _haar_orth(d_model, rng)[:, :k_alg]
        # Structured circuit: lives in 4D algebraic subspace + tiny 2% background noise.
        wg_s = rng.standard_normal((d_ff, k_alg)) @ basis.T + 0.02 * rng.standard_normal((d_ff, d_model))
        wu_s = rng.standard_normal((d_ff, k_alg)) @ basis.T + 0.02 * rng.standard_normal((d_ff, d_model))
        wd_s = (rng.standard_normal((d_ff, k_alg)) @ basis.T + 0.02 * rng.standard_normal((d_ff, d_model))).T

        # Matched random lookup table: identical per-neuron norms ||g_j||, ||u_j||, ||d_j|| to machine precision!
        def _match_row_norms(target: np.ndarray) -> np.ndarray:
            rand = rng.standard_normal(target.shape)
            rand /= np.linalg.norm(rand, axis=1, keepdims=True)
            return rand * np.linalg.norm(target, axis=1, keepdims=True)

        wg_r = _match_row_norms(wg_s)
        wu_r = _match_row_norms(wu_s)
        wd_r = _match_row_norms(wd_s.T).T

        # 1D mlp_gauge is completely blind (identical!) between the two circuits.
        m_s = analyze_mlp_layer(wg_s, wu_s, wd_s, include_3tensor=True, core_rank=16)
        m_r = analyze_mlp_layer(wg_r, wu_r, wd_r, include_3tensor=True, core_rank=16)
        self.assertAlmostEqual(m_s["raw_mlp_gauge"]["gini"], m_r["raw_mlp_gauge"]["gini"], places=4)
        self.assertAlmostEqual(m_s["raw_mlp_gauge"]["effective_rank"], m_r["raw_mlp_gauge"]["effective_rank"], places=4)

        # 3-site SwiGLU [SDW] invariant separates them decisively!
        t_s, t_r = m_s["swiglu_3tensor"], m_r["swiglu_3tensor"]
        self.assertLess(t_s["f_theta_over_r"], 0.45)
        self.assertGreater(t_r["f_theta_over_r"], 0.85)
        self.assertGreater(t_s["structure_gap"] - t_r["structure_gap"], 0.40)
        self.assertGreater(t_s["trilinear_subspace_alignment"]["mean"], 0.85)
        self.assertLess(t_r["trilinear_subspace_alignment"]["mean"], 0.50)
        self.assertGreater(t_s["slice_concentration"], t_r["slice_concentration"] + 0.30)
        json.dumps(m_s, allow_nan=False)

        # Regression: truncated analyze_swiglu_3tensor(canonical_balance=True) is strictly D-invariant under 50x diagonal skew
        from scry.mlp_gauge import apply_gated_mlp_diag_scale, sample_positive_diag_scales
        scales = sample_positive_diag_scales(wu_s.shape[0], kappa=50.0, rng=rng)
        wg_sk, wu_sk, wd_sk = apply_gated_mlp_diag_scale(wg_s, wu_s, wd_s, scales)
        t_bal0 = analyze_swiglu_3tensor(wg_s, wu_s, wd_s, core_rank=8, canonical_balance=True)
        t_bal1 = analyze_swiglu_3tensor(wg_sk, wu_sk, wd_sk, core_rank=8, canonical_balance=True)
        self.assertAlmostEqual(t_bal0["core_frob"], t_bal1["core_frob"], places=4)
        self.assertAlmostEqual(t_bal0["f_theta"], t_bal1["f_theta"], places=4)
        self.assertEqual(t_bal0["trilinear_subspace_alignment"], t_bal1["trilinear_subspace_alignment"])

        # Regression: an inactive neuron with zero down-leg and huge up-leg must not contaminate truncated subspaces
        wg_dead, wu_dead, wd_dead = wg_s.copy(), wu_s.copy(), wd_s.copy()
        wg_dead = np.vstack([wg_dead, rng.standard_normal((1, d_model)) * 500.0])
        wu_dead = np.vstack([wu_dead, rng.standard_normal((1, d_model)) * 1e6])
        wd_dead = np.hstack([wd_dead, np.zeros((d_model, 1))])
        t_dead = analyze_swiglu_3tensor(wg_dead, wu_dead, wd_dead, core_rank=8, canonical_balance=True)
        self.assertAlmostEqual(t_bal0["core_frob"], t_dead["core_frob"], places=10)
        self.assertAlmostEqual(t_bal0["f_theta"], t_dead["f_theta"], places=4)

    def test_cli_include_mlp_loads_gemma3_norms_and_3tensor(self):
        rng = np.random.default_rng(20260805)
        d_model, d_ff, n_h, n_kv, d_h = 32, 64, 4, 1, 8
        cfg = dict(
            model_type="gemma3_text", num_hidden_layers=2, hidden_size=d_model,
            intermediate_size=d_ff, num_attention_heads=n_h, num_key_value_heads=n_kv, head_dim=d_h,
        )
        tensors = {}
        for l_idx in range(2):
            p = f"model.layers.{l_idx}."
            tensors[p + "self_attn.q_proj.weight"] = rng.standard_normal((n_h * d_h, d_model)).astype(np.float32)
            tensors[p + "self_attn.k_proj.weight"] = rng.standard_normal((n_kv * d_h, d_model)).astype(np.float32)
            tensors[p + "self_attn.v_proj.weight"] = rng.standard_normal((n_kv * d_h, d_model)).astype(np.float32)
            tensors[p + "self_attn.o_proj.weight"] = rng.standard_normal((d_model, n_h * d_h)).astype(np.float32)
            tensors[p + "mlp.gate_proj.weight"] = rng.standard_normal((d_ff, d_model)).astype(np.float32)
            tensors[p + "mlp.up_proj.weight"] = rng.standard_normal((d_ff, d_model)).astype(np.float32)
            tensors[p + "mlp.down_proj.weight"] = rng.standard_normal((d_model, d_ff)).astype(np.float32)
            tensors[p + "pre_feedforward_layernorm.weight"] = rng.standard_normal(d_model).astype(np.float32) * 0.2
            tensors[p + "post_feedforward_layernorm.weight"] = rng.standard_normal(d_model).astype(np.float32) * 0.5

        def _mock_load(_, key):
            if key not in tensors:
                raise KeyError(key)
            return tensors[key]

        with patch.object(Path, "read_text", return_value=json.dumps(cfg)), \
                patch.object(cli, "load_tensor_f32", side_effect=_mock_load), \
                redirect_stdout(io.StringIO()):
            rep = cli.run_scan(Path("."), include_mlp=True, top_bus_sources=0)

        mlp0 = rep["layers"][0]["mlp"]
        self.assertTrue(mlp0["norm_folded_mlp_gauge"]["gemma_unit_offset"])
        self.assertTrue(mlp0["norm_folded_mlp_gauge"]["post_norm_folded"])
        self.assertTrue(mlp0["norm_folded_mlp_gauge"]["pre_norm_folded"])
        self.assertIn("swiglu_3tensor", mlp0)
        self.assertIn("f_theta", mlp0["swiglu_3tensor"])
        json.dumps(rep, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
