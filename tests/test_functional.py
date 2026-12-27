# Depends on: json, numpy, pathlib, safetensors, scry, tempfile, unittest.
# Provides: NumPy and unittest checks for planted equivalences and scry replacement replay.
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scry import cli
from scry.functional_components import Component
from scry.functional_math import compare_functions, cosine, head_products, weight_cosine
from scry.functional_compare import selector


class FunctionalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(36)

    def test_alignment_and_scale(self):
        rotation = np.linalg.qr(self.rng.normal(size=(6, 6)))[0]
        result = compare_functions(lambda x: x, lambda x: 2*x@rotation, 6, 3)
        self.assertAlmostEqual(result["aligned_operator_cosine"], 1)
        self.assertAlmostEqual(result["spectrum_cosine"], 1)
        self.assertLess(result["composite_cosine"], .5)
        self.assertGreater(result["relative_response_error"], 1)
        self.assertLess(max(result["principal_angles_deg"]), 1e-4)

    def test_rank_and_null(self):
        result = compare_functions(lambda x: x, lambda x: x*0, 5, 1)
        self.assertEqual(result["subspace_ranks"], [5, 0])
        self.assertEqual(result["principal_angles_deg"], [])
        for key in ("composite_cosine", "aligned_operator_cosine", "spectrum_cosine",
                    "probe_response_cosine"):
            self.assertIsNone(result[key])
        json.dumps(result, allow_nan=False)

    def test_faint_orthogonal_donor(self):
        result = compare_functions(lambda x: x[..., :1]*[1, 0],
                                   lambda x: x[..., :1]*[0, 1e-12], 2, 1)
        self.assertAlmostEqual(result["aligned_operator_cosine"], 1)
        self.assertAlmostEqual(result["composite_cosine"], 0)

    def test_different_width_mlp(self):
        a = {k: self.rng.normal(size=(4, 4)) for k in ("gate", "up", "down")}
        b = {k: np.vstack((v, v)) for k, v in a.items()}
        b["down"] = np.hstack((a["down"], a["down"]))/2
        self.assertIsNone(weight_cosine(a, b))
        result = compare_functions(*(Component("mlp", w, 1e4, 1e-5) for w in (a, b)), 4, 2)
        self.assertAlmostEqual(result["composite_cosine"], 1)
        self.assertAlmostEqual(result["relative_response_error"], 0)

    def test_head_rotation_and_causality(self):
        a = {k: self.rng.normal(size=(1, 4, 8)) for k in "qkvo"}
        r = np.linalg.qr(self.rng.normal(size=(4, 4)))[0]
        b = dict(a, v=r @ a["v"], o=r @ a["o"])
        self.assertLess(weight_cosine(a, b), .99)
        self.assertAlmostEqual(head_products(a, b)["ov_cosine"], 1)
        x = self.rng.normal(size=(3, 4, 8))
        y = Component("heads", a, 1e4, 1e-5)(x)
        x[:, -1] *= 4
        np.testing.assert_allclose(y[:, :-1], Component("heads", b, 1e4, 1e-5)(x)[:, :-1])
        b["q"] = -a["q"]
        self.assertAlmostEqual(head_products(a, b)["qk_cosine"], -1)
        b["v"] = self.rng.normal(size=(1, 4, 8))
        self.assertAlmostEqual(head_products(a, b)["ov_cosine"], cosine(
            a["o"][0].T @ a["v"][0], b["o"][0].T @ b["v"][0]))

    def test_selectors(self):
        meta = dict(num_layers=3, n_heads=2)
        for bad in ("-1:block", "3:mlp", "0:heads=0,0", "0:heads=2", "0:head="):
            with self.assertRaises(ValueError):
                selector(bad, meta)
        self.assertEqual(selector("1:heads=1,0", meta), (1, "heads", (0, 1)))

    def test_cli(self):
        cfg = dict(model_type="llama", num_hidden_layers=2, num_attention_heads=2,
                   num_key_value_heads=1, hidden_size=4, tie_word_embeddings=True)
        weights = {"model.embed_tokens.weight": np.eye(4), "model.norm.weight": np.ones(4)}
        for i in range(2):
            prefix = f"model.layers.{i}."
            for key in ("input_layernorm", "post_attention_layernorm"):
                weights[prefix + key + ".weight"] = np.ones(4)
            for key in "qkvo":
                weights[prefix + f"self_attn.{key}_proj.weight"] = np.eye(4)[:2 if key in "kv" else 4]
            for key in ("gate", "down", "up"):
                weights[prefix + f"mlp.{key}_proj.weight"] = np.eye(4)
        def load(path, key):
            return weights[key]

        with tempfile.TemporaryDirectory() as tmp, patch("scry.cli.load_tensor_f32", load):
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(cfg))
            (root / "ids").write_text("[0,0,0,0]")
            for kind in ("heads=0", "heads=0,1", "mlp", "block"):
                args = ["scry", "--model-dir", tmp, "--functional", "0:"+kind, "1:"+kind,
                        "--out", str(root/"results"), "--token-ids", str(root/"ids")]
                with patch("sys.argv", args):
                    cli.main()
                result = json.loads((root/"results").read_text())
                self.assertAlmostEqual(result["metrics"]["probe_response_cosine"], 1)
                self.assertEqual(result["substitution"]["substitution_accuracy"], 1)
                self.assertEqual(result["substitution"]["prediction_agreement"], 1)

            weights["model.layers.0.mlp.down_proj.weight"] = -100*np.eye(4)
            args[4:6] = ["0:mlp", "1:heads=0"]
            with patch("sys.argv", args):
                cli.main()
            result = json.loads((root/"results").read_text())
            self.assertIsNone(result["metrics"]["weight_cosine"])
            self.assertEqual(result["substitution"]["baseline_accuracy"], 0)
            self.assertEqual(result["substitution"]["substitution_accuracy"], 1)
            self.assertEqual(result["substitution"]["prediction_agreement"], 0)

            # Zero updates and tied identity embeddings predict the current ID.
            # Exactly two of five adjacent pairs agree.
            for key, value in weights.items():
                if "_proj.weight" in key:
                    value.fill(0)
            (root / "ids").write_text("[0,1,1,2,2,3]")
            with patch("sys.argv", args):
                cli.main()
            replay = json.loads((root/"results").read_text())["substitution"]
            self.assertEqual(replay["positions"], 5)
            self.assertEqual(replay["baseline_accuracy"], .4)
            self.assertEqual(replay["substitution_accuracy"], .4)

    def test_two_snapshots(self):
        from safetensors.numpy import save_file
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in (1, 2):
                path = root / str(i)
                path.mkdir()
                cfg = dict(model_type="llama", num_hidden_layers=1, num_attention_heads=2,
                           hidden_size=4, intermediate_size=4*i)
                (path / "config.json").write_text(json.dumps(cfg))
                matrix = np.tile(np.eye(4, dtype="f"), (i, 1))
                save_file({"model.layers.0.mlp.gate_proj.weight": matrix.copy(),
                           "model.layers.0.mlp.up_proj.weight": matrix.copy(),
                           "model.layers.0.mlp.down_proj.weight": (matrix.T/i).copy()},
                          str(path/"model.safetensors"))
            args = ["scry", "--model-dir", str(root/"1"), "--donor-model-dir", str(root/"2"),
                    "--functional", "0:mlp", "0:mlp", "--out", str(root/"results")]
            with patch("sys.argv", args):
                cli.main()
            result = json.loads((root/"results").read_text())
            self.assertIsNone(result["metrics"]["weight_cosine"])
            self.assertAlmostEqual(result["metrics"]["probe_response_cosine"], 1)
            self.assertIsNone(result["substitution"])

    def test_grouped_attention_against_relative_phase(self):
        # Independent reference uses relative complex phases and concatenates heads before O.
        from scry.functional_compare import Checkpoint
        cfg = dict(model_type="llama", num_hidden_layers=1, num_attention_heads=4,
                   num_key_value_heads=2, hidden_size=16, rope_theta=400)
        weights = {k: self.rng.normal(size=(rows, 16))/4 for k, rows in
                   (("q_proj", 16), ("k_proj", 8), ("v_proj", 8), ("o_proj", 16))}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"config.json").write_text(json.dumps(cfg))
            model = Checkpoint(root, cli.parse_model_config(root),
                               (lambda i, key: weights[key], None, None))
            subset = model.component(0, "heads", (1, 3))
            full = model.component(0, "heads", (0, 1, 2, 3))
        x = self.rng.normal(size=(2, 5, 16))
        q, k, v = (x @ weights[key].T for key in ("q_proj", "k_proj", "v_proj"))
        out = np.zeros_like(x)
        for h in range(4):
            group = slice(4*(h//2), 4*(h//2)+4)
            head = slice(4*h, 4*h+4)
            query, key = q[..., head], k[..., group]
            qc, kc = (z[..., :2] + 1j*z[..., 2:] for z in (query, key))
            for t in range(5):
                phase = np.exp(1j*np.outer(np.arange(t+1)-t, [1, .05]))
                scores = (qc[:, t:t+1].conj()*kc[:, :t+1]*phase).real.sum(axis=-1)/2
                p = np.exp(scores)
                out[:, t, head] = np.einsum("bt,btd->bd", p/p.sum(axis=1, keepdims=True),
                                            v[:, :t+1, group])
        np.testing.assert_allclose(full(x), out @ weights["o_proj"].T, atol=1e-12)
        out[..., :4] = out[..., 8:12] = 0
        np.testing.assert_allclose(subset(x), out @ weights["o_proj"].T, atol=1e-12)

    def test_cancelled_updates_abstain(self):
        w = {k: self.rng.normal(size=(1, 4, 8)).astype("f") for k in "qkvo"}
        w["v"][:, 2:] = w["v"][:, :2]
        w["o"][:, 2:] = -w["o"][:, :2]
        mlp = {k: self.rng.normal(size=(2, 8)).astype("f") for k in ("gate", "up", "down")}
        mlp = {k: np.vstack((v, v)) for k, v in mlp.items()}
        mlp["down"][2:] *= -1
        mlp["down"] = mlp["down"].T
        for kind, weights in (("heads", w), ("mlp", mlp)):
            f = Component(kind, weights, 1e4, 1e-6)
            result = compare_functions(f, f, 8, 42)
            self.assertEqual(result["subspace_ranks"], [0, 0])
            self.assertIsNone(result["probe_response_cosine"])
            self.assertIsNone(result["composite_cosine"])

    def test_default_rope_and_null_kv(self):
        from scry.functional_compare import Checkpoint
        cfg = dict(model_type="llama", num_hidden_layers=1, num_attention_heads=2,
                   num_key_value_heads=None, hidden_size=8,
                   rope_parameters={"rope_type": "default", "rope_theta": 12345})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("default", "linear"):
                cfg["rope_parameters"]["rope_type"] = mode
                (root/"config.json").write_text(json.dumps(cfg))
                meta = cli.parse_model_config(root)
                self.assertEqual(meta["n_kv_heads"], 2)
                if mode == "default":
                    self.assertEqual(Checkpoint(root, meta, (None,)*3).theta, 12345)
                else:
                    with self.assertRaises(ValueError):
                        Checkpoint(root, meta, (None,)*3)
