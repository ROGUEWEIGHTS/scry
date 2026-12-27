# Depends on: json, numpy, pathlib, scry, tempfile, types, unittest.
# Provides: NumPy planted pathways and scry CLI fixtures for candidate circuit extraction.
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scry import cli
from scry.circuit_cli import signal
from scry.circuit_graph import Component, Search, connection, extract, seed_basis, signature


def node(key, layer, read, write, kind="attention"):
    info = dict(id=key, layer=layer, kind=kind)
    return Component(info, {"q": np.diag(read)}, np.diag(write))


class CircuitTests(unittest.TestCase):
    def setUp(self):
        self.nodes = {
            "a": node("a", 0, [0, 0], [2, 0]),
            "b": node("b", 0, [0, 0], [0, 2]),
            "c": node("c", 0, [2, 0], [0, 2], "mlp"),
            "d": node("d", 1, [0, 3], [0, 0]),
            "e": node("e", 1, [1, 0], [0, 0]),
        }

    def graph(self, root="a", reference=None, **kw):
        result = extract(self.nodes, root, Search(min_strength=kw.pop("min_strength", 1), **kw), reference)
        json.dumps(result, allow_nan=False)
        return result

    def test_composition(self):
        rng = np.random.default_rng(4)
        w, r = rng.normal(size=(8, 3)), rng.normal(size=(5, 8))
        u = np.linalg.qr(rng.normal(size=(8, 2)))[0]
        a, b = self.nodes["a"], self.nodes["b"]
        a.write = signature(w.T, u)
        b.read = dict(q=signature(r, u), k=signature(r*0, u))
        edge = connection(a, b, 0)
        expected = 32 * np.linalg.norm(r @ u @ u.T @ w)**2 / np.sum(w*w) / np.sum(r*r)
        self.assertAlmostEqual(edge["strength"], expected)
        self.assertEqual(edge["channels"]["k"], 0)
        self.assertIsNone(connection(a, b, expected*2))

    def test_zero_cutoff_suppresses_roundoff(self):
        a, b = self.nodes["a"], self.nodes["b"]
        for seed in range(10):
            basis = np.linalg.qr(np.random.default_rng(seed).normal(size=(2, 2)))[0]
            a.write = signature(np.array([[1., 0.]]), basis)
            b.read = dict(q=signature(np.array([[0., 1.]]), basis))
            self.assertIsNone(connection(a, b, 0))
            b.read = dict(q=signature(np.array([[1e-5, 1.]]), basis))
            self.assertIsNotNone(connection(a, b, 0))
        with self.assertRaises(ValueError):
            seed_basis([np.array([[np.inf, 0.]])], 2, 1, 0)

    def test_order_bounds_and_filters(self):
        self.assertEqual([n["id"] for n in self.graph()["nodes"]], list("aced"))
        self.assertEqual([n["id"] for n in self.graph(max_depth=1)["nodes"]], list("ace"))
        self.assertEqual([n["id"] for n in self.graph(paths="attention")["nodes"]], list("ae"))
        self.assertEqual(len(self.graph(max_depth=0)["nodes"]), 1)
        small = self.graph(max_components=2)
        self.assertTrue(small["truncated"])
        self.assertEqual([n["id"] for n in small["nodes"]], list("ac"))
        self.assertEqual(len(self.graph(min_strength=2)["edges"]), 2)
        self.assertEqual(self.graph(min_strength=2.1)["edges"], [])

    def test_reverse_edges_still_point_forward(self):
        graph = self.graph("d", direction="upstream")
        self.assertEqual({(e["source"], e["target"]) for e in graph["edges"]},
                         {("a", "c"), ("c", "d"), ("b", "d")})
        self.assertEqual(graph["nodes"][-1]["depth"], 2)

    def test_shared_connectors_and_exclusion(self):
        graph = self.graph(reference="b", pathways="shared")
        self.assertEqual([n["id"] for n in graph["nodes"]], list("acd"))
        self.assertTrue(graph["nodes"][1]["connector"])
        self.assertTrue(graph["nodes"][2]["shared"])
        small = self.graph(reference="b", pathways="shared", max_components=2)
        self.assertEqual(len(small["nodes"]), 1)
        self.assertTrue(small["truncated"])
        exclusive = self.graph(reference="b", pathways="exclusive")
        self.assertEqual([n["id"] for n in exclusive["nodes"]], list("ace"))

    def test_invalid(self):
        for kw in (dict(max_depth=-1), dict(max_components=0), dict(min_strength=float("nan")),
                   dict(pathways="exclusive"), dict(reference="a"), dict(paths="mlp")):
            with self.assertRaises(ValueError):
                self.graph(**kw)
        with self.assertRaises(ValueError):
            seed_basis([np.zeros((2, 4))], 4, 1, 4)

    def test_budget_precedes_load_and_svd(self):
        args = SimpleNamespace(rank=8192, basis=None)
        with self.assertRaisesRegex(ValueError, "signatures"):
            signal(args, dict(d_model=8192), None, 0, "0:mlp", "upstream", 64)
        with self.assertRaisesRegex(ValueError, "workspace"):
            signal(args, dict(d_model=16384), None, 0, "0:mlp", "upstream", 1)
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(rank=None, basis=Path(tmp)/"U.npy")
            np.save(args.basis, np.eye(4))
            with patch("scry.circuit_cli.orthogonalize") as svd, self.assertRaisesRegex(ValueError, "signatures"):
                signal(args, dict(d_model=4), None, 0, "0:mlp", "upstream", 2**26)
            svd.assert_not_called()

    def test_conflicting_scanner_flags(self):
        from scry.options import parse_args
        base = ["scry", "--model-dir", ".", "--circuit", "0:head=0", "--paths", "attention"]
        for flag in ("--include-mlp", "--compare", "--all-edges", "--source-rank=32"):
            with patch("sys.argv", base + [flag]), patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args()
        with patch("sys.argv", base[:3]):
            _, args = parse_args()
            self.assertEqual(args.source_rank, 32)
            self.assertFalse(args.include_mlp)

    def test_cli(self):
        cfg = dict(model_type="llama", num_hidden_layers=2, num_attention_heads=2,
                   num_key_value_heads=1, hidden_size=4)

        def load(path, key):
            return np.eye(4, dtype=np.float32)[:2 if key.endswith(("k_proj.weight", "v_proj.weight")) else 4]

        with tempfile.TemporaryDirectory() as tmp, patch("scry.cli.load_tensor_f32", load):
            root = Path(tmp)
            (root/"config.json").write_text(json.dumps(cfg))
            np.save(root/"U.npy", np.eye(4)[:, 2:])

            def run(*args):
                argv = ["scry", "--model-dir", tmp, "--out", str(root/"result"), "--circuit", *args]
                with patch("sys.argv", argv):
                    cli.main()
                return json.loads((root/"result").read_text())

            graph = run("0:head=1", "--min-strength", "1")
            self.assertEqual(graph["signal"]["rank"], 2)
            self.assertEqual(graph["nodes"][0]["kv_group"], 0)
            self.assertIn("0:mlp", [n["id"] for n in graph["nodes"]])
            self.assertEqual(graph["causal_evidence"], "untested")
            graph = run("1:mlp", "--basis", str(root/"U.npy"), "--direction", "upstream",
                        "--min-strength", "1", "--paths", "mlp")
            self.assertEqual([n["id"] for n in graph["nodes"]], ["1:mlp", "0:mlp"])
            graph = run("1:head=1", "--direction", "upstream", "--paths", "attention",
                        "--min-strength", "0.5", "--reference", "1:head=0", "--pathways", "shared")
            self.assertEqual([n["id"] for n in graph["nodes"]], ["1:head=1", "0:head=0"])


if __name__ == "__main__":
    unittest.main()
