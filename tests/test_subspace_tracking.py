# Depends on: argparse, json, numpy, pathlib, scry, tempfile, unittest.
# Provides: NumPy and unittest fixtures for static trajectories and scry source integration.
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scry import track_subspace
from scry.subspace_tracking import orthogonalize, track


def blank():
    return [np.zeros((n, 8)) for n in (8, 4, 4, 8)]


class Tracking(unittest.TestCase):
    def setUp(self):
        self.x, self.y = np.eye(8)[:, :1], np.eye(8)[:, 1:2]
        self.a, self.b = blank(), blank()
        # Shared V reads x, only head 0 writes y.
        self.a[2][0, 0] = self.a[3][1, 0] = 1
        self.b[0][0, 0] = self.b[0][1, 1] = 1
        self.b[1][2, 1] = 1

    def scan(self, **kwargs):
        return track([self.x], 0, 8, 4, 2, [(0, self.a, None), (1, self.a, None),
                                             (2, self.b, None), (4, blank(), None)], **kwargs)

    def test_path(self):
        result = self.scan()
        json.dumps(result, allow_nan=False)
        root, child = result["nodes"].values()
        self.assertEqual(root["read_layers"], [0, 1, 2])
        self.assertEqual(child["tested_layers"], [2, 4])
        self.assertEqual(child["read_layers"], [2])
        self.assertEqual(child["after_layer"], 1)
        row = result["layers"][1]["components"][0]
        self.assertEqual(row["ov"]["retained_fraction"], 0.)
        self.assertEqual(row["read"]["v"]["enrichment"], 8.)
        self.assertEqual(row["child"], "s1")
        self.assertEqual(result["layers"][2]["convergence"],
                         [dict(head=0, kv_group=0, sources=["s0","s1"], joint_rank=2)])
        self.assertEqual([r["head"] for r in result["branching"]["s1"]], [0, 2, 3])
        self.assertTrue(all(r["layer"] > 0 for r in result["branching"]["s0"]))

    def test_no_false_join(self):
        self.b[0][1, 1] = 0
        result = track([self.x, np.hstack([self.x,self.y])], -1, 8, 4, 2, [(0, self.b, None)])
        self.assertFalse(result["layers"][0]["convergence"])

    def test_convergence_uses_reported_rank(self):
        eye = np.eye(16)
        q = np.diag([1., 2e-15, 2e-15] + [0.] * 13)
        z = np.zeros_like(q)
        result = track([eye[:, :2], eye[:, [0, 2]]], -1, 16, 4, 4, [(0, (q,z,z,z), None)])
        layer = result["layers"][0]
        self.assertEqual([r["read"]["q"]["rank"] for r in layer["components"][:2]], [1, 1])
        self.assertFalse(layer["convergence"])

    def test_same_span_weak_second_direction(self):
        rng = np.random.default_rng(0)
        a = np.linalg.qr(rng.normal(size=(32,4)))[0]
        b = a @ rng.normal(size=(4,4))
        q = np.zeros((32,32))
        q[:2] = [2*a[:,0], a[:,0] + 1e-4*a[:,1]]
        z = np.zeros_like(q)
        result = track([a,b], -1, 32, 4, 4, [(0, (q,z,z,z), None)])
        self.assertFalse(result["layers"][0]["convergence"])

    def test_superset_cannot_mask_pair(self):
        result = track([self.x, self.y, np.hstack([self.x, self.y])], -1, 8, 4, 2, [(0, self.b, None)])
        self.assertEqual(result["layers"][0]["convergence"],
                         [dict(head=0, kv_group=0, sources=["s0", "s1"], joint_rank=2)])

    def test_rank_overlap_rotation_and_mlp(self):
        basis = np.hstack([self.x, self.y])
        for a in (basis, basis @ np.array([[1,2],[3,1]])):
            result = track([a], -1, 8, 4, 2, [(1, self.a, (basis.T, basis.T, basis))])
            rows = result["layers"][0]["components"]
            self.assertAlmostEqual(rows[0]["write"]["fraction"], 1.)
            self.assertAlmostEqual(rows[0]["ov"]["retained_fraction"], 1.)
            self.assertAlmostEqual(rows[-1]["read"]["up"]["effective_rank"], 2.)
            self.assertEqual(rows[-1]["write"]["rank"], 2)

    def test_null_and_bounds(self):
        self.assertEqual(len(self.scan(hops=0)["nodes"]), 1)
        self.a[2][1,0] = 1
        self.a[3][1,1] = -1
        self.assertEqual(len(self.scan()["nodes"]), 1)
        self.assertEqual(orthogonalize(np.tile(self.x, (1,2)), 8).shape, (8,1))
        for invalid in (self.x.T, self.x*0, self.x*np.nan, self.x*1j):
            with self.assertRaises(ValueError):
                orthogonalize(invalid, 8)

    def test_eviction_and_terminal_coverage(self):
        layers = [(i, self.a, None) for i in range(3)]
        result = track([self.x], -1, 8, 4, 2, layers, fanout=1, capacity=1)
        nodes = result["nodes"]
        self.assertEqual(nodes["s0"]["tested_layers"], [0, 1, 2])
        self.assertEqual(nodes["s1"]["tested_layers"], [1])
        self.assertEqual(nodes["s1"]["last_tested_layer"], 1)
        self.assertEqual(nodes["s3"]["tested_layers"], [])

    def test_cutoff_is_basis_invariant(self):
        a = np.eye(12)[:, :4]
        b = a @ np.random.default_rng(123).normal(size=(4, 4))
        w = np.zeros((12, 12))
        w[0, 0] = 1
        result = track([a, b], -1, 12, 4, 4, [(0, (w, w, w, w), None)])
        for row in result["layers"][0]["components"][:2]:
            self.assertTrue(row["write_hit"])
            self.assertEqual(row["signals"], ["q", "k", "v"])
            self.assertIn("child", row)

    def test_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"nested"/"trace.json"
            argv = ["track_subspace.py", "--model-dir", tmp, "--heads", "0", "--out", str(out)]
            with patch("sys.argv", argv), patch.object(track_subspace, "run", return_value={"ok": True}) as mock_run, \
                    patch.object(track_subspace, "summary", return_value=["line1"]), patch("builtins.print") as mock_print:
                track_subspace.main()
            self.assertEqual(json.loads(out.read_text()), {"ok": True})
            parsed = mock_run.call_args.args[0]
            self.assertEqual(parsed.heads, [0])
            self.assertEqual(parsed.out, out)
            mock_print.assert_called_once_with("line1", sep="\n")

    def test_cli_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = dict(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, hidden_size=8)
            (path/"config.json").write_text(json.dumps(cfg))
            np.save(path/"basis.npy", self.y)
            args = argparse.Namespace(model_dir=path, layer=0, heads=[0], rank=None, basis=None,
                                      scan=None, include_mlp=False, cutoff=3., fanout=2, capacity=4, hops=2)
            scan = dict(model_dir=tmp, config=track_subspace.parse_model_config(path),
                        layers=[dict(layer=0, evidence=dict(status="candidate", candidate_heads=[0]))])
            (path/"scan.json").write_text(json.dumps(scan))

            def load(_, key):
                weights = self.a if ".0." in key else self.b
                return weights["qkvo".index(key.split(".")[-2][0])]

            with patch("scry.cli.load_tensor_f32", load):
                manual = track_subspace.run(args)
                args.heads, args.scan = None, path/"scan.json"
                auto = track_subspace.run(args)
                args.basis, args.scan = [path/"basis.npy"], None
                saved = track_subspace.run(args)
            self.assertEqual(manual["layers"], auto["layers"])
            self.assertEqual(manual["layers"], saved["layers"])
            self.assertEqual(saved["nodes"]["s0"]["write_layers"], [0])
            summary_lines = list(track_subspace.summary(auto))
            self.assertGreaterEqual(len(summary_lines), 3)
            self.assertIn("dimensions [1]", summary_lines[0])
            self.assertTrue(any("L01" in ln or "layer" in ln.lower() for ln in summary_lines))


if __name__ == "__main__":
    unittest.main()
