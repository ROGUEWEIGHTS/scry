# Depends on: contextlib, io, json, numpy, pathlib, scry, unittest.
# Provides: NumPy and unittest checks for planted depth repeats and both scry integration paths.
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scry import cli
from scry.depth_reuse import compare_depths, fingerprint, probes, summary


class TestDepthReuse(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(89)
        self.probes = probes(32, 2026)
        self.a, self.b, self.c = [self.weights() for _ in range(3)]

    def weights(self):
        return [self.rng.normal(size=(n, 32)) for n in (32, 16, 16, 32)]

    def compare(self, weights, layers=None, threshold=.7):
        layers = layers or list(range(len(weights)))
        signatures = {i: fingerprint(*w, 8, 4, self.probes) for i, w in zip(layers, weights)}
        return compare_depths(layers, signatures, threshold, 2026, 24)

    def test_against_explicit_operators(self):
        q, k, v, o = self.a
        a, b = self.probes
        qk, ov = fingerprint(q, k, v, o, 8, 4, self.probes)
        for h in range(8):
            i = slice(4*h, 4*h+4)
            j = slice(4*(h//2), 4*(h//2)+4)
            for row, operator in ((qk[h], q[i].T @ k[j]), (ov[h], o[:, i] @ v[j])):
                reference = (a.T @ operator @ b).ravel()
                np.testing.assert_allclose(row, reference / np.linalg.norm(reference), atol=1e-12)

    def test_cancellation(self):
        q, k, v, o = self.a
        q = np.tile(q[:1].astype(np.float32), (32, 1))
        factors = np.array([[1], [2], [-3], [0]], dtype=np.float32)
        k = np.tile(factors * np.arange(32, dtype=np.float32), (4, 1))
        np.testing.assert_array_equal(q[:4].astype(float).T @ k[:4], 0)
        pair = self.compare([[q, k, v, o]] * 2)["pairs"][0]
        self.assertFalse(pair["matches"]["qk"] or pair["matches"]["joint"])
        self.assertEqual(len(pair["matches"]["ov"]), 8)

    def test_no_hits(self):
        self.assertIn("Below cutoff", "\n".join(summary(self.compare([self.a, self.b]))))

    def test_sparse_map_alignment(self):
        report = self.compare([self.a]*3, [95, 99, 103])
        rows = [line for line in summary(report) if line.startswith("L")]
        self.assertEqual(rows, ["L095 |@@", "L099  |@", "L103   |"])

    def test_both_operators_cancel(self):
        x, y, z = np.random.default_rng(10).integers(-5, 6, (3, 32)).astype(np.float32)
        q = np.tile(np.stack([x, y, x+y, z]), (8, 1))
        k = np.tile(np.stack([z, z, -z, z*0]), (4, 1))
        matches = self.compare([[q, k, k, q.T]]*2)["pairs"][0]["matches"]
        self.assertFalse(any(matches.values()))

    def test_blocks(self):
        rows = [self.a, self.b, self.c, self.a, self.b]
        r = self.compare(rows)
        self.assertEqual(r["blocks"], [dict(source=0, target=3, length=2, offset=3)])
        self.assertEqual([len(p["matches"]["joint"]) for p in r["pairs"]], [8, 8]+[0]*8)
        self.assertFalse(self.compare(rows, [0, 2, 4, 6, 8])["blocks"])
        self.assertIn("Repeated span", "\n".join(summary(r)))

    def test_permutation_and_rescaling(self):
        q, k, v, o = self.a
        other = [np.roll(q, 8, axis=0)*2, np.roll(k, 4, axis=0)/2,
                 np.roll(v, 4, axis=0)*4, np.roll(o, 8, axis=1)/4]
        matches = self.compare([self.a, other], threshold=1)["pairs"][0]["matches"]
        self.assertEqual(sorted((m["source_head"], m["target_head"]) for m in matches["joint"]),
                         [(i, (i+2)%8) for i in range(8)])

    def test_partial_and_zero(self):
        q, k, v, o = self.a
        for other in ([q, k, v, -o], [q, k, v, o*0]):
            matches = self.compare([self.a, other])["pairs"][0]["matches"]
            self.assertEqual(len(matches["qk"]), 8)
            self.assertFalse(matches["joint"] or matches["ov"])
        with self.assertRaises(ValueError):
            self.compare([self.a], threshold=float("nan"))

    def test_scanner(self):
        cfg = dict(num_hidden_layers=2, hidden_size=32, num_attention_heads=8, num_key_value_heads=4)
        weights = dict(zip(("q_proj", "k_proj", "v_proj", "o_proj"), self.a))
        def load(_, key):
            return weights[key.split(".")[-2]]
        with patch.object(Path, "read_text", return_value=json.dumps(cfg)), \
                patch.object(cli, "load_tensor_f32", side_effect=load) as loader, \
                redirect_stdout(io.StringIO()):
            fast = cli.run_scan(Path("."), reuse_only=True)
            self.assertEqual(loader.call_count, 8)
            full = cli.run_scan(Path("."), reuse=True, top_bus_sources=0)
            self.assertEqual(full["reuse"], fast["reuse"])
            self.assertEqual(len(full["reuse"]["pairs"][0]["matches"]["joint"]), 8)
            json.dumps(fast, allow_nan=False)
