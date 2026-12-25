# Tiny NumPy fixtures exercise X-ray differencing, CLI compatibility and archive binding.
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from scry import xray_cli
from scry.checkpoint_audits import audit_report, effects
from scry.checkpoint_diff import layout, sources
from scry.checkpoint_math import measure, mlp, overlap, response, timeline


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(n_heads=4, n_kv_heads=2, head_dim=1, d_model=4, n_layers=2, d_ff=4)
        self.info = layout(self.cfg, None, True)
        self.q = np.eye(4, dtype=np.float32)
        self.k = self.q[:2]
        self.weights = (self.q, self.k, self.k, self.q)

    def sample(self, weights, down=None, info=None):
        return measure(info or self.info, lambda i: weights,
                       lambda i: (self.q, self.q, self.q if down is None else down), 11)

    def test_operator_invariance_and_redirect(self):
        initial = self.sample(self.weights)
        scaled = self.sample((self.q*2, self.k/2, -self.k, -self.q))
        changed = self.sample((self.q, self.k, -self.k, self.q), -2*self.q)
        rows = timeline([initial, scaled, changed, initial])
        for name in ("L1 H1 OV", "L0 MLP"):
            for x, y in zip(rows[name+" cosine vs first"]["values"], [1, 1, -1, 1]):
                self.assertAlmostEqual(x, y)
            self.assertAlmostEqual(rows[name+" cosine vs previous"]["values"][-1], -1)
        self.assertAlmostEqual(rows["L0 MLP RMS"]["delta_previous"][2], rows["L0 MLP RMS"]["values"][0])
        self.assertEqual(rows["L0 MLP RMS"]["delta_first"][-1], 0)
        self.assertAlmostEqual(rows["L1 H1 QK cosine vs first"]["values"][2], 1)

    def test_cancellation_and_reciprocal_scaling(self):
        rng = np.random.default_rng(1234)
        gate, up, down = rng.normal(size=(3, 8, 16))
        weights = (np.vstack([gate, gate]), np.vstack([up, up]), np.vstack([down, -down]).T)
        result = mlp(weights, 16, rng.normal(size=(16, 24)))
        self.assertFalse(result.any())
        scale = np.diag([1e10, 1e-10])
        np.testing.assert_allclose(response(scale, np.linalg.inv(scale)), np.eye(2))

    def test_maps_and_nulls(self):
        crossed = layout(dict(self.cfg, crossed_layers=[0]), None, True)
        self.assertEqual(crossed["v_maps"], [[0, 1, 0, 1], [0, 0, 1, 1]])
        direct = layout(dict(self.cfg, v_maps=crossed["v_maps"]), None, True)
        _, heads = self.sample(self.weights, info=direct)
        _, standard = self.sample(self.weights)
        for name in ("L0 H1 QK", "L1 H1 OV"):
            np.testing.assert_array_equal(heads[name], standard[name])
        self.assertFalse(np.allclose(heads["L0 H1 OV"], standard["L0 H1 OV"]))
        zero = self.sample((self.q, self.k, self.k*0, self.q))
        rows = timeline([zero, self.sample(self.weights)])
        self.assertIsNone(rows["L1 H1 OV cosine vs first"]["values"][1])
        self.assertIsNone(rows["Bus L0 OV → L1 QK"]["delta_previous"][1])
        self.assertEqual(overlap(self.k.T, self.q[2:].T), 0)
        self.assertEqual(overlap(self.k.T, self.k.T), 2)
        json.dumps(rows, allow_nan=False)

    def invoke(self, *args):
        with patch("sys.argv", ["xray", *map(str, args)]):
            xray_cli.main()

    def test_hf(self):
        for sign in (1, -1):
            path = self.root/str(sign)
            path.mkdir()
            cfg = dict(model_type="llama", hidden_size=4, num_attention_heads=4,
                       num_key_value_heads=2, num_hidden_layers=1, hidden_act="silu", intermediate_size=4)
            (path/"config.json").write_text(json.dumps(cfg))
            weights = {f"self_attn.{n}_proj": w.copy() for n, w in zip("qkvo", self.weights)}
            weights.update({f"mlp.{n}_proj": self.q.copy() for n in ("gate", "up", "down")})
            weights["self_attn.q_proj"] *= sign
            save_file({f"model.layers.0.{k}.weight": v for k, v in weights.items()},
                      str(path/"model.safetensors"))
        out = self.root/"out"
        self.invoke("--checkpoints", f"base={self.root}/1", f"edit={self.root}/-1",
                    "--include-mlp", "--out", out)
        rows = json.loads(out.read_text())["series"]
        self.assertAlmostEqual(rows["L0 H2 QK cosine vs first"]["values"][1], -1)
        self.assertAlmostEqual(rows["L0 MLP cosine vs first"]["values"][1], 1)

    def test_trajectory(self):
        path = self.root/"trajectory.jsonl"
        records = []
        for step in (0, 2):
            file = self.root/f"{step}.npz"
            weights = {f"layers.{i}.{n}.weight": w for i in range(2)
                       for n, w in zip([*"qkvo", "gate", "up", "down"], (*self.weights, *[self.q]*3))}
            np.savez(file, config=json.dumps(self.cfg), **weights)
            records.append(json.dumps(dict(step=step, acc={"sum": step/2},
                                           sha256=hashlib.sha256(file.read_bytes()).hexdigest())))
        path.write_text('\n{"step":1}\n'.join(records))
        out, view = self.root/"out", self.root/"view"
        self.invoke("--checkpoints", path, "--include-mlp", "--out", out, "--heatmap", view)
        self.assertEqual(json.loads(out.read_text())["series"]["Accuracy sum"]["delta_previous"], [None, 1])
        self.assertNotIn("/*DATA*/", view.read_text())
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.invoke("--checkpoints", path, "--out", out)
            path.write_text(path.read_text().replace('"sha256": "', '"sha256": "bad'))
            with self.assertRaises(SystemExit):
                self.invoke("--checkpoints", path)
            np.savez(self.root/"2.npz", config=json.dumps(dict(self.cfg, crossed_layers=[0])))
            with self.assertRaises(SystemExit):
                self.invoke("--checkpoints", f"a={self.root}/0.npz", f"b={self.root}/2.npz")

    def test_concurrent_output(self):
        out = self.root/"out"
        def concurrent(*args):
            out.write_text("concurrent report")
            return {}
        with patch("scry.checkpoint_diff.run", concurrent), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.invoke("--checkpoints", "a=x", "b=y", "--out", out)
        self.assertEqual(out.read_text(), "concurrent report")

    def test_paired_panel_effects(self):
        labels = np.zeros((5, 32, 2))
        base = np.zeros((*labels.shape, 2))
        data = {"base": base}
        for i in range(4):
            data[f"static_score{i}"] = np.ones(384)
            data[f"align{i}"] = np.array(1.)
            for arm in ("mlp_all", "zero", "wire", "random"):
                data[arm+str(i)] = base
            for h in range(8):
                data[f"zero{i}.{h}"] = base
        edited = data["mlp_all3"] = base.copy()
        edited[:, :12, :, 1] = 1
        edited[3, 12:, :, 1] = 1
        values, _ = effects(data, labels)
        self.assertEqual(values["L3 MLP loss · composition"], .5)
        self.assertEqual(values["L3 MLP loss · arithmetic"], 0)
        self.assertEqual(values["L3 H7 loss · composition"], 0)

        with self.assertRaisesRegex(ValueError, "labels"):
            effects(data, labels-1)
        with self.assertRaisesRegex(ValueError, "alignment"):
            effects(dict(data, align0=np.array(33)), labels)
        edited[3, 12, 0, 1] = 3.5
        with self.assertRaisesRegex(ValueError, "observations"):
            effects(data, labels)

    def test_invalid_inputs(self):
        for args in (["a=x"], ["a=x", "a=y"], ["x", "y"]):
            with self.assertRaises(ValueError):
                sources(args)
        for flag in ("--compare", "--functional 0:mlp 1:mlp", "--model-dir x", "--exp4-audits"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.invoke("--checkpoints", "a=x", "b=y", *flag.split())
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            np.savez(self.root/"audit-1.npz", sha256="bad")
            audit_report([dict(step=i, path=str(self.root/f"{i}.npz"), sha256="expected") for i in (1, 2)])
