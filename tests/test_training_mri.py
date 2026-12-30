# Depends on: __future__, json, pathlib, struct, tempfile, unittest, numpy, safetensors.numpy, scry.training_mri.
# Provides: Pure-CPU unit tests for longitudinal training-time geometry MRI (`scan_checkpoint_scry`, native pure-NumPy BF16 decoding, Grassmann drift, and `scry-watch` CLI).
"""Pure-CPU unit tests for scry.training_mri."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from scry import training_mri as TM


def _make_synthetic_loop_weights(seed: int, scale_perturb: float = 0.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d, hd, nkv, vocab, dff = 32, 8, 2, 64, 48
    nh = d // hd
    w: dict[str, np.ndarray] = {
        "embed.weight": (rng.standard_normal((vocab, d)) * 0.1).astype(np.float32),
        "prelude_mix": np.array(0.25, dtype=np.float32),
        "gate.orth_down.weight": (rng.standard_normal((16, d)) * 0.1).astype(np.float32),
        "gate.u1_proj.weight": (rng.standard_normal((d, 16)) * 0.1).astype(np.float32),
        "gate.du_proj.weight": (rng.standard_normal((d, 16)) * 0.1).astype(np.float32),
        "gate.gate_proj.weight": (rng.standard_normal((2 * d, d)) * 0.1).astype(np.float32),
        "gate.gate_proj.bias": np.zeros((2 * d,), dtype=np.float32),
    }
    prefixes = ("prelude.0", "core.0", "core.1", "core.2", "core.3", "exit_layers.0", "exit_layers.1")
    for pref in prefixes:
        vl = -2.0 if pref.startswith("core.") else 1.5
        w[f"{pref}.attn.q_norm.weight"] = np.ones((hd,), dtype=np.float32)
        w[f"{pref}.attn.q_proj.weight"] = (rng.standard_normal((nh * hd, d)) * 0.1).astype(np.float32)
        w[f"{pref}.attn.k_proj.weight"] = (rng.standard_normal((nkv * hd, d)) * 0.1).astype(np.float32)
        w[f"{pref}.attn.v_proj.weight"] = (rng.standard_normal((nkv * hd, d)) * 0.1).astype(np.float32)
        w[f"{pref}.attn.o_proj.weight"] = (rng.standard_normal((d, nh * hd)) * 0.1).astype(np.float32)
        w[f"{pref}.attn.v_lambda"] = np.array(vl, dtype=np.float32)
        w[f"{pref}.attn.sink_logit"] = np.zeros((nh,), dtype=np.float32)
        w[f"{pref}.mlp.gate_proj.weight"] = (rng.standard_normal((dff, d)) * 0.1).astype(np.float32)
        up = (rng.standard_normal((dff, d)) * 0.1).astype(np.float32)
        w[f"{pref}.mlp.up_proj.weight"] = up
        sign = -0.6 if pref == "exit_layers.1" else 0.6
        w[f"{pref}.mlp.down_proj.weight"] = (sign * up.T + rng.standard_normal((d, dff)) * 0.03).astype(np.float32)
    w["core.0.attn.nope_tap"] = (rng.standard_normal((nh, 2)) * 0.3 + scale_perturb).astype(np.float32)
    return w


def _write_bf16_safetensors(path: Path, key: str, arr_f32: np.ndarray) -> None:
    u32 = np.asarray(arr_f32, dtype=np.float32).view(np.uint32)
    u16 = (u32 >> np.uint32(16)).astype("<u2")
    raw = u16.tobytes()
    hdr = json.dumps({key: {"dtype": "BF16", "shape": list(arr_f32.shape), "data_offsets": [0, len(raw)]}}).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr)))
        fh.write(hdr)
        fh.write(raw)


class TestTrainingMri(unittest.TestCase):
    def test_scan_checkpoint_and_grassmann_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1, c2 = root / "step1.safetensors", root / "step2.safetensors"
            w1 = _make_synthetic_loop_weights(seed=5, scale_perturb=0.0)
            w2 = {k: v.copy() for k, v in w1.items()}
            w2["core.0.attn.nope_tap"] = w2["core.0.attn.nope_tap"] + 0.15
            w2["core.0.mlp.down_proj.weight"] = w2["core.0.mlp.down_proj.weight"] + 0.02
            save_file(w1, str(c1))
            save_file(w2, str(c2))

            r1, b1 = TM.scan_checkpoint_scry(c1, basis_rank=8)
            self.assertEqual(r1["fp8_health"]["nan_or_inf_tensors"], 0)
            self.assertEqual(r1["total_dead_heads"], 0)
            self.assertGreater(r1["v0_split_ram_ratio"], 5.0)
            self.assertIn("core.3->core.0 (LOOP WRAP)", r1["cross_loop_qov_vs_kov"])
            self.assertIn("u1_vs_du_subspace", r1["householder_audit"])
            self.assertEqual(r1["blocks"]["core.0"]["mlp_swiglu_regime"]["regime"], "positive_metric_amplifier")
            self.assertEqual(r1["blocks"]["exit_layers.1"]["mlp_swiglu_regime"]["regime"], "exit_inhibitor")
            self.assertTrue(r1["swiglu_depth_summary"]["exit_flip_detected"])

            r2, _ = TM.scan_checkpoint_scry(c2, prev_bases=b1, basis_rank=8)
            self.assertIn("core.0.mlp.down_proj", r2["grassmann_drift_vs_prev"])
            self.assertGreater(r2["grassmann_drift_vs_prev"]["core.0.mlp.down_proj"]["grassmann_dist"], 0.0)
            self.assertIn("ang_vel", r2["nope_taps"]["core.0.attn.nope_tap"])

            out_json = root / "cli_out.json"
            self.assertEqual(TM.main(["--once", str(c1), "--out", str(out_json)]), 0)
            loaded = json.loads(out_json.read_text())
            self.assertEqual(loaded["total_heads"], r1["total_heads"])

    def test_pure_numpy_bf16_decoder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bf16.safetensors"
            vals = np.array([[1.0, -2.5, 0.125], [3.5, 0.0, -0.75]], dtype=np.float32)
            _write_bf16_safetensors(p, "w", vals)
            out = TM._load_tensors_cpu(p)
            np.testing.assert_allclose(out["w"], vals, rtol=1e-3, atol=1e-3)

    def test_latest_log_metrics_parses_stage_a_and_ginv_noether(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "p1").mkdir()
            (root / "p1" / "train.log").write_text(
                "[LoomVResLoopV14SO2 s11] step   500/2300 tok=  65.5M loss=3.6100 val_ppl=37.20 gnorm=0.45 Ginv=1.234 noeth=0.0012 (152.3s)\n",
                encoding="utf-8",
            )
            m = TM._latest_log_metrics(root / "master.log", "p1")
            self.assertEqual(m["step"], 500)
            self.assertAlmostEqual(m["val_ppl"], 37.20, places=2)
            self.assertAlmostEqual(m["swiglu_g_inv"], 1.234, places=3)
            self.assertAlmostEqual(m["swiglu_noether_rel"], 0.0012, places=4)


if __name__ == "__main__":
    unittest.main()
