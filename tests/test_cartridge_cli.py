# Depends on: __future__, io, json, pathlib, tempfile, unittest, contextlib, numpy, safetensors.numpy, scry.cartridge_cli.
# Provides: Pure-CPU unit tests verifying `scry-cartridge` single/multi-cartridge inspection, shrinkwrap recipe classification, `--json` stdout contract, and error handling.
"""Pure-CPU unit tests for `scry.cartridge_cli` (`scry-cartridge`)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from scry.cartridge_cli import format_cartridge_report, inspect_cartridge_files, main, recommend_shrinkwrap


def _write_synth_cart(path: Path, *, d_model: int, d_ff: int, rank: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    u_in, _ = np.linalg.qr(rng.standard_normal((d_model, rank)))
    u_out, _ = np.linalg.qr(rng.standard_normal((d_model, rank)))
    c_g = rng.standard_normal((d_ff, rank))
    c_u = c_g + 0.1 * rng.standard_normal((d_ff, rank))
    c_d = rng.standard_normal((d_ff, rank))
    wg = (c_g @ u_in.T).astype(np.float32)
    wu = (c_u @ u_in.T).astype(np.float32)
    wd = (u_out @ c_d.T).astype(np.float32)
    save_file(
        {
            "gate_proj.weight": wg,
            "up_proj.weight": wu,
            "down_proj.weight": wd,
            "router.weight": rng.standard_normal((1, d_model)).astype(np.float32),
            "router.bias": np.array([-2.0], dtype=np.float32),
            "write_s0_s2": np.array([0.8, 0.8], dtype=np.float32),
        },
        str(path),
    )


class TestCartridgeCli(unittest.TestCase):
    def test_single_and_library_inspection_and_json_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "cart_alpha_folded.safetensors"
            p2 = Path(td) / "cart_beta_folded.safetensors"
            _write_synth_cart(p1, d_model=64, d_ff=32, rank=4, seed=11)
            _write_synth_cart(p2, d_model=64, d_ff=32, rank=4, seed=29)

            rep = inspect_cartridge_files([p1, p2], core_rank=8)
            self.assertEqual(rep["n_cartridges"], 2)
            self.assertIn("library", rep)
            self.assertGreater(rep["library"]["regulators"]["write_regulator"], 0.8)
            self.assertEqual(rep["cartridges"][0]["recommendation"]["species"], "specialist_low_rank")
            txt = format_cartridge_report(rep)
            self.assertIn("alpha", txt)
            self.assertIn("Library Regulators", txt)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([str(p1), str(p2), "--core-rank", "8", "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["n_cartridges"], 2)
            self.assertIn("library", parsed)

    def test_recommend_shrinkwrap_regimes(self) -> None:
        r_low = recommend_shrinkwrap(24.0, 768, d_model=1536, src_bytes=14_160_000)
        self.assertEqual(r_low["recipe"], "tucker_64_32_m256_q4")
        self.assertGreater(r_low["est_ratio_vs_input"], 10.0)
        self.assertEqual(recommend_shrinkwrap(110.0, 768)["species"], "mid_rank_skill")
        self.assertEqual(recommend_shrinkwrap(390.0, 768)["species"], "broad_high_rank")

    def test_cli_safety_malformed_quantized_nan_and_out_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "cart_ok.safetensors"
            _write_synth_cart(p1, d_model=32, d_ff=16, rank=4, seed=5)
            # P0-02: refuse --out overwriting input checkpoint
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = main([str(p1), "--out", str(p1)])
            self.assertEqual(rc, 1)
            self.assertIn("overwrite", err.getvalue().lower())
            # P0-03: malformed / empty safetensors file exits cleanly with code 1
            bad_p = Path(td) / "empty.safetensors"
            bad_p.write_bytes(b"")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(bad_p)]), 1)
            # P0-12: NaN tensor rejected (never emits non-RFC JSON NaN)
            nan_p = Path(td) / "nan.safetensors"
            save_file({"gate_proj.weight": np.full((8, 8), np.nan, dtype=np.float32), "up_proj.weight": np.ones((8, 8), dtype=np.float32), "down_proj.weight": np.ones((8, 8), dtype=np.float32)}, str(nan_p))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(nan_p), "--json"]), 1)
            # P1-01: quantized uint32 tensor produces explicit unsupported-dtype diagnostic
            q_p = Path(td) / "quant.safetensors"
            save_file({"gate_proj.weight": np.ones((8, 4), dtype=np.uint32), "gate_proj.scales": np.ones((8, 1), dtype=np.float32), "up_proj.weight": np.ones((8, 4), dtype=np.uint32), "down_proj.weight": np.ones((8, 4), dtype=np.uint32)}, str(q_p))
            err_q = io.StringIO()
            with contextlib.redirect_stderr(err_q):
                self.assertEqual(main([str(q_p)]), 1)
            self.assertIn("U32", err_q.getvalue())
            # P0-06 & P0-07 & P0-13: atlas over-rank complement, zero rel_error, extreme gauge preservation
            from scry.cartridge_codec import build_shared_read_atlas_factors, exact_3d_tensor_rel_error
            from scry.cartridge_mri import analyze_cartridge_library, canonical_balance_cartridge
            eye4 = np.eye(4, dtype=np.float64)
            at = build_shared_read_atlas_factors({"c1": {"gate_proj.weight": eye4, "up_proj.weight": eye4, "down_proj.weight": eye4}}, r_shared_in=4, r_priv_in=4, r_out=4)
            self.assertEqual(at["skills"]["c1"]["r_priv_eff"], 0)
            self.assertEqual(at["skills"]["c1"]["tensor_rel_err"], 0.0)
            self.assertTrue(np.isinf(exact_3d_tensor_rel_error((eye4, eye4, np.zeros((4, 4))), (eye4, eye4, eye4))))
            self.assertEqual(exact_3d_tensor_rel_error((eye4, eye4, np.zeros((4, 4))), (eye4, eye4, np.zeros((4, 4)))), 0.0)
            bal_ext = canonical_balance_cartridge(eye4, eye4 * 1e-19, eye4 * 1e19, sort_by_energy=False)
            self.assertTrue(bool(np.all(bal_ext["active"])))
            # P1-13: dead cartridges must not report regulator == 1.0
            z4 = np.zeros((4, 4), dtype=np.float64)
            lib_dead = analyze_cartridge_library({"z1": {"gate_proj.weight": z4, "up_proj.weight": z4, "down_proj.weight": z4}, "z2": {"gate_proj.weight": z4, "up_proj.weight": z4, "down_proj.weight": z4}})
            self.assertIsNone(lib_dead["regulators"]["tensor_3d_regulator"])
            self.assertEqual(lib_dead["dead_cartridges"], ["z1", "z2"])
            # P0-R3 & Pass-3 P0-2 & P1-1: 2- and 3-neuron canceling cartridges excluded; tiny 1e-6*I4 retains regulator=0.0
            e0 = np.array([1.0, 0.0, 0.0, 0.0])
            c_can = {"gate_proj.weight": np.ones((2, 4)), "up_proj.weight": np.ones((2, 4)), "down_proj.weight": np.stack([e0, -e0], axis=1)}
            c_can3 = {"gate_proj.weight": np.ones((3, 4)), "up_proj.weight": np.ones((3, 4)), "down_proj.weight": np.outer(np.ones(4), [1.0, 4.0, -5.0])}
            lib_can = analyze_cartridge_library({"c1": c_can, "c2": c_can3})
            self.assertIsNone(lib_can["regulators"]["tensor_3d_regulator"])
            self.assertEqual(lib_can["per_cart"]["c1"]["tensor_3d"]["core_capture_frac"], 0.0)
            c_tiny = {"gate_proj.weight": 1e-6 * eye4, "up_proj.weight": 1e-6 * eye4, "down_proj.weight": 1e-6 * eye4}
            self.assertLess(analyze_cartridge_library({"t1": c_tiny, "t2": c_tiny})["regulators"]["tensor_3d_regulator"], 1e-5)
            # P1-R4: tiny 1e-16 nonzero approx vs zero orig reports inf (not 0.0)
            self.assertTrue(np.isinf(exact_3d_tensor_rel_error((eye4, eye4, np.zeros((4, 4))), (eye4, eye4, 1e-16 * eye4))))
            # Pass-4/5 P1: swiglu_tensor_cosine scale invariance + canceling cartridge returns 0.0
            from scry.cartridge_mri import swiglu_tensor_cosine
            for scale in (1e-30, 1e30):
                cs = (eye4 * scale, eye4 * scale, eye4 * scale)
                self.assertAlmostEqual(swiglu_tensor_cosine(cs, cs), 1.0, places=12)
            for sym in (True, False):
                c3 = (c_can3["gate_proj.weight"], c_can3["up_proj.weight"], c_can3["down_proj.weight"])
                self.assertEqual(swiglu_tensor_cosine(c3, c3, symmetric=sym), 0.0)
                c3_fp = (np.ones((3, 4)), np.ones((3, 4)), np.outer(np.ones(4), [0.1, 0.2, -0.3]))
                self.assertEqual(swiglu_tensor_cosine(c3_fp, c3_fp, symmetric=sym), 0.0)
                # Pass-6/7 P1: mixed reciprocal gauges + DBL_MAX / subnormal single-pass ldexp
                m_max, z_sub = float(np.finfo(np.float64).max), 5e-324
                i3 = np.eye(3)
                for g_scale in (2.0 ** 260, 1e300):
                    dm = np.diag([g_scale, 1.0, 1.0 / g_scale])
                    c_g = (i3, dm, dm[::-1, ::-1])
                    self.assertAlmostEqual(swiglu_tensor_cosine(c_g, c_g, symmetric=sym), 1.0, places=12)
                    self.assertAlmostEqual(swiglu_tensor_cosine(c_g, (i3, i3, i3), symmetric=sym), 1.0, places=12)
                c_max = (m_max * i3, m_max * i3, (m_max / 2.0) * i3)
                self.assertAlmostEqual(swiglu_tensor_cosine(c_max, c_max, symmetric=sym), 1.0, places=12)
                c_sub = (np.diag([3.0 * z_sub, 2.0 * z_sub, z_sub]), z_sub * i3, z_sub * i3)
                self.assertAlmostEqual(swiglu_tensor_cosine(c_sub, (i3, i3, i3), symmetric=sym), 6.0 / np.sqrt(42.0), places=12)


if __name__ == "__main__":
    unittest.main()
