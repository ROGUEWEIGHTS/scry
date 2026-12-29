# Depends on: __future__, contextlib, io, json, pathlib, struct, tempfile, unittest, numpy, safetensors.numpy, scry.lora_audit.
# Provides: Pure-CPU unit tests verifying <1e-12 parity of O(r^2 d) LoRA math vs dense matrices, Regulator separation, conflict-free merges, pure-NumPy BF16 LoRA loading, and PEFT/MLX safetensors CLI round-trip.
"""Pure-CPU unit tests for scry.lora_audit."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from scry import lora_audit as LA


class TestLoraAudit(unittest.TestCase):
    def test_exact_parity_inner_product_and_commutator(self) -> None:
        rng = np.random.default_rng(7)
        d, r1, r2 = 128, 6, 8
        a1, b1, s1 = rng.standard_normal((r1, d)), rng.standard_normal((d, r1)), 1.5
        a2, b2, s2 = rng.standard_normal((r2, d)), rng.standard_normal((d, r2)), 0.75
        dw1, dw2 = s1 * (b1 @ a1), s2 * (b2 @ a2)

        ip_fast = LA.lora_inner_product(a1, b1, a2, b2, s1, s2)
        ip_dense = float(np.sum(dw1 * dw2))
        self.assertLess(abs(ip_fast - ip_dense), 1e-12 * max(1.0, abs(ip_dense)))

        n1_fast = LA.lora_frobenius_norm(a1, b1, s1)
        n1_dense = float(np.linalg.norm(dw1))
        self.assertLess(abs(n1_fast - n1_dense), 1e-12 * n1_dense)

        cm_fast = LA.lora_commutator_norm(a1, b1, a2, b2, s1, s2)
        cm_dense = float(np.linalg.norm(dw1 @ dw2 - dw2 @ dw1))
        self.assertLess(abs(cm_fast - cm_dense), 1e-12 * max(1.0, cm_dense))

        q, _ = np.linalg.qr(rng.standard_normal((d, 8)))
        ac1, bc1 = q[:, :4].T.copy(), q[:, :4] * np.array([1.0, 2.0, 3.0, 4.0])
        ac2, bc2 = q[:, :4].T.copy(), q[:, :4] * np.array([5.0, -1.0, 0.5, 2.0])
        self.assertLess(LA.lora_commutator_norm(ac1, bc1, ac2, bc2), 1e-13)

        ar1, br1 = rng.standard_normal((4, 96)), rng.standard_normal((64, 4))
        ar2, br2 = rng.standard_normal((5, 96)), rng.standard_normal((64, 5))
        ip_r = LA.lora_inner_product(ar1, br1, ar2, br2, 2.0, 0.5)
        ip_rd = float(np.sum((2.0 * br1 @ ar1) * (0.5 * br2 @ ar2)))
        self.assertLess(abs(ip_r - ip_rd), 1e-12 * max(1.0, abs(ip_rd)))

    def test_regulator_and_principal_angles_orthogonal_vs_colliding(self) -> None:
        rng = np.random.default_rng(19)
        d, r = 96, 6
        qb, _ = np.linalg.qr(rng.standard_normal((d, 3 * r)))
        qa, _ = np.linalg.qr(rng.standard_normal((d, 3 * r)))
        orth_loras = [
            (qa[:, i * r : (i + 1) * r].T.copy(), qb[:, i * r : (i + 1) * r].copy(), 1.0)
            for i in range(3)
        ]
        reg_orth = LA.lora_regulator_matrix(orth_loras)
        self.assertAlmostEqual(reg_orth["regulator"], 1.0, places=12)
        self.assertLess(reg_orth["max_abs_pair_cos"], 1e-12)
        for p in reg_orth["pairwise"]:
            self.assertLess(p["left_cos_max"], 1e-12)
            self.assertLess(p["right_cos_max"], 1e-12)

        a0, b0, _ = orth_loras[0]
        a_eps, b_eps, _ = orth_loras[1]
        dw_col_a = np.concatenate([a0, a_eps], axis=0)
        dw_col_b = np.concatenate([-0.98 * b0, 0.20 * b_eps], axis=1)
        reg_col = LA.lora_regulator_matrix([(a0, b0, 1.0), (dw_col_a, dw_col_b, 1.0)])
        self.assertLess(reg_col["regulator"], 0.3)
        self.assertLess(reg_col["min_pair_cos"], -0.95)

        reg_anti = LA.lora_regulator_matrix([(a0, b0, 1.0), (a0, -b0, 1.0)])
        self.assertEqual(reg_anti["regulator"], 0.0)

    def test_conflict_free_merge_eliminates_cancellation_and_preserves_orthogonal(self) -> None:
        rng = np.random.default_rng(31)
        d, r = 80, 4
        qb, _ = np.linalg.qr(rng.standard_normal((d, 2 * r)))
        qa, _ = np.linalg.qr(rng.standard_normal((d, 2 * r)))
        a0, b0 = qa[:, :r].T.copy(), qb[:, :r].copy()
        a1, b1 = qa[:, r : 2 * r].T.copy(), qb[:, r : 2 * r].copy()

        for mode in ("gram_schmidt", "subspace_prune"):
            res = LA.lora_conflict_free_merge([(a0, b0, 1.0), (a1, b1, 1.0)], mode=mode)
            self.assertAlmostEqual(res["retained_energy"][0], 1.0, places=6)
            self.assertAlmostEqual(res["retained_energy"][1], 1.0, places=6)
            dw_m = res["B_merged"] @ res["A_merged"]
            dw_true = b0 @ a0 + b1 @ a1
            self.assertLess(float(np.linalg.norm(dw_m - dw_true)), 1e-12)

        amix = np.concatenate([a0, a1], axis=0)
        bmix = np.concatenate([-0.9 * b0, 0.4359 * b1], axis=1)
        dw0, dw1 = b0 @ a0, b1 @ a1
        for mode in ("gram_schmidt", "subspace_prune"):
            res = LA.lora_conflict_free_merge([(a0, b0, 1.0), (amix, bmix, 1.0)], mode=mode)
            dw_m = res["B_merged"] @ res["A_merged"]
            self.assertGreater(res["merged_norm"], res["naive_sum_norm"] * 1.8)
            proj0 = float(np.sum(dw_m * dw0) / np.sum(dw0 * dw0))
            proj1 = float(np.sum(dw_m * dw1) / np.sum(dw1 * dw1))
            self.assertAlmostEqual(proj0, 1.0, places=5)
            self.assertAlmostEqual(proj1, 0.4359, places=4)

    def test_safetensors_cli_roundtrip_peft_and_mlx(self) -> None:
        rng = np.random.default_rng(101)
        d, r = 64, 4
        qb, _ = np.linalg.qr(rng.standard_normal((d, 2 * r)))
        qa, _ = np.linalg.qr(rng.standard_normal((d, 2 * r)))
        a0, b0 = qa[:, :r].T.astype(np.float32), qb[:, :r].astype(np.float32)
        a1, b1 = qa[:, r : 2 * r].T.astype(np.float32), qb[:, r : 2 * r].astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            peft_dir, mlx_dir = root / "peft_adapter", root / "mlx_adapter"
            peft_dir.mkdir()
            mlx_dir.mkdir()
            (peft_dir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 2 * r}))
            save_file({
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a0,
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b0,
                "base_model.model.layers.0.mlp.up_proj.lora_A.weight": a0[:, :48].copy(),
                "base_model.model.layers.0.mlp.up_proj.lora_B.weight": b0.copy(),
            }, str(peft_dir / "adapter_model.safetensors"))

            (mlx_dir / "adapter_config.json").write_text(json.dumps({"lora_parameters": {"rank": r, "scale": 2.0}}))
            save_file({
                "layers.0.self_attn.q_proj.lora_a": a1.T.copy(),
                "layers.0.self_attn.q_proj.lora_b": b1.T.copy(),
                "layers.0.mlp.up_proj.lora_a": a1[:, :48].T.copy(),
                "layers.0.mlp.up_proj.lora_b": b1.T.copy(),
            }, str(mlx_dir / "adapters.safetensors"))

            out_json = root / "audit.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = LA.main([str(peft_dir), str(mlx_dir), "--mode", "subspace_prune", "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertIn("Regulator mean=1.0000", buf.getvalue())
            rep = json.loads(out_json.read_text())
            self.assertEqual(rep["n_shared_modules"], 2)
            self.assertEqual(rep["adapters"][0]["format"], "peft")
            self.assertEqual(rep["adapters"][1]["format"], "mlx")
            self.assertAlmostEqual(rep["summary"]["mean_regulator"], 1.0, places=5)
            self.assertEqual(rep["summary"]["recommended_strategy"], "linear_sum")
            self.assertIsNotNone(rep["summary"]["mean_commutator_norm"])

    def test_bf16_lora_safetensors_pure_cpu_loading(self) -> None:
        rng = np.random.default_rng(202)
        d, r = 48, 4
        qb, _ = np.linalg.qr(rng.standard_normal((d, 2 * r)))
        qa, _ = np.linalg.qr(rng.standard_normal((d, 2 * r)))
        a0, b0 = qa[:, :r].T.astype(np.float32), qb[:, :r].astype(np.float32)
        a1, b1 = qa[:, r : 2 * r].T.astype(np.float32), qb[:, r : 2 * r].astype(np.float32)

        def _write_bf16(path: Path, tensors: dict[str, np.ndarray]) -> None:
            hdr, chunks, off = {}, [], 0
            for k, arr in tensors.items():
                raw = (np.asarray(arr, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype("<u2").tobytes()
                hdr[k] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
                chunks.append(raw)
                off += len(raw)
            hb = json.dumps(hdr).encode("utf-8")
            with path.open("wb") as fh:
                fh.write(struct.pack("<Q", len(hb)))
                fh.write(hb)
                for c in chunks:
                    fh.write(c)

        with tempfile.TemporaryDirectory() as td:
            p0, p1 = Path(td) / "bf16_a.safetensors", Path(td) / "bf16_b.safetensors"
            _write_bf16(p0, {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a0,
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b0,
            })
            _write_bf16(p1, {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a1,
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b1,
            })
            rep = LA.audit_adapter_paths([p0, p1])
            self.assertEqual(rep["n_shared_modules"], 1)
            self.assertGreater(rep["summary"]["mean_regulator"], 0.99)


if __name__ == "__main__":
    unittest.main()
