# Depends on: __future__, json, tempfile, unittest, pathlib, numpy, scry.bus_equivariance.
# Provides: Fast pure-CPU unit tests for equivariant multi-bus channel auto-tagging (`tag_bus_channels`, `sinkhorn_knopp`) and safetensors header auto-discovery across DeepSeek-V4.1 mHC, GLM-5.3 4x4, and Qwen4 4-bus Split-RAM layouts.
"""Pure-CPU unit tests for scry --bus-equivariance multi-bus irrep auto-tagging."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from scry.bus_equivariance import scan_checkpoint_bus_equivariance, sinkhorn_knopp, tag_bus_channels


def _write_minimal_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


class TestBusEquivariance(unittest.TestCase):
    def test_rotating_mhc_vs_split_bus_auto_tagging(self) -> None:
        # Rotating cyclic 4-stream shift (DeepSeek/GLM style)
        rot = np.array(
            [[0.15, 0.70, 0.10, 0.05],
             [0.05, 0.15, 0.70, 0.10],
             [0.10, 0.05, 0.15, 0.70],
             [0.70, 0.10, 0.05, 0.15]],
            dtype=np.float64,
        )
        res_rot = tag_bus_channels([("L0.mhc", rot), ("L1.mhc", rot)])
        self.assertEqual(res_rot["dominant_symmetry"], "rotating_cyclic_mhc")
        self.assertGreater(res_rot["cyclic_summary"]["mean_rotating_energy_frac"], 0.40)
        self.assertTrue(all(t["role_tag"] == "rotating_mhc_channel" for t in res_rot["bus_channel_tags"]))

        # Split-RAM 4-bus (Qwen4 style: s3 sealed read-only, s0 broadcast, s1/s2 private)
        split = np.array(
            [[0.55, 0.15, 0.15, 0.15],
             [0.45, 0.35, 0.15, 0.05],
             [0.45, 0.15, 0.35, 0.05],
             [0.04, 0.02, 0.02, 0.92]],
            dtype=np.float64,
        )
        res_sp = tag_bus_channels([("L10.hc", split)])
        self.assertEqual(res_sp["dominant_symmetry"], "asymmetric_split_bus")
        tags = {r["bus"]: r["role_tag"] for r in res_sp["bus_channel_tags"]}
        self.assertEqual(tags["s3"], "sealed_readonly_tape")
        self.assertEqual(tags["s0"], "trivial_broadcast")
        self.assertEqual(tags["s1"], "private_working_memory")
        self.assertEqual(tags["s2"], "private_working_memory")

        # Doubly-stochastic 2+2 Split-RAM must be classified asymmetric_split_bus (NOT symmetric_s_b)
        ds_split = np.array(
            [[0.8, 0.2, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0], [0.0, 0.0, 0.9, 0.1], [0.0, 0.0, 0.1, 0.9]],
            dtype=np.float64,
        )
        res_ds_sp = tag_bus_channels([("L5.ds", ds_split)])
        self.assertEqual(res_ds_sp["dominant_symmetry"], "asymmetric_split_bus")
        self.assertIn("mean_subspace_split_defect", res_ds_sp["symmetric_summary"])
        self.assertIn("sym_split_defect", res_ds_sp["per_matrix_sample"][0])

        # Exact S_B equivariant matrices (I_4, a*I + b*11^T, uniform 11^T/B) must NOT be tagged rotating_cyclic_mhc
        for mat in (np.eye(4), 0.6 * np.eye(4) + 0.1 * np.ones((4, 4))):
            r_sym = tag_bus_channels([("L0.sym", mat)])
            self.assertEqual(r_sym["dominant_symmetry"], "symmetric_s_b")
        r_unif = tag_bus_channels([("L0.unif", np.full((4, 4), 0.25))])
        self.assertEqual(r_unif["dominant_symmetry"], "symmetric_s_b")
        self.assertTrue(all(t["role_tag"] == "trivial_broadcast" for t in r_unif["bus_channel_tags"]))

        # Verify sinkhorn_knopp doubly-stochastic row/col sums including strongly imbalanced logits
        sk = sinkhorn_knopp(np.array([[2.0, -1.0, 0.5, 0.0], [0.0, 3.0, -2.0, 1.0], [-1.0, 0.0, 4.0, -0.5], [1.0, 1.0, -1.0, 2.0]]))
        np.testing.assert_allclose(sk.sum(axis=1), 1.0, atol=1e-8)
        np.testing.assert_allclose(sk.sum(axis=0), 1.0, atol=1e-8)
        imbal = np.zeros((4, 4), dtype=np.float64)
        imbal[0, 0] = 20.0
        sk_imbal = sinkhorn_knopp(imbal)
        np.testing.assert_allclose(sk_imbal.sum(axis=1), 1.0, atol=1e-8)
        np.testing.assert_allclose(sk_imbal.sum(axis=0), 1.0, atol=1e-8)

    def test_checkpoint_discovery_across_three_architectures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. DeepSeek-V4.1 layout
            ds_dir = root / "ds"
            ds_dir.mkdir()
            vec = np.zeros(24, dtype=np.float32)
            vec[8:24] = np.array([[0, 3, 0, 0], [0, 0, 3, 0], [0, 0, 0, 3], [3, 0, 0, 0]], dtype=np.float32).reshape(-1)
            _write_minimal_safetensors(ds_dir / "loomcore.safetensors", {"language_model.layers.0.hc_attn_base": vec})
            r_ds = scan_checkpoint_bus_equivariance(ds_dir)
            self.assertEqual(r_ds["architecture_family"], "deepseek_v41_mhc")
            self.assertEqual(r_ds["dominant_symmetry"], "rotating_cyclic_mhc")

            # 2. GLM-5.3 mHC 4x4 layout
            glm_dir = root / "glm"
            glm_dir.mkdir()
            _write_minimal_safetensors(glm_dir / "model.safetensors", {"model.layers.0.mhc_h_res": sinkhorn_knopp(vec[8:24].reshape(4, 4)).astype(np.float32)})
            r_glm = scan_checkpoint_bus_equivariance(glm_dir)
            self.assertEqual(r_glm["architecture_family"], "glm_or_mhc_4stream")

            # 3. Qwen4 4-bus layout
            q4_dir = root / "q4"
            q4_dir.mkdir()
            w_inj = np.zeros((4, 16), dtype=np.float32)
            w_inj[3, 12:16] = 5.0  # s3 self-sealed
            w_inj[0, 0:4] = 2.0
            w_inj[1, 0:4] = 2.0
            w_inj[2, 0:4] = 2.0
            _write_minimal_safetensors(q4_dir / "model.safetensors", {"model.layers.4.attn_hyper_connection.block_inject_weight.weight": w_inj})
            r_q4 = scan_checkpoint_bus_equivariance(q4_dir)
            self.assertEqual(r_q4["architecture_family"], "qwen4_4bus_split_ram")
            tags = {r["bus"]: r["role_tag"] for r in r_q4["bus_channel_tags"]}
            self.assertEqual(tags["s3"], "sealed_readonly_tape")


if __name__ == "__main__":
    unittest.main()
