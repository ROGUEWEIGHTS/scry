# Depends on: unittest, numpy, scry.cohomological_spectral.
# Provides: Unit tests verifying GL(d_h)xO(D) invariance of resolvent holomorphy, Euler log-det bottleneck detection, canonical loop height invariance, equivariant bus irrep decomposition, and SPD Laplace depth kernels.
"""Unit tests for scry.cohomological_spectral."""

from __future__ import annotations

import unittest

import numpy as np

from scry.cohomological_spectral import (
    canonical_loop_height,
    equivariant_bus_decompose,
    layer_euler_logdet_spectrum,
    positive_laplace_depth_kernel,
    resolvent_holomorphy_audit,
)


class TestCohomologicalSpectral(unittest.TestCase):
    def test_resolvent_holomorphy_gauge_invariance_and_perturbation(self) -> None:
        rng = np.random.default_rng(7)
        d, dh = 24, 6
        hops = [(rng.standard_normal((d, dh)) * 0.2, rng.standard_normal((dh, d)) * 0.2) for _ in range(3)]
        res1 = resolvent_holomorphy_audit(hops)

        # Apply arbitrary O(D) residual rotation + independent GL(dh) per hop
        u_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
        hops_g = []
        for o_mat, v_mat in hops:
            g = rng.standard_normal((dh, dh)) + 2.0 * np.eye(dh)
            g_inv = np.linalg.inv(g)
            hops_g.append((u_rot @ o_mat @ g_inv, g @ v_mat @ u_rot.T))
        res2 = resolvent_holomorphy_audit(hops_g)

        self.assertAlmostEqual(res1["spectral_radius"], res2["spectral_radius"], places=10)
        self.assertAlmostEqual(res1["pole_margin"], res2["pole_margin"], places=10)
        self.assertEqual(res1["holomorphic_unit_disk"], res2["holomorphic_unit_disk"])

        # Dense stable vs unstable perturbation
        base = np.diag([0.5, -0.4, 0.3])
        small_p = np.diag([0.1, 0.1, 0.0])
        big_p = np.diag([0.7, 0.0, 0.0])
        aud = resolvent_holomorphy_audit(base, perturbations=[small_p, big_p])
        self.assertTrue(aud["holomorphic_unit_disk"])
        self.assertTrue(aud["perturbations"][0]["holomorphic_unit_disk"])
        self.assertFalse(aud["perturbations"][1]["holomorphic_unit_disk"])
        self.assertFalse(aud["stacked_holomorphic_unit_disk"])

    def test_layer_euler_logdet_detects_bottleneck(self) -> None:
        rng = np.random.default_rng(11)
        ops = []
        for li in range(6):
            if li == 3:
                # Bottleneck layer: rank-1 tiny operator
                u = rng.standard_normal((8, 1)) * 0.05
                ops.append(u @ u.T)
            else:
                ops.append(rng.standard_normal((8, 8)) * 0.35)
        res = layer_euler_logdet_spectrum(ops)
        self.assertEqual(res["n_layers"], 6)
        self.assertIn(3, res["bottleneck_layers"])

    def test_canonical_loop_height_constant_on_contractive_map(self) -> None:
        rng = np.random.default_rng(19)
        d = 16
        x_star = rng.standard_normal(d)
        v0 = rng.standard_normal(d)
        gamma = 0.65
        traj = np.stack([x_star + (gamma ** k) * v0 for k in range(8)], axis=0)
        res = canonical_loop_height(traj)
        self.assertTrue(res["contractive"])
        self.assertAlmostEqual(res["estimated_gamma"], gamma, places=4)
        self.assertLess(res["canonical_height_cv"], 1e-4)
        self.assertEqual(res["recommended_halt_step"], 7)

    def test_equivariant_bus_decompose_cyclic_and_symmetric(self) -> None:
        # Pure cyclic shift (exact Z_4 equivariant) -> zero equivariance defect
        shift = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=np.float64)
        c_res = equivariant_bus_decompose(shift, group="cyclic")
        self.assertLess(c_res["equivariance_defect"], 1e-12)
        self.assertAlmostEqual(c_res["trivial_energy_frac"], 0.25, places=6)

        # Pure symmetric broadcast (1 1^T / 4) -> 100% trivial irrep, zero defect
        bcast = np.full((4, 4), 0.25, dtype=np.float64)
        s_res = equivariant_bus_decompose(bcast, group="symmetric")
        self.assertLess(s_res["equivariance_defect"], 1e-12)
        self.assertAlmostEqual(s_res["trivial_energy_frac"], 1.0, places=6)

        # Asymmetric Split-RAM matrix breaks S_4 equivariance -> nonzero defect
        split_ram = np.array(
            [[0.9, 0.0, 0.0, 0.1], [0.0, 0.8, 0.2, 0.0], [0.0, 0.1, 0.9, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        s_asym = equivariant_bus_decompose(split_ram, group="symmetric")
        self.assertGreater(s_asym["equivariance_defect"], 0.01)
        self.assertGreater(s_asym["nontrivial_energy_frac"], 0.5)

    def test_positive_laplace_depth_kernel_is_spd(self) -> None:
        layers = np.arange(16, dtype=np.float64)
        lags = np.abs(layers[:, None] - layers[None, :])
        k_mat = positive_laplace_depth_kernel(lags)
        self.assertTrue(np.allclose(np.diag(k_mat), 1.0))
        self.assertTrue(np.all(k_mat > 0.0))
        eigs = np.linalg.eigvalsh(k_mat)
        self.assertGreater(float(eigs[0]), 0.0)

    def test_loop_scan_dispatches_loom_geoq4_checkpoint_pure_cpu(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from safetensors.numpy import save_file
        from scry.loop_scan import run as loop_scan_run

        rng = np.random.default_rng(99)
        d, n_h, n_kv = 64, 4, 2
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cfg = {"cfg": {"d_model": d, "n_heads": n_h, "n_kv_heads": n_kv, "core_layers": 2, "k_eval_loops": 4}, "geoq4": {"bits": 4, "group_size": 32}}
            (p / "config_geoq4.json").write_text(json.dumps(cfg))
            tensors = {}
            for li in range(2):
                tensors[f"core.{li}.attn.o_proj.weight"] = (rng.standard_normal((d, d)) * 0.08).astype(np.float32)
                tensors[f"core.{li}.attn.v_proj.weight"] = (rng.standard_normal((d // 2, d)) * 0.08).astype(np.float32)
            save_file(tensors, str(p / "weights_geoq4.safetensors"))
            rep = loop_scan_run(p, None)
            self.assertEqual(rep["model"], "loom_vres_loop_geoq4")
            self.assertTrue(rep["resolvent_holomorphy"]["holomorphic_unit_disk"])
            self.assertEqual(rep["layer_euler_logdet"]["n_layers"], 2)
            self.assertTrue(rep["canonical_loop_height"]["contractive"])


if __name__ == "__main__":
    unittest.main()
