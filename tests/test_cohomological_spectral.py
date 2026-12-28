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
        self.assertAlmostEqual(res1["kreiss_lower_bound"], res2["kreiss_lower_bound"], places=10)
        self.assertEqual(res1["holomorphic_unit_disk"], res2["holomorphic_unit_disk"])

        # Regression: nilpotent rank-deficient factored operator Kreiss matches dense & is O(D)-invariant
        o_nil = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 0.0]], dtype=np.float64)
        v_nil = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        p_swap = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        k_dense = resolvent_holomorphy_audit(o_nil @ v_nil)["kreiss_lower_bound"]
        k_fac = resolvent_holomorphy_audit([(o_nil, v_nil)])["kreiss_lower_bound"]
        k_rot = resolvent_holomorphy_audit([(p_swap @ o_nil, v_nil @ p_swap.T)])["kreiss_lower_bound"]
        self.assertAlmostEqual(k_fac, k_dense, places=10)
        self.assertAlmostEqual(k_rot, k_dense, places=10)

        # Dense stable vs unstable perturbation
        base = np.diag([0.5, -0.4, 0.3])
        small_p = np.diag([0.1, 0.1, 0.0])
        big_p = np.diag([0.7, 0.0, 0.0])
        aud = resolvent_holomorphy_audit(base, perturbations=[small_p, big_p])
        self.assertTrue(aud["holomorphic_unit_disk"])
        self.assertTrue(aud["perturbations"][0]["holomorphic_unit_disk"])
        self.assertFalse(aud["perturbations"][1]["holomorphic_unit_disk"])
        self.assertFalse(aud["stacked_holomorphic_unit_disk"])

        # Exact pole on z_eval must yield JSON-safe None (never inf)
        import json
        pole_aud = resolvent_holomorphy_audit(np.diag([2.0, 0.3]), z_eval=(0.5, 0.8))
        self.assertIsNone(pole_aud["log_dynamical_zeta"]["z_0.50"])
        self.assertIsNotNone(pole_aud["log_dynamical_zeta"]["z_0.80"])
        json.dumps(pole_aud, allow_nan=False)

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
        self.assertEqual(res["bottleneck_layers"], [3])
        self.assertFalse(res["has_pole"])

        # Regression: unscaled slogdet flags exact pole (M=[2], z=0.5) as None + identical tiny scalars aren't bottlenecks
        pole_res = layer_euler_logdet_spectrum([np.array([[2.0]])], z_grid=(0.5, 0.25))
        self.assertTrue(pole_res["has_pole"])
        self.assertIsNone(pole_res["euler_logdet"]["z_0.50"])
        self.assertAlmostEqual(pole_res["euler_logdet"]["z_0.25"], -float(np.log(0.5)), places=5)
        tiny_same = layer_euler_logdet_spectrum([np.array([[5e-4]]) for _ in range(3)])
        self.assertEqual(tiny_same["bottleneck_layers"], [])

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
        self.assertEqual(res["halt_reason"], "tolerance_reached")

        # Regressions: alternating contraction works; divergent & uncrossed return recommended_halt_step=None
        alt = np.stack([x_star + ((-0.5) ** k) * v0 for k in range(7)], axis=0)
        r_alt = canonical_loop_height(alt)
        self.assertTrue(r_alt["contractive"])
        self.assertLess(r_alt["canonical_height_cv"], 1e-6)
        self.assertEqual(r_alt["recommended_halt_step"], 5)

        r_div = canonical_loop_height(np.array([[1.0], [2.0], [4.0], [8.0], [16.0]]))
        self.assertFalse(r_div["contractive"])
        self.assertAlmostEqual(r_div["estimated_gamma"], 2.0, places=5)
        self.assertIsNone(r_div["recommended_halt_step"])
        self.assertEqual(r_div["halt_reason"], "non_contractive")

        r_unc = canonical_loop_height(np.array([[1.0], [0.5], [0.25], [0.125], [0.0625]]), halt_rel_tol=0.05)
        self.assertTrue(r_unc["contractive"])
        self.assertIsNone(r_unc["recommended_halt_step"])
        self.assertEqual(r_unc["halt_reason"], "tolerance_not_reached")

    def test_equivariant_bus_decompose_cyclic_and_symmetric(self) -> None:
        # Pure cyclic shift (exact Z_4 equivariant, NOT S_4 equivariant by Schur's Lemma)
        shift = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=np.float64)
        c_res = equivariant_bus_decompose(shift, group="cyclic")
        self.assertLess(c_res["equivariance_defect"], 1e-12)
        self.assertAlmostEqual(c_res["trivial_energy_frac"], 0.25, places=6)
        s_shift = equivariant_bus_decompose(shift, group="symmetric")
        self.assertLess(s_shift["subspace_split_defect"], 1e-12)
        self.assertGreater(s_shift["equivariance_defect"], 0.5)

        # Exchangeable S_4 matrix (a*I + b*1*1^T) -> zero Schur S_4 defect
        exch = 0.6 * np.eye(4, dtype=np.float64) + 0.1 * np.ones((4, 4), dtype=np.float64)
        s_exch = equivariant_bus_decompose(exch, group="symmetric")
        self.assertLess(s_exch["equivariance_defect"], 1e-12)
        self.assertLess(s_exch["subspace_split_defect"], 1e-12)

        # Pure symmetric broadcast (1 1^T / 4) -> 100% trivial irrep, zero defect
        bcast = np.full((4, 4), 0.25, dtype=np.float64)
        s_res = equivariant_bus_decompose(bcast, group="symmetric")
        self.assertLess(s_res["equivariance_defect"], 1e-12)
        self.assertAlmostEqual(s_res["trivial_energy_frac"], 1.0, places=6)

        # Doubly-stochastic 2+2 Split-RAM has zero subspace_split_defect yet breaks S_4 AND Z_4
        ds_split = np.array(
            [[0.8, 0.2, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0], [0.0, 0.0, 0.9, 0.1], [0.0, 0.0, 0.1, 0.9]],
            dtype=np.float64,
        )
        s_ds = equivariant_bus_decompose(ds_split, group="symmetric")
        c_ds = equivariant_bus_decompose(ds_split, group="cyclic")
        self.assertLess(s_ds["subspace_split_defect"], 1e-12)
        self.assertGreater(s_ds["equivariance_defect"], 0.15)
        self.assertGreater(c_ds["equivariance_defect"], 0.1)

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

    def test_loop_scan_dispatches_loom_geoq4_and_fp32_checkpoints_pure_cpu(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from safetensors.numpy import save_file
        from scry.loop_scan import _unpack_affine_q4, run as loop_scan_run

        def _pack_q4(w: np.ndarray, gs: int = 32):
            rows, cols = w.shape
            w_g = w.reshape(rows, cols // gs, gs)
            lo = w_g.min(axis=-1, keepdims=True)
            hi = w_g.max(axis=-1, keepdims=True)
            sc = np.maximum((hi - lo) / 15.0, 1e-6)
            q = np.clip(np.round((w_g - lo) / sc), 0, 15).astype(np.uint32).reshape(rows, cols // 8, 8)
            shifts = np.arange(0, 32, 4, dtype=np.uint32)
            packed = np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint32)
            return packed, sc[..., 0].astype(np.float32), lo[..., 0].astype(np.float32)

        rng = np.random.default_rng(99)
        d, n_h, n_kv = 64, 4, 2
        wo0 = (rng.standard_normal((d, d)) * 0.08).astype(np.float32)
        pk, sc, bi = _pack_q4(wo0, gs=32)
        np.testing.assert_allclose(_unpack_affine_q4(pk, sc, bi, bits=4, group_size=32), wo0, atol=0.04)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "geoq4"
            p.mkdir()
            cfg = {"cfg": {"d_model": d, "n_heads": n_h, "n_kv_heads": n_kv, "core_layers": 2, "k_eval_loops": 4}, "geoq4": {"bits": 4, "group_size": 32}}
            (p / "config_geoq4.json").write_text(json.dumps(cfg))
            tensors = {
                "core.0.attn.o_proj.weight": pk, "core.0.attn.o_proj.scales": sc, "core.0.attn.o_proj.biases": bi,
                "core.0.attn.v_proj.weight": (rng.standard_normal((d // 2, d)) * 0.08).astype(np.float32),
                "core.1.attn.o_proj.weight": (rng.standard_normal((d, d)) * 0.08).astype(np.float32),
                "core.1.attn.v_proj.weight": (rng.standard_normal((d // 2, d)) * 0.08).astype(np.float32),
            }
            save_file(tensors, str(p / "weights_geoq4.safetensors"))
            rep = loop_scan_run(p, None)
            self.assertEqual(rep["model"], "loom_vres_loop_geoq4")
            self.assertTrue(rep["resolvent_holomorphy"]["holomorphic_unit_disk"])
            self.assertEqual(rep["layer_euler_logdet"]["n_layers"], 2)
            self.assertTrue(rep["canonical_loop_height"]["contractive"])
            json.dumps(rep, allow_nan=False)
            with self.assertRaises(ValueError):
                loop_scan_run(p, [1, 2, 3])

            p_fp = Path(td) / "fp32"
            p_fp.mkdir()
            (p_fp / "result_LoomVResLoopPlus.json").write_text(json.dumps(cfg))
            fp_tensors = {
                "core.0.attn.o_proj.weight": wo0, "core.0.attn.v_proj.weight": tensors["core.0.attn.v_proj.weight"],
                "core.1.attn.o_proj.weight": tensors["core.1.attn.o_proj.weight"], "core.1.attn.v_proj.weight": tensors["core.1.attn.v_proj.weight"],
            }
            save_file(fp_tensors, str(p_fp / "weights_LoomVResLoopPlus.safetensors"))
            rep_fp = loop_scan_run(p_fp, None)
            self.assertEqual(rep_fp["model"], "loom_vres_loop_fp32")
            json.dumps(rep_fp, allow_nan=False)

            # Regression: verify single z_gate scaling (h_{k+1} = (1-z)h_k + z*(T_core h_k + b)) on T_core = 0.5*I -> gamma = 0.37 + 0.63*0.5 = 0.685
            p_iso = Path(td) / "iso_fp32"
            p_iso.mkdir()
            cfg_iso = {"cfg": {"d_model": 16, "n_heads": 4, "n_kv_heads": 4, "core_layers": 1, "k_eval_loops": 4}}
            (p_iso / "result_LoomVResLoopPlus.json").write_text(json.dumps(cfg_iso))
            save_file(
                {
                    "core.0.attn.o_proj.weight": np.eye(16, dtype=np.float32),
                    "core.0.attn.v_proj.weight": (2.0 * np.eye(16, dtype=np.float32)),
                },
                str(p_iso / "weights_LoomVResLoopPlus.safetensors"),
            )
            rep_iso = loop_scan_run(p_iso, None)
            self.assertAlmostEqual(rep_iso["resolvent_holomorphy"]["spectral_radius"], 0.37 + 0.63 * 0.5, places=5)
            self.assertAlmostEqual(rep_iso["raw_resolvent_holomorphy"]["spectral_radius"], 0.5, places=5)
            self.assertAlmostEqual(rep_iso["canonical_loop_height"]["estimated_gamma"], 0.37 + 0.63 * 0.5, places=4)
            self.assertEqual(rep_iso["audit_scope"], "static_projected_linearized_recurrence")

            # v1.2 Cartan-Dieudonne Householder + V0 Split-RAM auto-inference without config JSON
            p_v12 = Path(td) / "v12_fp32"
            p_v12.mkdir()
            d12 = 32
            save_file(
                {
                    "prelude.0.attn.q_norm.weight": np.ones(8, dtype=np.float32),
                    "core.0.attn.o_proj.weight": (rng.standard_normal((d12, d12)) * 0.08).astype(np.float32),
                    "core.0.attn.v_proj.weight": (rng.standard_normal((16, d12)) * 0.08).astype(np.float32),
                    "core.0.attn.v_lambda": np.array(-4.0, dtype=np.float32),
                    "core.1.attn.o_proj.weight": (rng.standard_normal((d12, d12)) * 0.08).astype(np.float32),
                    "core.1.attn.v_proj.weight": (rng.standard_normal((16, d12)) * 0.08).astype(np.float32),
                    "core.1.attn.v_lambda": np.array(-3.5, dtype=np.float32),
                    "exit_layers.0.attn.v_lambda": np.array(-0.5, dtype=np.float32),
                    "exit_layers.1.attn.v_lambda": np.array(0.0, dtype=np.float32),
                    "gate.du_proj.weight": (rng.standard_normal((d12, 16)) * 0.1).astype(np.float32),
                    "gate.u1_proj.weight": (rng.standard_normal((d12, 16)) * 0.2).astype(np.float32),
                },
                str(p_v12 / "weights_LoomVResLoopV12_s11.safetensors"),
            )
            rep_v12 = loop_scan_run(p_v12, None)
            self.assertEqual(rep_v12["architecture"], "LoomVResLoopV12")
            self.assertEqual(rep_v12["core_layers"], 2)
            self.assertEqual(rep_v12["d_model"], d12)
            self.assertEqual(rep_v12["cartan_householder"]["n_pairs"], 1)
            self.assertGreater(rep_v12["cartan_householder"]["du_proj_erank"], 1.0)
            self.assertGreater(rep_v12["v0_split_ram"]["split_ram_ratio"], 10.0)
            json.dumps(rep_v12, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
