# Depends on: __future__, math, unittest, numpy, scry.differential_mri.
# Provides: Pure-CPU unit tests for `scry.differential_mri` verifying exact GL(d_h) gauge invariance, SwiGLU scale-gauge invariance, projected/low-rank/random rollback controls, and SO(2) angle shift invertibility.
"""Unit tests for `scry.differential_mri`."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry import differential_mri as dm


class TestDifferentialMRI(unittest.TestCase):
    def test_matrix_diff_spectrum_exact_rank_and_energy(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.standard_normal((48, 96))
        u, _ = np.linalg.qr(rng.standard_normal((48, 3)))
        v, _ = np.linalg.qr(rng.standard_normal((96, 3)))
        dw = (u * np.array([10.0, 5.0, 2.0])) @ v.T
        spec = dm.matrix_diff_spectrum(a, a + dw)
        self.assertAlmostEqual(spec["frob_dw"], math.sqrt(129.0), places=5)
        self.assertAlmostEqual(spec["top1_e"], 100.0 / 129.0, places=4)
        self.assertAlmostEqual(spec["top4_e"], 1.0, places=5)
        self.assertGreater(spec["erank"], 1.5)
        self.assertLess(spec["erank"], 3.0)

    def test_head_operator_diff_is_gl_gauge_invariant(self) -> None:
        rng = np.random.default_rng(11)
        d, nh, nkv, dh = 32, 4, 2, 8
        qa, ka = rng.standard_normal((nh * dh, d)), rng.standard_normal((nkv * dh, d))
        va, oa = rng.standard_normal((nkv * dh, d)), rng.standard_normal((d, nh * dh))
        qb, kb = qa + 0.1 * rng.standard_normal(qa.shape), ka + 0.1 * rng.standard_normal(ka.shape)
        vb, ob = va + 0.1 * rng.standard_normal(va.shape), oa + 0.1 * rng.standard_normal(oa.shape)

        base = dm.head_operator_diff(qa, ka, va, oa, qb, kb, vb, ob, n_heads=nh, n_kv_heads=nkv)

        # Apply random invertible GL(dh) gauge per KV group to V and inverse to matching O heads
        va_g, vb_g, oa_g, ob_g = va.copy(), vb.copy(), oa.copy(), ob.copy()
        for g in range(nkv):
            mat = rng.standard_normal((dh, dh)) + 2.5 * np.eye(dh)
            inv = np.linalg.inv(mat)
            va_g[g * dh : (g + 1) * dh, :] = mat @ va[g * dh : (g + 1) * dh, :]
            vb_g[g * dh : (g + 1) * dh, :] = mat @ vb[g * dh : (g + 1) * dh, :]
            for h in range(g * (nh // nkv), (g + 1) * (nh // nkv)):
                oa_g[:, h * dh : (h + 1) * dh] = oa[:, h * dh : (h + 1) * dh] @ inv
                ob_g[:, h * dh : (h + 1) * dh] = ob[:, h * dh : (h + 1) * dh] @ inv

        gauged = dm.head_operator_diff(qa, ka, va_g, oa_g, qb, kb, vb_g, ob_g, n_heads=nh, n_kv_heads=nkv)
        self.assertAlmostEqual(base["ov_rel_mean"], gauged["ov_rel_mean"], places=5)
        for h0, h1 in zip(base["ov_heads"], gauged["ov_heads"]):
            self.assertAlmostEqual(h0["rel_diff"], h1["rel_diff"], places=5)
            self.assertAlmostEqual(h0["norm_trace_a"], h1["norm_trace_a"], places=5)

    def test_swiglu_diff_scale_gauge_invariance(self) -> None:
        rng = np.random.default_rng(19)
        d, f = 24, 64
        ga, ua, da = rng.standard_normal((f, d)), rng.standard_normal((f, d)), rng.standard_normal((d, f))
        gb, ub, db = ga + 0.05 * rng.standard_normal((f, d)), ua + 0.05 * rng.standard_normal((f, d)), da + 0.05 * rng.standard_normal((d, f))
        s1 = dm.swiglu_diff_summary(ga, ua, da, gb, ub, db)
        scales = rng.uniform(0.3, 3.0, size=f)
        s2 = dm.swiglu_diff_summary(
            ga,
            ua * scales[:, None],
            da / scales[None, :],
            gb,
            ub * scales[:, None],
            db / scales[None, :],
        )
        self.assertAlmostEqual(s1["neuron_drift_mean"], s2["neuron_drift_mean"], places=5)
        self.assertAlmostEqual(s1["delta_du_cos"], s2["delta_du_cos"], places=5)

    def test_projected_lowrank_and_random_rollback_controls(self) -> None:
        rng = np.random.default_rng(23)
        wa = rng.standard_normal((32, 48))
        wb = wa + rng.standard_normal((32, 48))
        w_lr, meta_lr = dm.lowrank_rollback_np(wb, wa, rank=4, alpha=1.0)
        self.assertLess(np.linalg.norm(w_lr - wa), np.linalg.norm(wb - wa))
        w_full = dm.projected_rollback_np(wb, wa, alpha=1.0)
        self.assertLess(np.linalg.norm(w_full - wa), 1e-12)
        w_rand, meta_r = dm.random_subspace_rollback_np(wb, wa, rank=4, alpha=1.0, seed=5, target_frob=meta_lr["edit_frob"])
        self.assertAlmostEqual(float(np.linalg.norm(wb - w_rand)), meta_lr["edit_frob"], places=5)
        self.assertAlmostEqual(meta_r["edit_frob"], meta_lr["edit_frob"], places=5)

    def test_so2_angle_shift_roundtrip(self) -> None:
        w = np.array([-2.0, -1.1, 0.0, 1.5], dtype=np.float64)
        w_up = dm.so2_angle_shift_wchan(w, +0.12, g_max=0.92)
        w_back = dm.so2_angle_shift_wchan(w_up, -0.12, g_max=0.92)
        np.testing.assert_allclose(w_back, w, atol=1e-7)

    def test_summarize_checkpoint_diff_end_to_end(self) -> None:
        rng = np.random.default_rng(31)
        d, f, v = 32, 64, 50
        wa = {
            "embed.weight": rng.standard_normal((v, d)),
            "core.0.attn.q_proj.weight": rng.standard_normal((d, d)),
            "core.0.attn.k_proj.weight": rng.standard_normal((d // 2, d)),
            "core.0.attn.v_proj.weight": rng.standard_normal((d // 2, d)),
            "core.0.attn.o_proj.weight": rng.standard_normal((d, d)),
            "core.0.mlp.gate_proj.weight": rng.standard_normal((f, d)),
            "core.0.mlp.up_proj.weight": rng.standard_normal((f, d)),
            "core.0.mlp.down_proj.weight": rng.standard_normal((d, f)),
            "gate.w_chan": np.full((d,), -1.1),
        }
        wb = {k: arr + 0.05 * rng.standard_normal(arr.shape) for k, arr in wa.items()}
        rep = dm.summarize_checkpoint_diff(wa, wb, n_heads=4, n_kv_heads=2, token_groups={"digits": [1, 2, 3]})
        self.assertIn("core_attn", rep["organs"])
        self.assertIn("core.0", rep["attn_blocks"])
        self.assertIn("core.0", rep["mlp_blocks"])
        self.assertIn("digits", rep["token_subspace_diff"])

    def test_adversarial_p0_p1_regressions_in_differential_mri(self) -> None:
        # P0-08: gate scaling detected, negative gauge (u->-u, d->-d) & identical zeros have 0 drift
        eye = np.eye(4, dtype=np.float64)
        self.assertGreater(dm.swiglu_diff_summary(eye, eye, eye, 10.0 * eye, eye, eye)["neuron_drift_mean"], 0.5)
        self.assertEqual(dm.swiglu_diff_summary(eye, eye, eye, eye, -eye, -eye)["neuron_drift_mean"], 0.0)
        self.assertEqual(dm.swiglu_diff_summary(eye, eye, eye, eye, 3.0 * eye, eye / 3.0)["neuron_drift_mean"], 0.0)
        z = np.zeros((4, 4), dtype=np.float64)
        self.assertEqual(dm.swiglu_diff_summary(z, z, z, z, z, z)["neuron_drift_mean"], 0.0)
        # P0-09: invalid head geometry raises ValueError instead of silent 0.0
        with self.assertRaises(ValueError):
            dm.head_operator_diff(eye, eye, eye, eye, 2 * eye, 2 * eye, 2 * eye, 2 * eye, n_heads=24, n_kv_heads=6)
        # P1-04: empty comparison raises ValueError
        with self.assertRaises(ValueError):
            dm.summarize_checkpoint_diff({"a": eye}, {})
        # P1-05 & P1-06: rank-1 48x48 has 1 MP spike (not 22), 1x4 nonzero has erank=1.0
        r1 = dm.matrix_diff_spectrum(np.zeros((48, 48)), np.ones((48, 48)))
        self.assertEqual(r1["mp_spikes"], 1)
        s1x4 = dm.matrix_diff_spectrum(np.zeros((1, 4)), np.array([[1.0, 2.0, 3.0, 4.0]]))
        self.assertEqual(s1x4["erank"], 1.0)
        self.assertEqual(s1x4["top1_e"], 1.0)
        # P1-07: tiny weights 1e-8 -> 2e-8 keep exact organ rel_dw == 1.0
        rep_tiny = dm.summarize_checkpoint_diff({"core.0.w": 1e-8 * eye}, {"core.0.w": 2e-8 * eye}, n_heads=None, n_kv_heads=None)
        self.assertAlmostEqual(rep_tiny["organs"]["core_norms"]["rel_dw"], 1.0, places=5)
        # P0-R1: random FP64 identical & signed-gauge SwiGLU drift must have exact 0.0 drift AND 0.0 Gini!
        rng_p = np.random.default_rng(44)
        g_r, u_r, d_r = rng_p.standard_normal((32, 32)), rng_p.standard_normal((32, 32)), rng_p.standard_normal((32, 32))
        for ub_t, db_t in ((u_r, d_r), (3.0 * u_r, d_r / 3.0), (-u_r, -d_r)):
            sd_zero = dm.swiglu_diff_summary(g_r, u_r, d_r, g_r, ub_t, db_t)
            self.assertEqual(sd_zero["neuron_drift_max"], 0.0)
            self.assertEqual(sd_zero["neuron_drift_gini"], 0.0)
        # P1-R4: tiny 1e-18*I_4 spectrum has exact erank=4.0 and organ rel_dw=1.0
        s_tiny = dm.matrix_diff_spectrum(np.zeros((4, 4)), 1e-18 * eye)
        self.assertAlmostEqual(s_tiny["erank"], 4.0, places=2)
        rep_tiny18 = dm.summarize_checkpoint_diff({"core.0.w": 1e-18 * eye}, {"core.0.w": 2e-18 * eye}, n_heads=None, n_kv_heads=None)
        self.assertAlmostEqual(rep_tiny18["organs"]["core_norms"]["rel_dw"], 1.0, places=5)
        # P1-R7: empty gate.w_chan never emits NaN
        self.assertEqual(dm.gate_geometry_alarms({"gate.w_chan": np.array([])}), {})


if __name__ == "__main__":
    unittest.main()
