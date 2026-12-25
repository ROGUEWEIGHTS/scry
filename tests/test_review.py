# Depends on NumPy and unittest. Reproduces scanner review counterexamples without checkpoint data.
from pathlib import Path
from unittest.mock import patch
import unittest
import json

import numpy as np

from scry import xray_cli
from scry.diagnostics import position_profile
from scry.xray_core import analyze_layer_qo
from scry.xray_core import scan_bus_coupling


class ReviewTests(unittest.TestCase):
    def test_incomplete_kv_evidence(self):
        from scry.xray_core import build_kv_budget_mask
        row = dict(layer=7,n_kv_heads=2,o_m2=2.,q_m2=1.,
                   kv_groups=dict(o_max_ret=[1.,.5],o_mean_ret=[.9,.4],q_mean_ret=[.1,.5]))
        self.assertEqual(build_kv_budget_mask([row])["provisional_layers"],[7])
        for batch in ([], [row,dict(row,n_kv_heads=1)], [dict(row,q_m2=float('nan'))],
                      [dict(row,kv_groups=dict(row['kv_groups'],o_max_ret=[1.]))]):
            with self.assertRaises(ValueError):
                build_kv_budget_mask(batch)

    def test_condition_stationarity(self):
        from scry.entropic_scaling import entropic_scaling
        for delta in (0., .001):
            w = np.zeros((2, 2, 2))
            w[0,0,1], w[0,1,0], w[1,0,0] = np.sqrt([1/3+delta, 1/3-delta, 1/3])
            for tol in (1e-7, 1e-9):
                fit = entropic_scaling(w, tol=tol, max_iter=250)
                self.assertTrue(fit["objective_stationary"])
                self.assertFalse(fit["converged"])
                self.assertEqual(fit["stopped_reason"], "unbalanced_fixed_point")
                self.assertGreater(fit["next_step_log_stretch"], .3)
        for n in (4, 8, 16):
            t = np.random.default_rng(23).normal(size=(n,n,n))
            fit = entropic_scaling(t, tol=1e-7, max_iter=250)
            self.assertTrue(fit["converged"])
            self.assertLessEqual(fit["next_step_log_stretch"], 1e-7)

    def test_control_floor_and_overlap(self):
        u = np.linalg.qr(np.random.default_rng(0).normal(size=(16,16)))[0]
        for source in (u[:,:8], u[:,:8][:,::-1]):
            edge, _ = scan_bus_coupling(source, u[:,:4].T, u[:,:4].T, u[:,8:].T, pullback_k=4)
            self.assertIsNone(edge["pullback"]["q_selected_by_v"])
        e = np.eye(16)
        for a,b in ((e[:,1:2], e[:,:4]), (e[:,:4], e[:,1:2])):
            edge, _ = scan_bus_coupling(a, e, e, e, b, 4)
            self.assertEqual(edge["top4_write_cosines"], [1.])

    def test_composite_and_rotary_nulls(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gauge_invariance"))
        self.addCleanup(sys.path.pop, 0)
        import scry.gauge_invariants as gi
        for d in (8,16):
            a = np.zeros((4,d,4))
            a[:,0,0] = 1
            b = np.ones((2,d,4))
            for scale in (1e-9, 1., 1e9):
                _, u = gi.analyze_composite_bilinear(a*scale, b, subspace_k=4)
                self.assertEqual(u.shape, (d,1))
            b[:,:,0] = 0
            result, empty = gi.analyze_composite_bilinear(a, b)
            self.assertEqual(empty.shape, (d,0))
            self.assertIsNone(result["m1_collapse"])
            self.assertIsNone(gi.composite_bus_enrichment(empty, a, b))
            self.assertIsNone(gi.subspace_overlap(empty, u)["min_cos"])
        lag = position_profile(np.diag([1.,0]), np.diag([0.,1]), 1, 1, [1], 10000)["by_lag"][0]
        self.assertIsNone(lag["norm_ratio"][0])
        self.assertAlmostEqual(lag["frobenius_norm"][0], np.sin(1))

    def test_compressed_heads_against_dense(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gauge_invariance"))
        self.addCleanup(sys.path.pop, 0)
        import scry.gauge_invariants as gi
        from scry.metrics import hosvd_core
        rng = np.random.default_rng(11)
        a, b = rng.normal(size=(36,9,3)), rng.normal(size=(6,9,3))
        dense = a @ np.repeat(b, 6, axis=0).transpose(0,2,1)
        expected, _ = hosvd_core(dense, (32,5,6))
        core = gi._compact_bilinear_hosvd_core(a, b, 5, 6)[0]
        compressed = gi._compress_heads(core, a, b, 32)
        np.testing.assert_allclose(abs(compressed[::-1]), abs(expected), atol=1e-9)

    def test_threshold_uses_unrounded_overlap(self):
        u = np.eye(16)[:, :1]
        q = np.eye(16)
        dst = np.zeros_like(u)
        dst[0, 0] = .54996
        dst[1, 0] = np.sqrt(1 - .54996**2)
        edge, _ = scan_bus_coupling(u, q, q, q, dst, 1)
        self.assertNotIn("write_overlap", edge["signals"])
        self.assertEqual(edge["classification"], "uncoupled")

    def test_theta_mismatch_rejected_before_read(self):
        meta = dict(full_attention_layers=[0], custom_rope=False, rope_theta=5000000.,
                    n_heads=8, head_dim=4, n_kv_heads=2, layer_prefix="model.layers",
                    no_rope_layer_interval=4, split_gated_q=False)
        with patch.object(xray_cli, "parse_model_config", return_value=meta), \
             patch.object(xray_cli, "load_tensor_f32") as read:
            with self.assertRaisesRegex(ValueError, "theta"):
                xray_cli.run_xray(Path("."), lags=(1,), split_half_theta=10000.)
            read.assert_not_called()

    def test_lags_reject_unequal_group_or_coordinate_layout(self):
        for args in [(np.eye(12), np.eye(8,12), 3, 2),
                     (np.eye(16), np.eye(8,12), 4, 2),
                     (np.eye(16), np.eye(4,32), 4, 2)]:
            with self.assertRaises(ValueError):
                position_profile(*args, [0], 10000.)

    def test_null_space_does_not_create_edge(self):
        wo = np.zeros((16, 8))
        wo[0, :6] = 1
        row, basis = analyze_layer_qo(wo, np.eye(8, 16), 4, 2, subspace_k=4)
        self.assertEqual(row["team_subspace_meta"]["k"], 1)
        self.assertEqual(basis.shape, (16,1))
        q = np.tile(np.eye(16)[1], (8, 1))
        np.testing.assert_allclose(q @ wo, 0)
        edge, _ = scan_bus_coupling(basis, q, q, q, pullback_k=2)
        self.assertEqual(edge["signals"], [])
        self.assertEqual(edge["pullback"]["q_selected"], 0)

    def test_isotropic_v_control(self):
        eye = np.eye(16)
        for source in [eye[:, :8], eye[:, :8][:, ::-1]]:
            edge, _ = scan_bus_coupling(source, eye[:4], eye, eye, pullback_k=4)
            self.assertIsNone(edge["pullback"]["q_selected_by_v"])

    def test_factor_reversal(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gauge_invariance"))
        self.addCleanup(sys.path.pop, 0)
        from scry.gauge_invariants import analyze_composite_bilinear
        rng = np.random.default_rng(10)
        a, b = rng.normal(size=(6,40,8)), rng.normal(size=(2,40,8))
        def measure(step):
            return analyze_composite_bilinear(a[:,:,::step], b[:,:,::step], subspace_k=0,
                                              orient_right_vectors=True)[0]
        x, y = measure(1), measure(-1)
        for name in ("raw_cond", "m1_collapse"):
            self.assertAlmostEqual(x[name], y[name], places=7)

    def test_solver_metadata(self):
        from scry.xray_core import _mode2_collapse
        t = np.zeros((4,4,4))
        for i in range(4):
            t[i,i,i] = 1
        t[0,1,2] = 1
        status = _mode2_collapse(t, t.shape, 1, xray_cli.ScalingOptions(250,1e-7))[-1]["raw"]
        self.assertFalse(status["converged"])
        self.assertEqual(status["stopped_reason"], "max_iter")

    def test_retention_with_and_without_head_compression(self):
        from scry.xray_core import _mode2_collapse, head_core_retention
        for h in (8, 36):
            t = np.random.default_rng(h).normal(size=(h, 6, 40))
            shape = (min(32,h), 5, 20)
            raw, _, _, ret, _ = _mode2_collapse(t, shape, 7)
            np.testing.assert_allclose(ret, head_core_retention(t, shape)["retention"])
            self.assertAlmostEqual(raw, xray_cli.ScalingOptions().fit(t, shape)["tensor_cond"])

    def test_bounded_basis_retention(self):
        bases, best = {}, []
        for i in range(6):
            row = dict(layer=i, o_m2=i, evidence={"status":"abstain" if i == 4 else "candidate"})
            xray_cli._retain_basis(bases, best, row, np.eye(16,8), list(range(6)), 2, 2)
        self.assertNotIn(4, bases)
        self.assertEqual([i for i in bases if bases[i].shape[1] == 8], [2,3])
        self.assertIsNone(bases[0].base)
        xray_cli._retain_basis(bases, best, dict(layer=7), np.eye(4), [7], 0, 2)
        self.assertNotIn(7, bases)

    def test_position_config(self):
        cfg = dict(hidden_size=32, num_attention_heads=4, num_hidden_layers=2,
                   partial_rotary_factor=0, no_rope_layers=[0,1])
        with patch.object(Path, "read_text", return_value=json.dumps(cfg)):
            meta = xray_cli.parse_model_config(Path("."))
            self.assertTrue(meta["custom_rope"])
            self.assertEqual(meta["no_rope_layers"], [0,1])

    def test_abstaining_destination_has_no_write_edge(self):
        from scry.scan_layers import scan_edges
        edges, tested = scan_edges(lambda *_: np.eye(16), [0, 1], [0], {0: np.eye(16, 4)},
                                   {"split_gated_q": False}, 2, True)
        self.assertEqual(tested, 1)
        record = edges["L00"][0]
        self.assertFalse(record["write_overlap_tested"])
        self.assertEqual(record["signals"], [])

    def test_oversized_scan_fails_before_reading_weights(self):
        meta = dict(full_attention_layers=list(range(96)), d_model=12288, n_heads=96, n_kv_heads=8)
        with patch.object(xray_cli, "parse_model_config", return_value=meta), \
             patch.object(xray_cli, "load_tensor_f32") as read:
            with self.assertRaisesRegex(ValueError, "36 GiB"):
                xray_cli.run_xray(Path("."), source_rank=6144, top_bus_sources=96)
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
