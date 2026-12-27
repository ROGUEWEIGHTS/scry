# Depends on: contextlib, io, json, numpy, pathlib, scry, unittest.
# Provides: test_diagnostics module for scry.
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scry import cli
from scry.diagnostics import compare_teams, position_profile, team_evidence
from scry.scan_layers import scan_edges
from scry.core import scan_bus_coupling


class Diagnostics(unittest.TestCase):
    def test_solver_controls_and_fused_qkv(self):
        from scry.diagnostics import split_qkv
        from scry.metrics import ScalingOptions
        for steps,tol in [(0, 1e-9), (True, 1e-9), (1, 0), (1, float("nan")), (1,1e-15)]:
            with self.assertRaises(ValueError):
                ScalingOptions(steps,tol)
        rng = np.random.default_rng(31)
        cfg = dict(num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                   hidden_size=16, model_type="phi3")
        fused = rng.normal(size=(32,16))
        with patch.object(Path, "read_text", return_value=json.dumps(cfg)):
            meta = cli.parse_model_config(Path("."))
        self.assertTrue(meta["fused_qkv"])
        qkv = split_qkv(fused, meta)
        np.testing.assert_array_equal(qkv["q_proj"], fused[:16])
        np.testing.assert_array_equal(qkv["k_proj"], fused[16:24])
        np.testing.assert_array_equal(qkv["v_proj"], fused[24:])
        with self.assertRaises(ValueError):
            split_qkv(fused[:-1], meta)
        with self.assertRaises(ValueError):
            split_qkv(fused, {**meta, "split_gated_q": True})
        weights = dict(o_proj=rng.normal(size=(16, 16)), qkv_proj=fused,
                       q_proj=fused[:16], k_proj=fused[16:24], v_proj=fused[24:])
        def load(_, name):
            return weights[name.split(".")[-2]]
        with patch.object(cli,"parse_model_config",return_value=meta), \
             patch.object(cli,"load_tensor_f32",side_effect=load), redirect_stdout(io.StringIO()):
            opts = dict(compare=True,solver=ScalingOptions(1,1e-9))
            report = cli.run_scan(Path("."),**opts)
            self.assertFalse(report["scan"]["all_converged"])
            self.assertEqual(report["scan"]["solver"]["max_iter"],1)
            self.assertEqual(len(report["layers"][0]["unfinished_solves"]),8)
            self.assertEqual(report["scan"]["provisional_by_projection"],dict(o=[0],q=[0],ov=[0],qk=[0]))
            with self.assertRaisesRegex(RuntimeError, "unfinished"):
                cli.run_scan(Path("."),require_converged=True,**opts)
            meta["fused_qkv"]=False
            self.assertEqual(report["layers"],cli.run_scan(Path("."),**opts)["layers"])

    def test_pullback_controls(self):
        u = np.eye(32)[:, :4]
        q = np.diag([1., 1., 6., 7.] + [0.]*28)
        v = np.diag([4., 4.] + [0.]*30)
        edge, chosen = scan_bus_coupling(u, q, q, v, u, 2)
        p = edge["pullback"]
        self.assertAlmostEqual(p["q_random_expected"], 8.)
        self.assertGreater(p["q_selected"], p["q_random_expected"])
        self.assertAlmostEqual(p["q_selected_by_v"], p["q_writer"])
        np.testing.assert_allclose(chosen @ chosen.T, u[:, 2:] @ u[:, 2:].T)
        self.assertFalse(p["redundant"])
        other, _ = scan_bus_coupling(u, q, q, v, u, 4)
        self.assertEqual(other["signals"], ["q", "k", "v", "write_overlap"])
        self.assertTrue(other["pullback"]["redundant"])
        self.assertEqual(other["q_enrichment"], other["q_pullback_enrichment"])
        only_key, _ = scan_bus_coupling(u, np.eye(32), q, np.eye(32), pullback_k=4)
        self.assertEqual(only_key["classification"], "key_reader")

    def test_coverage_and_reads(self):
        reads = []
        def load(layer, proj):
            reads.append((layer, proj))
            return np.eye(16)
        bases = {i: np.eye(16)[:, i:i+1] for i in range(8)}
        meta = {"split_gated_q": False}
        edges, n = scan_edges(load, list(bases), list(range(7)), bases, meta, 1, True)
        self.assertEqual(n, 28)
        self.assertEqual(len(reads), 21)
        self.assertEqual(len(set(reads)), len(reads))
        self.assertEqual(len(edges["L00"]), 7)
        self.assertFalse(edges["L00"][0]["signals"])
        self.assertEqual(scan_edges(load, [0, 1], [0], bases, meta, 1, False), ({"L00": []}, 1))

    def test_abstain_and_groups(self):
        flat = team_evidence([0, 1], 1, 4, 2, 1)
        self.assertFalse(flat["within_group_contrast"])
        self.assertEqual(flat["candidate_heads"], [])
        self.assertEqual(team_evidence([0, 2], 1.1, 4, 2, 1.2)["status"], "abstain")
        self.assertEqual(team_evidence([0, 2], 2, 4, 2, 1.2)["matched_team_count"], 4)
        diff = compare_teams([0, 2], [1, 3], 2)
        self.assertEqual(diff["heads"]["jaccard"], 0)
        self.assertEqual(diff["kv_groups"]["jaccard"], 1)

    def test_lag_profile(self):
        rng = np.random.default_rng(42)
        q, k = rng.normal(size=(16, 9)), rng.normal(size=(8, 9))
        result = position_profile(q, k, 4, 2, [0, 7], 10000.)
        c, s = np.diag(np.cos([-7., -.07])), np.diag(np.sin([-7., -.07]))
        rotation = np.block([[c, -s], [s, c]])
        for h in range(4):
            a = q.reshape(4,4,9)[h].T
            b = k.reshape(2,4,9)[h//2]
            x, y = a @ b, a @ rotation @ b
            lag = result["by_lag"][1]
            self.assertAlmostEqual(lag["norm_ratio"][h], np.linalg.norm(y)/np.linalg.norm(x))
            self.assertAlmostEqual(lag["cosine"][h], np.sum(x*y)/np.linalg.norm(y)/np.linalg.norm(x))
        unrotated = position_profile(q, k, 4, 2, [4096], None)
        np.testing.assert_allclose(unrotated["by_lag"][0]["cosine"], 1)
        with self.assertRaises(ValueError):
            position_profile(q, k, 4, 2, [-1], 1.)

    def test_scan_report(self):
        from scry.metrics import ScalingOptions
        rng = np.random.default_rng(5)
        meta = dict(full_attention_layers=[1, 3], n_heads=4, n_kv_heads=2, head_dim=12, d_model=40,
                    layer_prefix="model.layers", split_gated_q=False, no_rope_layer_interval=4, custom_rope=False)
        weights = {"o_proj": rng.normal(size=(40,48)), "q_proj": rng.normal(size=(48,40)),
                   "k_proj": rng.normal(size=(24,40)), "v_proj": rng.normal(size=(24,40))}
        def load(_, name):
            return weights[name.split(".")[-2]]
        with patch.object(cli, "parse_model_config", return_value=meta), \
             patch.object(cli, "load_tensor_f32", side_effect=load), redirect_stdout(io.StringIO()):
            fast_solver = ScalingOptions(40, 1e-4)
            opts = dict(source_rank=4, subspace_k=2, all_edges=True, min_team_size=1, solver=fast_solver)
            plain = cli.run_scan(Path("."), **opts)
            both = cli.run_scan(Path("."), compare=True, lags=(0,5), split_half_theta=10000, **opts)
            self.assertEqual(plain["kv_budget"], both["kv_budget"])
            from scry.eval_helpers import static_cliff_team
            self.assertEqual(both["scan"]["min_team_size"], 1)
            for row in both["layers"]:
                for selector, values in ((row, row["o_retention"]), (row["query"], row["q_retention"]),
                                         (row["ov"], row["ov"]["retention"]), (row["qk"], row["qk"]["retention"])):
                    self.assertEqual(selector["cliff_team_heads"], static_cliff_team(values, min_k=1)[0])
            self.assertEqual(both["kv_budget"]["layer_indices"], [1,3])
            self.assertEqual(both["layers"][1]["position_profile"]["mode"], "NoPE")
            self.assertIn("o_vs_ov", both["layers"][0])
            self.assertIn("q_vs_qk", both["layers"][0])
            self.assertEqual(both["scan"]["tested_edges"], 1)
            self.assertEqual(both["cross_layer_buses"]["L01"][0]["pullback"]["source_rank"], 4)
            abstain = cli.run_scan(Path("."), min_cliff_ratio=1e10, **opts)
            self.assertEqual(abstain["scan"]["untested_sources"], [1])
            self.assertEqual(abstain["cross_layer_buses"], {})
            json.dumps(both, allow_nan=False)
            meta["no_rope_layers"] = [1, 0, 1, 1]
            with patch("scry.core._writer_basis", side_effect=AssertionError):
                skipped = cli.run_scan(Path("."), top_bus_sources=0, lags=(1,), split_half_theta=10000, solver=fast_solver)
            self.assertEqual([r["position_profile"]["mode"] for r in skipped["layers"]], ["NoPE", "split_half"])
            for row in both["layers"]:
                for name in ("ov", "qk"):
                    for side, fit in row[name]["scaling"].items():
                        self.assertEqual(f"{name}.{side}" in row["unfinished_solves"], not fit["converged"])
            expected = [r["layer"] for r in both["layers"] if any(
                not fit["converged"] for pair in r["scaling"].values() for fit in pair.values())]
            self.assertEqual(both["scan"]["provisional_ranking_layers"], expected)
            self.assertEqual(both["kv_budget"]["provisional_layers"], expected)
            meta["custom_rope"] = True
            with self.assertRaises(ValueError):
                cli.run_scan(Path("."), lags=(1,), split_half_theta=10000)


if __name__ == "__main__":
    unittest.main()
