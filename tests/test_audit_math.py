# Depends on: json, pathlib, sys, tempfile, unittest, warnings, numpy, circuit_extras.py, hybrid_coupling.py, hybrid_routing.py, scan_routing.py, attn_mlp_graph/mlp_gauge.py.
# Provides: regression unit tests for the 6 audited math & validation invariants across the tensor-geometry toolkit.
"""Regression unit tests for audited math, gauge-stability, and scan-validation invariants."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np


from scry.circuit_extras import (  # noqa: E402
    analyze_mlp_layer,
    compact_qk_singular_values,
    gqa_group_balance,
    ov_spectrum_sign,
    qk_effective_rank_groups,
)
from scry.hybrid_coupling import analyze_full_attn_extras, analyze_readout_alignment  # noqa: E402
from scry.hybrid_routing import subspace_enrichment  # noqa: E402
from scry.mlp_gauge import (  # noqa: E402
    apply_gated_mlp_diag_scale,
    apply_gated_mlp_permutation,
    apply_gated_mlp_residual_rotation,
    sample_mlp_permutation,
    sample_positive_diag_scales,
)
from scry import scan_routing  # noqa: E402


def _make_valid_scan_doc(meta: dict, model_dir: str) -> dict:
    n_v = meta["linear_num_value_heads"]
    rows = []
    for layer in meta["linear_layers"]:
        rows.append({
            "layer": layer,
            "d_model": meta["d_model"],
            "n_v_heads": n_v,
            "n_k_heads": meta["linear_num_key_heads"],
            "d_k": meta["linear_key_head_dim"],
            "d_v": meta["linear_value_head_dim"],
            "head_bus_score": [0.5] * n_v,
            "o_frob": [1.0] * n_v,
            "ov_frob": [1.0] * n_v,
            "decay": {"survival_6tok": [0.8] * n_v, "half_life_tokens": [10.0] * n_v},
            "conv1d": {"v_history_energy_frac": [0.5] * n_v},
        })
    return {"model_dir": model_dir, "config": dict(meta), "linear_layers": rows}


class TestAuditedMathInvariants(unittest.TestCase):
    def test_high1_compact_qk_singular_values_exact_and_gl_invariant(self):
        # Exact Astra reproduction: Q^T K = I_2 -> svs [1, 1], eff_rank 2.0, low_rank_score 0.5
        q = np.array([[1.0, 0.0], [2.0, 1.0]], dtype=np.float64)
        k = np.linalg.inv(q.T)
        np.testing.assert_allclose(compact_qk_singular_values(q, k), [1.0, 1.0], atol=1e-12)
        res = qk_effective_rank_groups(q, k, n_heads=1, n_kv_heads=1)
        self.assertEqual(res["head_eff_rank"], [2.0])
        self.assertEqual(res["group_mean_eff_rank"], [2.0])
        self.assertEqual(res["group_low_rank_score"], [0.5])

        # Rectangular (d_h < D and d_h > D) + GL(d_h) gauge invariance vs direct SVD
        rng = np.random.default_rng(2026)
        for d_h, d_model in ((6, 32), (12, 8)):
            wq = rng.normal(size=(d_h, d_model))
            wk = rng.normal(size=(d_h, d_model))
            direct = np.linalg.svd(wq.T @ wk, compute_uv=False)[: min(d_h, d_model)]
            fast = compact_qk_singular_values(wq, wk)
            np.testing.assert_allclose(fast, direct, atol=1e-12, rtol=1e-12)

            a_gl = rng.normal(size=(d_h, d_h)) + 3.0 * np.eye(d_h)
            fast_gl = compact_qk_singular_values(a_gl @ wq, np.linalg.inv(a_gl).T @ wk)
            np.testing.assert_allclose(fast_gl, direct, atol=1e-11, rtol=1e-11)

        # Verify hybrid_coupling.analyze_full_attn_extras indexer top SVs use rq @ rk.T
        w_q_full = rng.normal(size=(4, 2))
        w_k = rng.normal(size=(2, 2))
        w_v = rng.normal(size=(2, 2))
        w_o = rng.normal(size=(2, 2))
        extras = analyze_full_attn_extras(
            w_q_full, w_k, w_v, w_o, n_heads=1, n_kv_heads=1, head_dim=2,
            split_gated_q=True, w_index_qk=np.vstack([q, k]),
            indexer_n_heads=1, indexer_kv_heads=1, indexer_head_dim=2,
        )
        np.testing.assert_allclose(extras["indexer"]["head_top8_singular_values"][0], [1.0, 1.0], atol=1e-6)
        self.assertEqual(extras["indexer"]["qk_eff_rank"]["head_eff_rank"], [2.0])

    def test_medium4_ov_spectrum_sign_pure_imaginary_stability_under_gl(self):
        j_mat = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
        w_v = np.eye(2, dtype=np.float64)
        w_o = np.hstack([j_mat, -j_mat])  # (D=2, 2*d_h=4), pure imaginary +-i on both heads

        sig0 = ov_spectrum_sign(w_v, w_o, n_heads=2, n_kv_heads=1)
        self.assertEqual(sig0["eig_balance"], [0.0, 0.0])
        self.assertEqual(sig0["push_pull_groups"], [])
        self.assertEqual(sig0["unresolved_real_heads"], [0, 1])

        a_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
        a_inv = np.linalg.inv(a_mat)
        w_v_g = a_mat @ w_v
        w_o_g = np.hstack([j_mat @ a_inv, (-j_mat) @ a_inv])
        sig1 = ov_spectrum_sign(w_v_g, w_o_g, n_heads=2, n_kv_heads=1)
        self.assertEqual(sig1["eig_balance"], [0.0, 0.0])
        self.assertEqual(sig1["push_pull_groups"], [])
        self.assertEqual(sig1["unresolved_real_heads"], [0, 1])

        # Genuine push-pull (+I, -I) remains detected and resolved
        w_o_real = np.hstack([np.eye(2), -np.eye(2)])
        sig_real = ov_spectrum_sign(w_v, w_o_real, n_heads=2, n_kv_heads=1)
        self.assertEqual(sig_real["eig_balance"], [1.0, -1.0])
        self.assertEqual(sig_real["unresolved_real_heads"], [])
        self.assertEqual(len(sig_real["push_pull_groups"]), 1)

    def test_medium5_gqa_group_balance_aggregates_squared_energy(self):
        # 2 KV groups x 2 heads each, d_h=1, D=2; head OV norms [0, 2] vs [1, 1]
        w_v = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        w_o = np.array([[0.0, 2.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        bal = gqa_group_balance(w_v, w_o, n_heads=4, n_kv_heads=2, bias_ratio_threshold=2.0)
        self.assertEqual(bal["ov_group_mean_frob"], [1.0, 1.0])
        self.assertEqual(bal["ov_group_mean_energy"], [2.0, 1.0])
        self.assertEqual(bal["ov_group_energy_ratio"], 2.0)
        self.assertTrue(bal["wv_norm_bias_risk"])

    def test_medium6_readout_alignment_unrounded_ratio_and_zero_denom_none(self):
        u_let = np.array([[1.0], [0.0]], dtype=np.float64)
        u_ws = np.array([[0.0], [1.0]], dtype=np.float64)
        w_o = np.array([[1.0], [1e-3]], dtype=np.float64)
        res = analyze_readout_alignment(w_o, n_v_heads=1, token_groups_basis={"letters": u_let, "whitespace": u_ws})
        self.assertAlmostEqual(res["contrasts"]["letters_vs_whitespace"]["layer_ratio"], 1e6, places=2)
        self.assertAlmostEqual(res["contrasts"]["letters_vs_whitespace"]["head_ratio"][0], 1e6, places=2)

        # Exact zero whitespace projection on head 0 -> None (undefined), head 1 -> 0.0
        w_o_orth = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        res_orth = analyze_readout_alignment(w_o_orth, n_v_heads=2, token_groups_basis={"letters": u_let, "whitespace": u_ws})
        self.assertIsNone(res_orth["contrasts"]["letters_vs_whitespace"]["head_ratio"][0])
        self.assertEqual(res_orth["contrasts"]["letters_vs_whitespace"]["head_ratio"][1], 0.0)
        self.assertAlmostEqual(res_orth["contrasts"]["letters_vs_whitespace"]["layer_ratio"], 1.0, places=4)

        # Pure letter layer -> layer_ratio is None
        w_o_pure = np.array([[2.0], [0.0]], dtype=np.float64)
        res_pure = analyze_readout_alignment(w_o_pure, n_v_heads=1, token_groups_basis={"letters": u_let, "whitespace": u_ws})
        self.assertIsNone(res_pure["contrasts"]["letters_vs_whitespace"]["layer_ratio"])
        self.assertIsNone(res_pure["contrasts"]["letters_vs_whitespace"]["head_ratio"][0])

    def test_medium7_mlp_invariance_label_scoping(self):
        rng = np.random.default_rng(77)
        d_ff, d_model = 24, 16
        wg = rng.normal(size=(d_ff, d_model))
        wu = rng.normal(size=(d_ff, d_model))
        wd = rng.normal(size=(d_model, d_ff))
        m0 = analyze_mlp_layer(wg, wu, wd, top_k=6)

        self.assertEqual(m0["gauge_invariance"], "exact_P_D_O(D)_on_invariant_scalars")
        self.assertEqual(m0["invariant_fields"], ["nuclear_mass", "trilinear_mass", "trilinear_gini", "top_k_mass_frac"])
        self.assertEqual(m0["coordinate_dependent_fields"], ["raw_imbalance_median", "top_neurons"])

        perm = sample_mlp_permutation(d_ff, rng)
        scales = sample_positive_diag_scales(d_ff, kappa=25.0, rng=rng)
        rot, _ = np.linalg.qr(rng.normal(size=(d_model, d_model)))
        wg1, wu1, wd1 = apply_gated_mlp_permutation(wg, wu, wd, perm)
        wg1, wu1, wd1 = apply_gated_mlp_diag_scale(wg1, wu1, wd1, scales)
        wg1, wu1, wd1 = apply_gated_mlp_residual_rotation(wg1, wu1, wd1, rot)
        m1 = analyze_mlp_layer(wg1, wu1, wd1, top_k=6)

        for field in m0["invariant_fields"]:
            self.assertEqual(m0[field], m1[field], msg=f"Invariant field {field} changed under (P, D, R)")
        self.assertNotEqual(m0["raw_imbalance_median"], m1["raw_imbalance_median"])
        self.assertNotEqual(m0["top_neurons"], m1["top_neurons"])

    def test_high3_and_medium12_hybrid_scan_validation_and_positive_k(self):
        u = np.eye(8, 4, dtype=np.float64)
        w = np.ones((4, 8), dtype=np.float64)
        with self.assertRaises(ValueError):
            subspace_enrichment(u, w, eval_k=0)
        with self.assertRaises(ValueError):
            subspace_enrichment(u, w, eval_k=-3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "ckpt_a"
            model_dir.mkdir()
            for kw in ({"eval_k": 0}, {"top_k": 0}, {"subspace_k": 0}, {"eval_k": -1}):
                with self.assertRaises(ValueError):
                    scan_routing.run_routing_scan(model_dir, **kw)

            meta = {
                "d_model": 64, "num_layers": 4, "linear_layers": [0, 1],
                "linear_num_value_heads": 8, "linear_num_key_heads": 4,
                "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            }

            def _write_and_load(doc: dict, md: Path | None = model_dir) -> dict[int, dict]:
                p = tmp_path / "scan.json"
                p.write_text(json.dumps(doc))
                return scan_routing._load_cached_linear_scan(p, meta, md)

            # Valid scan loads cleanly with no warning for equivalent resolved path
            valid = _make_valid_scan_doc(meta, str(model_dir))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = _write_and_load(valid)
            self.assertEqual(set(loaded), {0, 1})
            self.assertEqual(caught, [])

            # Different model_dir with identical architecture warns but succeeds
            other_dir = tmp_path / "ckpt_b"
            other_dir.mkdir()
            valid_other = _make_valid_scan_doc(meta, str(other_dir))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _write_and_load(valid_other, model_dir)
            self.assertEqual(len(caught), 1)

            # Astra counterexample: row 0 width 64, row 1 foreign width 77 -> rejected
            bad_row1 = _make_valid_scan_doc(meta, str(model_dir))
            bad_row1["linear_layers"][1]["d_model"] = 77
            with self.assertRaises(ValueError):
                _write_and_load(bad_row1)

            # Config dimension mismatch -> rejected
            bad_cfg = _make_valid_scan_doc(meta, str(model_dir))
            bad_cfg["config"]["linear_value_head_dim"] = 16
            with self.assertRaises(ValueError):
                _write_and_load(bad_cfg)

            # Duplicate layer -> rejected
            dup = _make_valid_scan_doc(meta, str(model_dir))
            dup["linear_layers"].append(dict(dup["linear_layers"][0]))
            with self.assertRaises(ValueError):
                _write_and_load(dup)

            # Extra layer -> rejected
            extra = _make_valid_scan_doc(meta, str(model_dir))
            extra_row = dict(extra["linear_layers"][0], layer=2)
            extra["linear_layers"].append(extra_row)
            with self.assertRaises(ValueError):
                _write_and_load(extra)

            # Vector length mismatch on every checked field -> rejected
            for mutator in (
                lambda r: r.__setitem__("head_bus_score", [0.5] * 7),
                lambda r: r.__setitem__("o_frob", [1.0] * 9),
                lambda r: r.__setitem__("ov_frob", [1.0] * 7),
                lambda r: r["decay"].__setitem__("survival_6tok", [0.8] * 7),
                lambda r: r["decay"].__setitem__("half_life_tokens", [10.0] * 7),
                lambda r: r["conv1d"].__setitem__("v_history_energy_frac", [0.5] * 7),
            ):
                bad_vec = _make_valid_scan_doc(meta, str(model_dir))
                mutator(bad_vec["linear_layers"][1])
                with self.assertRaises(ValueError):
                    _write_and_load(bad_vec)


if __name__ == "__main__":
    unittest.main()
