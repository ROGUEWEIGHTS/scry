# Depends on: unittest, pathlib, sys, numpy, act_condition.py, act_condition_attn.py.
# Provides: fast pure-CPU invariance, planted anisotropic brake counterexample, head selection, and cluster coherence unit tests.
"""Pure-CPU unit tests for manifold-conditioned attention OV/QK invariants."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


from scry.act_condition import cov_sqrt_factor  # noqa: E402
from scry.act_condition_attn import (  # noqa: E402
    cluster_coherence_stats,
    conditioned_head_scores,
    conditioned_ov_spectrum_sign,
    select_balanced_sign_heads,
    spearman_corr,
)


class TestActConditionAttn(unittest.TestCase):
    def test_orthogonal_residual_and_gl_value_gauge_invariance(self) -> None:
        rng = np.random.default_rng(17)
        d_model, n_heads, n_kv, d_h = 32, 8, 2, 6
        wq = rng.standard_normal((n_heads * d_h, d_model)) / np.sqrt(d_model)
        wk = rng.standard_normal((n_kv * d_h, d_model)) / np.sqrt(d_model)
        wv = rng.standard_normal((n_kv * d_h, d_model)) / np.sqrt(d_model)
        wo = rng.standard_normal((d_model, n_heads * d_h)) / np.sqrt(d_model)
        xs = rng.standard_normal((96, d_model)) * np.linspace(0.2, 3.0, d_model)[None, :]
        sx = cov_sqrt_factor((xs.T @ xs) / len(xs), rank=16)

        # Random orthogonal residual rotation Q in O(D), right orthogonal R in O(r), and GL(d_h) value gauge A_g.
        q_rot, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
        r_rot, _ = np.linalg.qr(rng.standard_normal((sx.shape[1], sx.shape[1])))
        gs = n_heads // n_kv
        wv_g = wv.reshape(n_kv, d_h, d_model).copy()
        wo_h = wo.reshape(d_model, n_heads, d_h).transpose(1, 0, 2).copy()
        for g in range(n_kv):
            a_g = rng.standard_normal((d_h, d_h)) + 2.5 * np.eye(d_h)
            a_inv = np.linalg.inv(a_g)
            wv_g[g] = a_g @ wv_g[g]
            for h in range(g * gs, (g + 1) * gs):
                wo_h[h] = wo_h[h] @ a_inv

        wq2 = wq @ q_rot.T
        wk2 = wk @ q_rot.T
        wv2 = wv_g.reshape(n_kv * d_h, d_model) @ q_rot.T
        wo2 = q_rot @ wo_h.transpose(1, 0, 2).reshape(d_model, n_heads * d_h)
        sx2 = q_rot @ sx @ r_rot

        s1 = conditioned_ov_spectrum_sign(wv, wo, sx, n_heads=n_heads, n_kv_heads=n_kv)
        s2 = conditioned_ov_spectrum_sign(wv2, wo2, sx2, n_heads=n_heads, n_kv_heads=n_kv)
        for key in (
            "cov_trace_norm", "cov_trace_cos", "cov_eig_balance", "cov_spectral_strength",
            "manifold_trace_norm", "manifold_eig_balance", "manifold_spectral_strength",
            "whitened_trace_norm", "whitened_eig_balance",
        ):
            np.testing.assert_allclose(s1[key], s2[key], rtol=1e-10, atol=1e-10)
        self.assertEqual(s1["cond_sign"], s2["cond_sign"])
        self.assertEqual(s1["static_sign"], s2["static_sign"])

        # For conditioned_head_scores, pure residual rotation Q keeps ALL fields invariant;
        # simultaneous O(D) x GL(d_h) keeps OV/QK/unit-retention fields exact while static_o_* / *_unit_ov_frob stay O(D)-only.
        wo_q = q_rot @ wo
        wv_q = wv @ q_rot.T
        act_rms = rng.uniform(0.1, 1.5, size=n_heads)
        h1 = conditioned_head_scores(wq, wk, wv, wo, sx, act_head_rms=act_rms, n_heads=n_heads, n_kv_heads=n_kv)
        h2 = conditioned_head_scores(wq2, wk2, wv_q, wo_q, sx2, act_head_rms=act_rms, n_heads=n_heads, n_kv_heads=n_kv)
        for key in (
            "cond_ov_frob", "cond_unit_ov_frob", "cond_ov_spec_conc", "cond_ov_eff_rank",
            "cond_unit_ov_ret", "cond_qk_frob", "cond_qk_spec_conc", "cond_qk_eff_rank",
            "cond_ov_qk_joint", "static_ov_frob", "static_unit_ov_frob", "static_ov_spec_conc",
            "static_ov_eff_rank", "static_unit_ov_ret", "static_o_frob", "static_o_ret", "static_qk_eff_rank",
        ):
            np.testing.assert_allclose(h1[key], h2[key], rtol=1e-10, atol=1e-10)
        h_gl = conditioned_head_scores(wq2, wk2, wv2, wo2, sx2, act_head_rms=act_rms, n_heads=n_heads, n_kv_heads=n_kv)
        for key in (
            "cond_ov_frob", "cond_ov_spec_conc", "cond_ov_eff_rank", "cond_unit_ov_ret",
            "cond_qk_frob", "cond_qk_spec_conc", "cond_qk_eff_rank", "cond_ov_qk_joint",
            "static_ov_frob", "static_ov_spec_conc", "static_ov_eff_rank", "static_unit_ov_ret", "static_qk_eff_rank",
        ):
            np.testing.assert_allclose(h1[key], h_gl[key], rtol=1e-10, atol=1e-10)

    def test_planted_anisotropic_brake_counterexample(self) -> None:
        """OV = -I on 8D active manifold (true brake), +2*I on orthogonal 24D dead subspace."""
        rng = np.random.default_rng(42)
        d_active, d_dead = 8, 24
        d_model = d_active + d_dead
        q_basis, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
        u_act = q_basis[:, :d_active]
        u_dead = q_basis[:, d_active:]

        # Construct W_O W_V = -u_act u_act^T + 2 u_dead u_dead^T via full-rank single head (d_h = 32).
        diag_ov = np.concatenate([np.full(d_active, -1.0), np.full(d_dead, 2.0)])
        w_v = q_basis.T  # (32, 32)
        w_o = q_basis * diag_ov[None, :]  # (32, 32)

        # Case A: exact 8D active manifold cov_sqrt with varying positive scales.
        scales = np.linspace(1.0, 2.5, d_active)
        sx_exact = u_act * scales[None, :]
        res = conditioned_ov_spectrum_sign(w_v, w_o, sx_exact, n_heads=1, n_kv_heads=1)
        # Static isotropic ov_spectrum_sign is fooled by the +2I dead subspace -> falsely predicts +copy!
        self.assertGreater(res["static"]["eig_balance"][0], 0.70)
        self.assertEqual(res["static_sign"], [1])
        # Conditioned operators cleanly recover -brake (-1.0) and flag the disagreement!
        self.assertAlmostEqual(res["cov_eig_balance"][0], -1.0, places=10)
        self.assertAlmostEqual(res["manifold_eig_balance"][0], -1.0, places=10)
        self.assertAlmostEqual(res["cov_trace_cos"][0], -1.0, places=10)
        self.assertEqual(res["cond_sign"], [-1])
        self.assertEqual(res["manifold_sign"], [-1])
        self.assertEqual(res["disagreement_heads"], [0])

        # Case B: realistic steep power-law covariance (tiny 1e-2 std on 24D near-dead subspace).
        sx_noisy = np.hstack([u_act * scales[None, :], u_dead * 1e-2])
        res_noisy = conditioned_ov_spectrum_sign(w_v, w_o, sx_noisy, n_heads=1, n_kv_heads=1)
        self.assertLess(res_noisy["cov_eig_balance"][0], -0.99)
        self.assertLess(res_noisy["cov_trace_cos"][0], -0.99)
        self.assertEqual(res_noisy["cond_sign"], [-1])

    def test_spearman_and_selector_prioritizes_disagreements(self) -> None:
        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=10)
        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=10)
        self.assertIsNone(spearman_corr([1, 1, 1], [1, 2, 3]))

        # Build 4 synthetic layers with 8 heads each, including 4 disagreement heads.
        records = []
        for l_idx in range(4):
            cond_s = [1, 1, 1, 1, -1, -1, -1, -1]
            stat_s = [-1, 1, 1, 1, 1, -1, -1, -1]  # h=0 and h=4 disagree in every layer
            records.append({
                "layer": l_idx,
                "sign": {
                    "cond_sign": cond_s,
                    "static_sign": stat_s,
                    "manifold_sign": cond_s,
                    "cov_eig_balance": [0.8 * s for s in cond_s],
                    "manifold_eig_balance": [0.7 * s for s in cond_s],
                    "cov_trace_cos": [0.5 * s for s in cond_s],
                    "static": {"eig_balance": [0.6 * s for s in stat_s]},
                },
                "scores": {
                    "n_heads": 8,
                    "cond_ov_frob": [1.0 + 0.1 * h for h in range(8)],
                    "cond_unit_ov_frob": [0.5] * 8,
                    "cond_ov_qk_joint": [0.8] * 8,
                    "static_ov_frob": [1.2] * 8,
                    "static_unit_ov_frob": [0.4] * 8,
                    "static_o_frob": [1.1] * 8,
                    "act_head_rms": [0.3 + 0.05 * h for h in range(8)],
                },
            })
        chosen = select_balanced_sign_heads(records, n_total=16, max_per_layer=4)
        self.assertEqual(len(chosen), 16)
        self.assertEqual(sum(1 for c in chosen if c["cond_sign"] > 0), 8)
        self.assertEqual(sum(1 for c in chosen if c["cond_sign"] < 0), 8)
        # All 8 disagreement heads across the 4 layers must be included!
        self.assertEqual(sum(1 for c in chosen if c["disagree"]), 8)

    def test_cluster_coherence_stats(self) -> None:
        rng = np.random.default_rng(7)
        c0 = [np.array([1.0, 0.0, 0.0, 0.0, 0.0]) + 0.05 * rng.standard_normal(5) for _ in range(5)]
        c1 = [np.array([0.0, 1.0, 0.0, 0.0, 0.0]) + 0.05 * rng.standard_normal(5) for _ in range(5)]
        c2 = [np.array([0.0, 0.0, 1.0, 0.0, 0.0]) + 0.05 * rng.standard_normal(5) for _ in range(5)]
        ctrl = [rng.standard_normal(5) for _ in range(15)]
        st = cluster_coherence_stats({"c0": c0, "c1": c1, "c2": c2}, ctrl, n_perm=500, seed=11)
        self.assertGreater(st["within_cluster_cos_mean"], 0.95)
        self.assertGreater(st["within_minus_out"], 0.70)
        self.assertLess(st["perm_p_value"], 0.01)


if __name__ == "__main__":
    unittest.main()
