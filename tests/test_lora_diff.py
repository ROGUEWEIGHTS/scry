# Depends on: unittest, math, pathlib, sys, numpy, lora_diff.py, norm_fold.py, swiglu_tensor.py.
# Provides: fast pure-CPU unit tests verifying virtual-LoRA FP64 math matches materialized W + scale*B@A to < 1e-12.
"""Unit tests for pure-FP64 virtual-LoRA checkpoint diff geometry."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np


from scry.lora_diff import (  # noqa: E402
    adjudicate_metrics, binary_auroc, diff_attn_layer, diff_mlp_states,
    lora_delta_factors, lowrank_norms, pearson_r, prepare_attn_base,
    prepare_mlp_base, spearman_rho, subtract_factors, virtual_mlp_state,
    within_group_correlations,
)
from scry.norm_fold import mlp_gauge_scores  # noqa: E402
from scry.swiglu_tensor import _mode_marginal, project_swiglu_core  # noqa: E402


def _make_lora(rng, out_dim: int, in_dim: int, rank: int, scale: float, mag: float = 0.05):
    a = rng.standard_normal((in_dim, rank)) * mag
    b = rng.standard_normal((rank, out_dim)) * mag
    return a, b, scale * (b.T @ a.T)


def _materialized_mlp_ref(wg0, wu0, wd0, wg1, wu1, wd1, core_rank: int, top_k: int = 32):
    dg, du, dd = wg1 - wg0, wu1 - wu0, wd1 - wd0
    frob = math.sqrt(float(np.sum(dg * dg) + np.sum(du * du) + np.sum(dd * dd)))
    ref_tot = math.sqrt(float(np.sum(wg0 * wg0) + np.sum(wu0 * wu0) + np.sum(wd0 * wd0)))
    spec = max(float(np.linalg.svd(m, compute_uv=False)[0]) for m in (dg, du, dd))
    g0, g1 = mlp_gauge_scores(wg0, wu0, wd0), mlp_gauge_scores(wg1, wu1, wd1)
    n, k = g0.size, min(top_k, g0.size)
    o0, o1 = np.argsort(-g0, kind="stable"), np.argsort(-g1, kind="stable")
    idx = 2.0 * np.arange(n, dtype=np.float64) + 1.0
    gini0 = 1.0 - float(np.dot(idx, g0[o0] / g0.sum())) / n
    gini1 = 1.0 - float(np.dot(idx, g1[o1] / g1.sum())) / n
    s0, s1 = set(o0[:k].tolist()), set(o1[:k].tolist())
    p0, p1 = project_swiglu_core(wg0, wu0, wd0, core_rank=core_rank), project_swiglu_core(wg1, wu1, wd1, core_rank=core_rank)
    if0 = float(2.0 ** (sum(_mode_marginal(p0["core"] / p0["core_frob"], m)[2] for m in range(3)) / 3.0))
    if1 = float(2.0 ** (sum(_mode_marginal(p1["core"] / p1["core_frob"], m)[2] for m in range(3)) / 3.0))
    return {
        "frob_delta_mlp": frob, "rel_frob_delta_mlp": frob / ref_tot, "spectral_delta_mlp": spec,
        "delta_mlp_gauge_l1": float(np.sum(np.abs(g1 - g0))),
        "delta_mlp_gauge_l1_rel": float(np.sum(np.abs(g1 - g0)) / np.sum(g0)),
        "delta_mlp_gauge_gini": gini1 - gini0,
        "delta_mlp_gauge_top64_jaccard": 1.0 - len(s0 & s1) / len(s0 | s1),
        "delta_initial_f_theta": if1 - if0,
        "delta_core_frob_rel": (p1["core_frob"] - p0["core_frob"]) / p0["core_frob"],
    }


class TestLoraDiff(unittest.TestCase):
    def test_lora_factor_layouts_and_norms(self):
        rng = np.random.default_rng(1)
        a_mlx, b_mlx, d_ref = _make_lora(rng, 40, 24, 6, scale=16.0)
        l_m, r_m = lora_delta_factors(a_mlx, b_mlx, scale=16.0, layout="mlx")
        l_b, r_b = lora_delta_factors(a_mlx.T, b_mlx.T, scale=16.0, layout="ba")
        self.assertLess(np.max(np.abs(l_m @ r_m.T - d_ref)), 1e-13)
        self.assertLess(np.max(np.abs(l_b @ r_b.T - d_ref)), 1e-13)
        frob, spec = lowrank_norms(l_m, r_m)
        self.assertLess(abs(frob - float(np.linalg.norm(d_ref))), 1e-13)
        self.assertLess(abs(spec - float(np.linalg.svd(d_ref, compute_uv=False)[0])), 1e-13)
        a2, b2, d2 = _make_lora(rng, 40, 24, 6, scale=16.0)
        ld, rd = subtract_factors(*lora_delta_factors(a2, b2, scale=16.0), l_m, r_m)
        self.assertLess(np.max(np.abs(ld @ rd.T - (d2 - d_ref))), 1e-13)

    def test_virtual_mlp_matches_materialized_to_1e12(self):
        rng = np.random.default_rng(7)
        d_model, d_ff, rank, core_r, scale = 48, 128, 6, 12, 16.0
        wg, wu, wd = rng.standard_normal((d_ff, d_model)), rng.standard_normal((d_ff, d_model)), rng.standard_normal((d_model, d_ff))
        s1_f, fn_f, s1_d, fn_d = {}, {}, {}, {}
        for p, (od, idim) in (("gate_proj", (d_ff, d_model)), ("up_proj", (d_ff, d_model)), ("down_proj", (d_model, d_ff))):
            a1, b1, d1 = _make_lora(rng, od, idim, rank, scale, mag=0.02)
            a2, b2, d2 = _make_lora(rng, od, idim, rank, scale, mag=0.025)
            s1_f[p], fn_f[p] = lora_delta_factors(a1, b1, scale=scale), lora_delta_factors(a2, b2, scale=scale)
            s1_d[p], fn_d[p] = d1, d2
        base = prepare_mlp_base(wg, wu, wd, core_rank=core_r, top_k=32, sdw_max_iter=0)
        st_s1, st_fn = virtual_mlp_state(base, s1_f), virtual_mlp_state(base, fn_f)
        s2_f = {p: subtract_factors(*fn_f[p], *s1_f[p]) for p in s1_f}
        wg1, wu1, wd1 = wg + s1_d["gate_proj"], wu + s1_d["up_proj"], wd + s1_d["down_proj"]
        wg2, wu2, wd2 = wg + fn_d["gate_proj"], wu + fn_d["up_proj"], wd + fn_d["down_proj"]
        for got, ref in (
            (diff_mlp_states(base["state"], st_s1, s1_f), _materialized_mlp_ref(wg, wu, wd, wg1, wu1, wd1, core_r)),
            (diff_mlp_states(base["state"], st_fn, fn_f), _materialized_mlp_ref(wg, wu, wd, wg2, wu2, wd2, core_r)),
            (diff_mlp_states(st_s1, st_fn, s2_f), _materialized_mlp_ref(wg1, wu1, wd1, wg2, wu2, wd2, core_r)),
        ):
            for k, v_ref in ref.items():
                self.assertLess(abs(got[k] - v_ref), 1e-12, msg=f"Mismatch on {k}: {got[k]} vs {v_ref}")

    def test_virtual_krylov_path_matches_dense_to_1e12(self):
        rng = np.random.default_rng(19)
        d_model, d_ff, rank, core_r, scale = 300, 520, 4, 12, 16.0
        u_sp = np.linalg.qr(rng.standard_normal((d_model, 20)))[0]
        sp = np.linspace(4.0, 1.5, 20)
        wg = rng.standard_normal((d_ff, d_model)) * 0.2 + (rng.standard_normal((d_ff, 20)) * sp) @ u_sp.T
        wu = rng.standard_normal((d_ff, d_model)) * 0.2 + (rng.standard_normal((d_ff, 20)) * sp) @ u_sp.T
        wd = rng.standard_normal((d_model, d_ff)) * 0.2 + u_sp @ (sp[:, None] * rng.standard_normal((20, d_ff)))
        facs, deltas = {}, {}
        for p, (od, idim) in (("gate_proj", (d_ff, d_model)), ("up_proj", (d_ff, d_model)), ("down_proj", (d_model, d_ff))):
            a, b, d = _make_lora(rng, od, idim, rank, scale, mag=0.01)
            facs[p], deltas[p] = lora_delta_factors(a, b, scale=scale), d
        base = prepare_mlp_base(wg, wu, wd, core_rank=core_r, top_k=32, sdw_max_iter=0)
        from unittest.mock import patch
        import scry.lora_diff as ld_mod
        with patch.object(ld_mod, "_top_right_eigh", wraps=ld_mod._top_right_eigh) as spy_eigh:
            got = diff_mlp_states(base["state"], virtual_mlp_state(base, facs), facs)
            self.assertEqual(spy_eigh.call_count, 0, "Krylov path unexpectedly fell back to dense _top_right_eigh")
        ref = _materialized_mlp_ref(wg, wu, wd, wg + deltas["gate_proj"], wu + deltas["up_proj"], wd + deltas["down_proj"], core_r)
        for k in ("frob_delta_mlp", "delta_mlp_gauge_l1", "delta_initial_f_theta", "delta_core_frob_rel"):
            tol = 1e-11 * max(1.0, abs(ref[k]))
            self.assertLess(abs(got[k] - ref[k]), tol, msg=f"Krylov mismatch on {k}: {got[k]} vs {ref[k]}")

    def test_trilinear_coherence_separates_aligned_vs_disjoint_equal_frob(self):
        rng = np.random.default_rng(42)
        d_model, d_ff = 32, 96
        base = prepare_mlp_base(rng.standard_normal((d_ff, d_model)), rng.standard_normal((d_ff, d_model)),
                                rng.standard_normal((d_model, d_ff)), core_rank=8, top_k=16, sdw_max_iter=0)
        r_g, r_u, l_d = (np.linalg.qr(rng.standard_normal((d_model, 2)))[0] for _ in range(3))
        m_a = np.zeros((d_ff, 2)); m_a[:8] = rng.standard_normal((8, 2)) * 0.4
        m_b = np.zeros((d_ff, 2)); m_b[16:24] = m_a[:8]
        m_c = np.zeros((d_ff, 2)); m_c[32:40] = m_a[:8]
        coh = {"gate_proj": (m_a, r_g), "up_proj": (m_a, r_u), "down_proj": (l_d, m_a)}
        inc = {"gate_proj": (m_a, r_g), "up_proj": (m_b, r_u), "down_proj": (l_d, m_c)}
        d_coh = diff_mlp_states(base["state"], virtual_mlp_state(base, coh), coh)
        d_inc = diff_mlp_states(base["state"], virtual_mlp_state(base, inc), inc)
        self.assertAlmostEqual(d_coh["frob_delta_mlp"], d_inc["frob_delta_mlp"], places=12)
        self.assertAlmostEqual(d_coh["delta_tri_neuron_align"], 1.0, places=12)
        self.assertAlmostEqual(d_inc["delta_tri_neuron_align"], 0.0, places=12)
        self.assertGreater(d_coh["delta_tri_pure"], 1e-3)
        self.assertAlmostEqual(d_inc["delta_tri_pure"], 0.0, places=12)

    def test_cancellation_fallback_and_norm_folding(self):
        rng = np.random.default_rng(99)
        d_model, d_ff = 24, 64
        wg, wu, wd = rng.standard_normal((d_ff, d_model)), rng.standard_normal((d_ff, d_model)), rng.standard_normal((d_model, d_ff))
        pnorm = np.abs(rng.standard_normal(d_model)) + 0.5
        l_g = np.zeros((d_ff, 1)); l_g[0, 0] = -1.0; r_g = wg[0:1].T.copy()
        a_d, b_d, d_d = _make_lora(rng, d_model, d_ff, 2, scale=4.0, mag=0.05)
        facs = {"gate_proj": (l_g, r_g), "up_proj": (np.zeros((d_ff, 1)), np.zeros((d_model, 1))),
                "down_proj": lora_delta_factors(a_d, b_d, scale=4.0)}
        base = prepare_mlp_base(wg, wu, wd, post_norm=pnorm, core_rank=8, top_k=16, sdw_max_iter=0)
        st = virtual_mlp_state(base, facs)
        self.assertLess(st["gauge"][0], 1e-14)
        g_ref = mlp_gauge_scores(wg + l_g @ r_g.T, wu, pnorm[:, None] * (wd + d_d))
        self.assertLess(np.max(np.abs(st["gauge"] - g_ref)), 1e-12)

    def test_factored_ov_qk_matches_materialized_to_1e12(self):
        rng = np.random.default_rng(11)
        h_cnt, g_cnt, d_h, d_model, rank, scale = 8, 4, 10, 40, 4, 16.0
        wq, wk = rng.standard_normal((h_cnt * d_h, d_model)), rng.standard_normal((g_cnt * d_h, d_model))
        wv, wo = rng.standard_normal((g_cnt * d_h, d_model)), rng.standard_normal((d_model, h_cnt * d_h))
        s1_f, fn_f, s1_d, fn_d = {}, {}, {}, {}
        for p, mat in (("q_proj", wq), ("k_proj", wk), ("v_proj", wv), ("o_proj", wo)):
            a1, b1, d1 = _make_lora(rng, *mat.shape, rank, scale, mag=0.02)
            a2, b2, d2 = _make_lora(rng, *mat.shape, rank, scale, mag=0.025)
            s1_f[p], fn_f[p] = lora_delta_factors(a1, b1, scale=scale), lora_delta_factors(a2, b2, scale=scale)
            s1_d[p], fn_d[p] = d1, d2
        base = prepare_attn_base(wq, wk, wv, wo, n_heads=h_cnt, n_kv_heads=g_cnt)
        s2_f = {p: subtract_factors(*fn_f[p], *s1_f[p]) for p in s1_f}
        got_s1, got_s2 = diff_attn_layer(base, s1_f), diff_attn_layer(base, s2_f, ref_factors=s1_f)

        def dense_diff(q0, k0, v0, o0, q1, k1, v1, o1):
            gs = h_cnt // g_cnt
            ov_f, ov_s, qk_f, qk_s = [], [], [], []
            for h in range(h_cnt):
                hs, he, gs0, ge0 = h * d_h, (h + 1) * d_h, (h // gs) * d_h, (h // gs + 1) * d_h
                dov = o1[:, hs:he] @ v1[gs0:ge0] - o0[:, hs:he] @ v0[gs0:ge0]
                dqk = q1[hs:he].T @ k1[gs0:ge0] - q0[hs:he].T @ k0[gs0:ge0]
                ov_f.append(float(np.linalg.norm(dov))); ov_s.append(float(np.linalg.svd(dov, compute_uv=False)[0]))
                qk_f.append(float(np.linalg.norm(dqk))); qk_s.append(float(np.linalg.svd(dqk, compute_uv=False)[0]))
            return math.sqrt(sum(x * x for x in ov_f)), max(ov_s), math.sqrt(sum(x * x for x in qk_f)), max(qk_s)

        q1, k1, v1, o1 = wq + s1_d["q_proj"], wk + s1_d["k_proj"], wv + s1_d["v_proj"], wo + s1_d["o_proj"]
        q2, k2, v2, o2 = wq + fn_d["q_proj"], wk + fn_d["k_proj"], wv + fn_d["v_proj"], wo + fn_d["o_proj"]
        for got, ref in ((got_s1, dense_diff(wq, wk, wv, wo, q1, k1, v1, o1)),
                         (got_s2, dense_diff(q1, k1, v1, o1, q2, k2, v2, o2))):
            for key, val in zip(("ov_frob_shift", "ov_spectral_shift", "qk_frob_shift", "qk_spectral_shift"), ref):
                self.assertLess(abs(got[key] - val), 1e-12)

    def test_correlations_within_group_and_auroc(self):
        rows = [
            {"arm": "A", "target": 1.0, "frob_delta_mlp": 0.0, "geo": 1.0},
            {"arm": "A", "target": 2.0, "frob_delta_mlp": 0.0, "geo": 2.0},
            {"arm": "A", "target": 3.0, "frob_delta_mlp": 0.0, "geo": 3.0},
            {"arm": "B", "target": 10.0, "frob_delta_mlp": 10.0, "geo": 1.0},
            {"arm": "B", "target": 11.0, "frob_delta_mlp": 10.0, "geo": 2.0},
            {"arm": "B", "target": 12.0, "frob_delta_mlp": 10.0, "geo": 3.0},
        ]
        wg = within_group_correlations([r["frob_delta_mlp"] for r in rows], [r["target"] for r in rows], [r["arm"] for r in rows])
        self.assertIsNone(wg["within_spearman"])
        adj = adjudicate_metrics(rows, ["frob_delta_mlp", "geo"], "target", baselines=("frob_delta_mlp",))
        self.assertEqual(adj["ranking"][0]["metric"], "geo")
        self.assertAlmostEqual(adj["ranking"][0]["within_spearman"], 1.0, places=12)
        self.assertTrue(adj["ranking"][0]["beats_frob_within"])
        self.assertAlmostEqual(binary_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0, places=12)
        self.assertAlmostEqual(pearson_r([1, 2, 3], [2, 4, 6]), 1.0, places=12)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [1, 4, 9, 16]), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
