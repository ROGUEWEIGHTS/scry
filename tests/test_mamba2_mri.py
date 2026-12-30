# Depends on: __future__, unittest, numpy, scry.{forensics_cli,kingdom_zoo,mamba2_mri,relu2_gauge_orbit}.
# Provides: Pure-CPU FP64 gauge-invariance and layout-discovery tests for `scry.mamba2_mri` and `nemotron_h` support.
"""Unit tests certifying O(D) x GL(N) x P_head invariance for Mamba-2 & ReLU^2 MoE MRI."""

from __future__ import annotations

import unittest

import numpy as np

from scry.forensics_cli import _diff_keys, discover_probe_layout
from scry.kingdom_zoo import discover_attention_blocks
from scry.mamba2_mri import analyze_mamba2_ssm_layer, analyze_relu2_moe_layer
from scry.relu2_gauge_orbit import apply_relu2_gauge_np


def _rand_orth(rng: np.random.Generator, n: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return q


class TestMamba2Mri(unittest.TestCase):
    def test_mamba2_invariant_under_od_gln_and_head_perm(self) -> None:
        rng = np.random.default_rng(7)
        d_model, n_heads, head_dim, n_groups, ssm_n, k_conv = 24, 4, 4, 2, 6, 4
        d_inner = n_heads * head_dim
        g_dim = n_groups * ssm_n
        w_in = rng.standard_normal((2 * d_inner + 2 * g_dim + n_heads, d_model))
        w_out = rng.standard_normal((d_model, d_inner))
        a_log = rng.uniform(-2.0, 1.0, size=(n_heads,))
        d_skip = rng.uniform(-0.5, 1.5, size=(n_heads,))
        dt_bias = rng.uniform(-3.0, 1.0, size=(n_heads,))
        conv = rng.standard_normal((d_inner + 2 * g_dim, 1, k_conv))
        mn = rng.uniform(0.5, 1.5, size=(d_inner,))
        u_base = _rand_orth(rng, d_model)[:, :6]

        ref = analyze_mamba2_ssm_layer(
            w_in, w_out, a_log, d_skip, dt_bias, conv,
            mixer_norm=mn, n_heads=n_heads, head_dim=head_dim,
            n_groups=n_groups, ssm_state_size=ssm_n, bases={"U": u_base},
        )

        # Simultaneous O(D) residual rotation + GL(N) state-space transform (B->PB, C->P^-T C) + head permutation
        q_orth = _rand_orth(rng, d_model)
        perm_h = rng.permutation(n_heads)
        idx_h = np.concatenate([np.arange(h * head_dim, (h + 1) * head_dim) for h in perm_h])

        wz = w_in[:d_inner][idx_h] @ q_orth.T
        wx = w_in[d_inner : 2 * d_inner][idx_h] @ q_orth.T
        wb = w_in[2 * d_inner : 2 * d_inner + g_dim].copy() @ q_orth.T
        wc = w_in[2 * d_inner + g_dim : 2 * d_inner + 2 * g_dim].copy() @ q_orth.T
        for g in range(n_groups):
            s, e = g * ssm_n, (g + 1) * ssm_n
            p_gl = np.eye(ssm_n) + 0.25 * rng.standard_normal((ssm_n, ssm_n))
            wb[s:e] = p_gl @ wb[s:e]
            wc[s:e] = np.linalg.inv(p_gl).T @ wc[s:e]
        wdt = w_in[2 * d_inner + 2 * g_dim :][perm_h] @ q_orth.T
        w_in_t = np.vstack([wz, wx, wb, wc, wdt])
        w_out_t = q_orth @ w_out[:, idx_h]
        conv_t = conv.copy()
        conv_t[:d_inner] = conv[:d_inner][idx_h]

        got = analyze_mamba2_ssm_layer(
            w_in_t, w_out_t, a_log[perm_h], d_skip[perm_h], dt_bias[perm_h], conv_t,
            mixer_norm=mn[idx_h], n_heads=n_heads, head_dim=head_dim,
            n_groups=n_groups, ssm_state_size=ssm_n, bases={"U": q_orth @ u_base},
        )

        self.assertEqual(ref["timescales"], got["timescales"])
        self.assertEqual(ref["skip_D"], got["skip_D"])
        for k in ("sym_mean", "sym_max", "tr_norm_mean", "erank_mean"):
            self.assertAlmostEqual(ref["cb_operator"][k], got["cb_operator"][k], places=4)
        for k in ("fro_mean", "tr_norm_mean", "erank_mean", "skip_tr_norm_mean", "zx_cos_mean"):
            self.assertAlmostEqual(ref["ox_operator"][k], got["ox_operator"][k], places=4)
        for k in ("z", "x", "dt", "out"):
            self.assertAlmostEqual(ref["base_enrichment"]["U"][k], got["base_enrichment"]["U"][k], places=4)

    def test_relu2_moe_invariant_under_od_perm_and_cubic_gauge(self) -> None:
        rng = np.random.default_rng(11)
        d_model, n_e, d_ff = 24, 16, 32
        rw = rng.standard_normal((n_e, d_model))
        rb = rng.standard_normal((n_e,))
        wu = rng.standard_normal((d_ff, d_model))
        wd = rng.standard_normal((d_model, d_ff))
        u_base = _rand_orth(rng, d_model)[:, :6]

        ref = analyze_relu2_moe_layer(
            rw, router_bias=rb, shared_up=wu, shared_down=wd,
            sample_experts=[(wu, wd)], bases={"U": u_base},
        )

        q_orth = _rand_orth(rng, d_model)
        perm_n = rng.permutation(d_ff)
        scales = rng.uniform(0.3, 3.0, size=(d_ff,))
        g_pair = apply_relu2_gauge_np(wu, wd, scales)
        wu_t = g_pair["wu"][perm_n] @ q_orth.T
        wd_t = q_orth @ g_pair["wd"][:, perm_n]
        perm_e = rng.permutation(n_e)

        got = analyze_relu2_moe_layer(
            rw[perm_e] @ q_orth.T, router_bias=rb[perm_e],
            shared_up=wu_t, shared_down=wd_t,
            sample_experts=[(wu_t, wd_t)], bases={"U": q_orth @ u_base},
        )

        self.assertAlmostEqual(ref["router"]["erank"], got["router"]["erank"], places=2)
        self.assertAlmostEqual(ref["router"]["pairwise_abs_cos_mean"], got["router"]["pairwise_abs_cos_mean"], places=5)
        self.assertAlmostEqual(ref["router"]["base_enrichment"]["U"], got["router"]["base_enrichment"]["U"], places=4)
        for k in ("inv_energy_gini", "inv_energy_mean", "ud_cos_mean", "ud_cos_weighted", "frac_inhibitory_ud"):
            self.assertAlmostEqual(ref["shared_expert"][k], got["shared_expert"][k], places=4)
        self.assertAlmostEqual(
            ref["shared_expert"]["base_enrichment"]["U"]["up"],
            got["shared_expert"]["base_enrichment"]["U"]["up"],
            places=4,
        )
        self.assertAlmostEqual(
            ref["shared_expert"]["base_enrichment"]["U"]["down"],
            got["shared_expert"]["base_enrichment"]["U"]["down"],
            places=4,
        )

    def test_nemotron_h_layout_and_kingdom_discovery(self) -> None:
        wmap = {
            "backbone.embeddings.weight": "s0",
            "backbone.norm_f.weight": "s1",
            "lm_head.weight": "s1",
            "backbone.layers.0.mixer.in_proj.weight": "s0",
            "backbone.layers.0.mixer.out_proj.weight": "s0",
            "backbone.layers.1.mixer.gate.weight": "s0",
            "backbone.layers.1.mixer.shared_experts.down_proj.weight": "s0",
            "backbone.layers.5.mixer.q_proj.weight": "s0",
            "backbone.layers.5.mixer.k_proj.weight": "s0",
            "backbone.layers.5.mixer.v_proj.weight": "s0",
            "backbone.layers.5.mixer.o_proj.weight": "s0",
            "backbone.layers.12.mixer.q_proj.weight": "s0",
            "backbone.layers.12.mixer.k_proj.weight": "s0",
            "backbone.layers.12.mixer.v_proj.weight": "s0",
            "backbone.layers.12.mixer.o_proj.weight": "s0",
            "backbone.layers.42.mixer.q_proj.weight": "s1",
            "backbone.layers.42.mixer.k_proj.weight": "s1",
            "backbone.layers.42.mixer.v_proj.weight": "s1",
            "backbone.layers.42.mixer.o_proj.weight": "s1",
            "backbone.layers.50.mixer.out_proj.weight": "s1",
            "backbone.layers.51.mixer.shared_experts.down_proj.weight": "s1",
            "backbone.layers.51.mixer.gate.weight": "s1",
        }
        cfg = {"num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128}
        lay = discover_probe_layout(wmap, cfg)
        self.assertEqual(lay["prefix"], "backbone.layers.")
        self.assertEqual(lay["attn_sub"], "mixer")
        self.assertEqual(lay["fa_picks"], [5, 12, 42])
        self.assertEqual(lay["lin_picks"], [0, 50])
        attn_ks, mlp_ks, lin_ks = _diff_keys(lay, wmap)
        self.assertEqual(len(attn_ks), 3)
        self.assertGreaterEqual(len(mlp_ks), 2)
        self.assertEqual(len(lin_ks), 2)
        groups = discover_attention_blocks(wmap)
        self.assertIn("nemotron_h", groups)
        self.assertEqual([r["layer"] for r in groups["nemotron_h"]], [5, 12, 42])


if __name__ == "__main__":
    unittest.main()
