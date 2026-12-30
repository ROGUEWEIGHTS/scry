# Depends on: __future__, unittest, numpy, scry.cartridge_mri, scry.mlp_gauge.
# Provides: Pure-CPU FP64 unit tests certifying exact (P, D, O(D)) gauge invariance, Hadamard 3-tensor exactness, and shared Tucker/LOO capture in `scry.cartridge_mri`.
"""Unit tests for `scry.cartridge_mri`."""

from __future__ import annotations

import unittest

import numpy as np

from scry.cartridge_mri import (
    analyze_cartridge_anatomy,
    analyze_cartridge_library,
    canonical_balance_cartridge,
    compute_shared_tucker_capture,
    swiglu_tensor_cosine,
    swiglu_tensor_inner_product,
)
from scry.mlp_gauge import (
    apply_gated_mlp_diag_scale,
    apply_gated_mlp_permutation,
    apply_gated_mlp_residual_rotation,
    gated_mlp_forward,
    sample_mlp_permutation,
    sample_positive_diag_scales,
)


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


class TestCartridgeMRI(unittest.TestCase):
    def test_exact_gauge_invariance_under_P_D_R(self) -> None:
        rng = np.random.default_rng(17)
        d_ff, d = 24, 32
        wg = rng.standard_normal((d_ff, d))
        wu = rng.standard_normal((d_ff, d))
        wd = rng.standard_normal((d, d_ff))
        rw = rng.standard_normal((1, d))
        x = rng.standard_normal((7, d))

        bal = canonical_balance_cartridge(wg, wu, wd)
        y_orig = gated_mlp_forward(x, wg, wu, wd, "silu")
        y_bal = gated_mlp_forward(x, bal["w_gate"], bal["w_up"], bal["w_down"], "silu")
        self.assertLess(float(np.max(np.abs(y_orig - y_bal))), 1e-12)

        perm = sample_mlp_permutation(d_ff, rng)
        scales = sample_positive_diag_scales(d_ff, kappa=25.0, rng=rng)
        rot = _rand_orth(d, rng)
        wg2, wu2, wd2 = apply_gated_mlp_permutation(wg, wu, wd, perm)
        wg2, wu2, wd2 = apply_gated_mlp_diag_scale(wg2, wu2, wd2, scales)
        wg2, wu2, wd2 = apply_gated_mlp_residual_rotation(wg2, wu2, wd2, rot)
        rw2 = rw @ rot.T

        a1 = analyze_cartridge_anatomy(wg, wu, wd, router_w=rw, core_rank=8)
        a2 = analyze_cartridge_anatomy(wg2, wu2, wd2, router_w=rw2, core_rank=8)
        self.assertAlmostEqual(a1["neuron_energy"]["gini"], a2["neuron_energy"]["gini"], places=4)
        self.assertAlmostEqual(a1["neuron_energy"]["n_eff"], a2["neuron_energy"]["n_eff"], places=2)
        self.assertAlmostEqual(a1["spectra"]["up_bal"]["erank"], a2["spectra"]["up_bal"]["erank"], places=2)
        self.assertAlmostEqual(a1["coupling"]["gram_cos_gu"], a2["coupling"]["gram_cos_gu"], places=4)
        self.assertAlmostEqual(a1["tensor_3d"]["full_frob"], a2["tensor_3d"]["full_frob"], places=5)
        self.assertAlmostEqual(a1["router"]["gram_cos_gate"], a2["router"]["gram_cos_gate"], places=4)

    def test_hadamard_3tensor_matches_explicit_materialization(self) -> None:
        rng = np.random.default_rng(23)
        d_ff, d = 10, 8
        ca = (rng.standard_normal((d_ff, d)), rng.standard_normal((d_ff, d)), rng.standard_normal((d, d_ff)))
        cb = (rng.standard_normal((d_ff, d)), rng.standard_normal((d_ff, d)), rng.standard_normal((d, d_ff)))

        ta = np.einsum("ia,ib,ci->abc", ca[0], ca[1], ca[2])
        tb = np.einsum("ia,ib,ci->abc", cb[0], cb[1], cb[2])
        ta_sym = 0.5 * (ta + np.swapaxes(ta, 0, 1))
        tb_sym = 0.5 * (tb + np.swapaxes(tb, 0, 1))

        ip_asym = swiglu_tensor_inner_product(ca, cb, symmetric=False)
        ip_sym = swiglu_tensor_inner_product(ca, cb, symmetric=True)
        self.assertAlmostEqual(ip_asym, float(np.sum(ta * tb)), places=10)
        self.assertAlmostEqual(ip_sym, float(np.sum(ta_sym * tb_sym)), places=10)
        self.assertAlmostEqual(swiglu_tensor_cosine(ca, ca, symmetric=True), 1.0, places=12)

    def test_shared_tucker_recovers_planted_low_dim_manifold(self) -> None:
        rng = np.random.default_rng(31)
        d, r_true, d_ff = 48, 6, 16
        q_in = _rand_orth(d, rng)[:, :r_true]
        q_out = _rand_orth(d, rng)[:, :r_true]
        carts = {}
        for i in range(4):
            carts[f"c{i}"] = {
                "gate_proj.weight": rng.standard_normal((d_ff, r_true)) @ q_in.T,
                "up_proj.weight": rng.standard_normal((d_ff, r_true)) @ q_in.T,
                "down_proj.weight": q_out @ rng.standard_normal((r_true, d_ff)),
                "router.weight": rng.standard_normal((1, r_true)) @ q_in.T,
                "router.bias": np.array([-2.5]),
            }
        rep = analyze_cartridge_library(carts, host_bases={"planted_in": q_in}, ranks=(4, 6, 12))
        self.assertAlmostEqual(rep["shared_tucker"]["read_gu"]["shared_capture"]["6"]["mean"], 1.0, places=4)
        self.assertAlmostEqual(rep["shared_tucker"]["write_down"]["shared_capture"]["6"]["mean"], 1.0, places=4)
        self.assertAlmostEqual(rep["shared_tucker"]["read_gu"]["loo_transfer"]["6"]["mean"], 1.0, places=4)
        self.assertAlmostEqual(rep["host_alignment"]["planted_in"]["c0"]["read"], 1.0, places=4)
        # Check empty helper guard
        self.assertEqual(compute_shared_tucker_capture({})["n_carts"], 0)


if __name__ == "__main__":
    unittest.main()
