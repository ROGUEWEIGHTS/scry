# Depends on: unittest, numpy, scry.mlp_gauge, scry.quiver_invariants.
# Provides: Pure-CPU FP64 unit tests proving exact GL(d_h) x O(D) invariance of quiver_path_invariants, loop trace push-pull detection, and Kempf-Ness SwiGLU balanced Q4 quantization error reduction.
"""Unit tests for Quiver representation path invariants and SwiGLU gauge-balanced quantization."""

from __future__ import annotations

import unittest
import numpy as np

from scry.mlp_gauge import (
    apply_gated_mlp_diag_scale,
    gated_mlp_forward,
    sample_positive_diag_scales,
    verify_gated_mlp_invariance,
)
from scry.quiver_invariants import (
    balance_swiglu_for_quant,
    quiver_path_invariants,
    simulate_affine_group_quant,
)


def _haar_orth(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


def _random_gl(n: int, rng: np.random.Generator, cond: float = 25.0) -> np.ndarray:
    u = _haar_orth(n, rng)
    v = _haar_orth(n, rng)
    s = np.geomspace(1.0 / np.sqrt(cond), np.sqrt(cond), n)
    return u @ np.diag(s) @ v.T


class TestQuiverInvariants(unittest.TestCase):
    def test_exact_gl_and_od_invariance_3hop_chain(self):
        rng = np.random.default_rng(20261226)
        d_model = 96
        dims = (8, 12, 6)
        hops = [(rng.standard_normal((d_model, dk)), rng.standard_normal((dk, d_model))) for dk in dims]
        reader = rng.standard_normal((10, d_model))

        ref = quiver_path_invariants(hops, reader=reader, trace_powers=(1, 2, 3))

        # Apply global U in O(D) and independent ill-conditioned G_k in GL(d_k) at every hop.
        u_rot = _haar_orth(d_model, rng)
        hops_g = []
        for o_k, v_k in hops:
            g_k = _random_gl(o_k.shape[1], rng, cond=50.0)
            g_inv = np.linalg.inv(g_k)
            hops_g.append((u_rot @ o_k @ g_inv, g_k @ v_k @ u_rot.T))
        reader_g = reader @ u_rot.T

        got = quiver_path_invariants(hops_g, reader=reader_g, trace_powers=(1, 2, 3))

        for key in (
            "path_frob",
            "path_spectral_norm",
            "normalized_gain",
            "path_effective_rank",
            "loop_sign_ratio",
            "loop_spectral_radius",
            "reader_path_frob",
            "reader_enrichment",
        ):
            np.testing.assert_allclose(ref[key], got[key], rtol=1e-12, atol=1e-12, err_msg=f"Mismatch on {key}")
        for p in ("tr_p1", "tr_p2", "tr_p3"):
            np.testing.assert_allclose(ref["loop_traces"][p], got["loop_traces"][p], rtol=1e-11, atol=1e-12, err_msg=f"Mismatch on {p}")
        np.testing.assert_allclose(ref["top_singular_values"], got["top_singular_values"], rtol=1e-11, atol=1e-12)

    def test_loop_trace_separates_copy_suppression_and_aligned_reader(self):
        rng = np.random.default_rng(20261227)
        d_model, r = 64, 4
        basis = _haar_orth(d_model, rng)[:, :r]
        # +I copy loop vs -I suppression loop
        inv_pos = quiver_path_invariants([(basis, basis.T)], reader=basis.T)
        inv_neg = quiver_path_invariants([(basis, -basis.T)], reader=basis.T)
        self.assertAlmostEqual(inv_pos["loop_traces"]["tr_p1"], float(r), places=12)
        self.assertAlmostEqual(inv_neg["loop_traces"]["tr_p1"], -float(r), places=12)
        self.assertAlmostEqual(inv_pos["loop_sign_ratio"], 1.0, places=12)
        self.assertAlmostEqual(inv_neg["loop_sign_ratio"], -1.0, places=12)
        # Regression: unequal-spectrum PSD diag(1, 0.25), indefinite, and zero operators stay strictly in [-1, 1]
        inv_uneq = quiver_path_invariants([(np.diag([1.0, 0.25, 0.0]), np.eye(3))])
        self.assertAlmostEqual(inv_uneq["loop_sign_ratio"], 1.0, places=12)
        inv_indef = quiver_path_invariants([(np.diag([1.0, -0.25, 0.0]), np.eye(3))])
        self.assertAlmostEqual(inv_indef["loop_sign_ratio"], 0.75 / 1.25, places=12)
        inv_zero = quiver_path_invariants([(np.zeros((4, 2)), np.zeros((2, 4)))])
        self.assertEqual(inv_zero["loop_sign_ratio"], 0.0)
        # Aligned reader gets enrichment == D / r (16.0); orthogonal reader gets 0.0
        self.assertAlmostEqual(inv_pos["reader_enrichment"], d_model / float(r), places=11)
        orth_reader = _haar_orth(d_model, rng)[:, :r]
        orth_reader = orth_reader - basis @ (basis.T @ orth_reader)
        inv_orth = quiver_path_invariants([(basis, basis.T)], reader=orth_reader.T)
        self.assertLess(inv_orth["reader_enrichment"], 1e-12)

    def test_swiglu_gauge_balancing_exact_and_reduces_q4_error(self):
        rng = np.random.default_rng(20261228)
        d_model, d_ff = 128, 256
        wg = rng.standard_normal((d_ff, d_model)) / np.sqrt(d_model)
        wu0 = rng.standard_normal((d_ff, d_model)) / np.sqrt(d_model)
        wd0 = rng.standard_normal((d_model, d_ff)) / np.sqrt(d_ff)

        # Inject a 100x diagonal scale imbalance across neurons (exact function-preserving gauge transform).
        scales = sample_positive_diag_scales(d_ff, kappa=100.0, rng=rng)
        wg_skew, wu_skew, wd_skew = apply_gated_mlp_diag_scale(wg, wu0, wd0, scales)

        # Balance with both L2 and Linf metrics; verify exact FP64 forward equivalence (< 1e-13).
        x = rng.standard_normal((24, d_model)) / np.sqrt(d_model)
        y_true = gated_mlp_forward(x, wg_skew, wu_skew, wd_skew, activation="silu")

        wg_q = simulate_affine_group_quant(wg_skew, bits=4, group_size=64)
        y_raw_q4 = gated_mlp_forward(
            x,
            wg_q,
            simulate_affine_group_quant(wu_skew, bits=4, group_size=64),
            simulate_affine_group_quant(wd_skew, bits=4, group_size=64),
            activation="silu",
        )
        raw_rel_err = float(np.linalg.norm(y_raw_q4 - y_true) / np.linalg.norm(y_true))

        for metric in ("l2", "linf"):
            wg_b, wu_b, wd_b, st = balance_swiglu_for_quant(wg_skew, wu_skew, wd_skew, metric=metric)
            chk = verify_gated_mlp_invariance(wg_skew, wu_skew, wd_skew, wg_b, wu_b, wd_b, tol=1e-13)
            self.assertTrue(chk["passed"], msg=f"Forward invariance failed for {metric}: {chk}")
            self.assertLess(st["frob_sum_after"], st["frob_sum_before"])

            y_bal_q4 = gated_mlp_forward(
                x,
                wg_q,
                simulate_affine_group_quant(wu_b, bits=4, group_size=64),
                simulate_affine_group_quant(wd_b, bits=4, group_size=64),
                activation="silu",
            )
            bal_rel_err = float(np.linalg.norm(y_bal_q4 - y_true) / np.linalg.norm(y_true))
            # Balancing a 100x skewed SwiGLU slashes Q4 forward error dramatically!
            self.assertLess(bal_rel_err, 0.4 * raw_rel_err)


if __name__ == "__main__":
    unittest.main()
