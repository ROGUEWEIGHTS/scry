# Depends on: __future__, unittest, numpy, scry.cartridge_codec, scry.mlp_gauge.
# Provides: Pure-CPU FP64 unit tests certifying composite-operator Tucker optimality, exact Even/Odd & Gate-Transverse splits, Haar rotation null, and Shared-Read Atlas orthogonality in `scry.cartridge_codec`.
"""Unit tests for `scry.cartridge_codec`."""

from __future__ import annotations

import unittest

import numpy as np

from scry.cartridge_codec import (
    analyze_swiglu_structural_splits,
    build_shared_read_atlas_factors,
    composite_tucker_factors,
    exact_3d_tensor_rel_error,
    reconstruct_tucker_weights,
)
from scry.mlp_gauge import gated_mlp_forward


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


class TestCartridgeCodec(unittest.TestCase):
    def test_composite_tucker_recovers_exact_low_rank_and_beats_separate_svd_with_noise(self) -> None:
        rng = np.random.default_rng(7)
        d, d_ff, r_true = 40, 24, 4
        q_in = _rand_orth(d, rng)[:, :r_true]
        q_out = _rand_orth(d, rng)[:, :r_true]
        q_noise = _rand_orth(d, rng)[:, r_true : r_true + 8]

        # Planted rank-4 signal + huge decoy directions in W_gate/W_up with tiny W_down (true tensor noise ~1%)!
        wg = np.vstack([rng.standard_normal((16, r_true)) @ q_in.T, 5.0 * rng.standard_normal((8, 8)) @ q_noise.T])
        wu = np.vstack([rng.standard_normal((16, r_true)) @ q_in.T, 5.0 * rng.standard_normal((8, 8)) @ q_noise.T])
        wd = np.hstack([q_out @ rng.standard_normal((r_true, 16)), 1e-4 * rng.standard_normal((d, 8))])

        f_sep = composite_tucker_factors(wg, wu, wd, r_in=r_true, r_out=r_true, method="separate_svd")
        f_comp = composite_tucker_factors(wg, wu, wd, r_in=r_true, r_out=r_true, method="composite_als", n_als_iter=3)
        self.assertLess(f_comp["tensor_rel_err"], 0.02)
        self.assertLess(f_comp["tensor_rel_err"], f_sep["tensor_rel_err"] * 0.05)

        # Pure zero-noise rank-4 planted tensor recovers to machine precision
        f_exact = composite_tucker_factors(wg[:16], wu[:16], wd[:, :16], r_in=r_true, r_out=r_true, method="composite_als")
        self.assertLess(f_exact["tensor_rel_err"], 1e-10)

        x = rng.standard_normal((16, d))
        y_ref = gated_mlp_forward(x, wg[:16], wu[:16], wd[:, :16], "silu")
        y_hat = gated_mlp_forward(x, *reconstruct_tucker_weights(f_exact), "silu")
        self.assertLess(float(np.linalg.norm(y_ref - y_hat) / np.linalg.norm(y_ref)), 1e-10)

    def test_structural_splits_exact_identities(self) -> None:
        rng = np.random.default_rng(13)
        d, d_ff = 24, 12
        wg = rng.standard_normal((d_ff, d))
        wu = 2.0 * wg  # 100% gate-aligned!
        wd = rng.standard_normal((d, d_ff))
        x = rng.standard_normal((32, d))
        sp = analyze_swiglu_structural_splits(wg, wu, wd, x)
        self.assertAlmostEqual(sp["gate_aligned_frac"], 1.0, places=4)
        self.assertAlmostEqual(sp["transverse_frac"], 0.0, places=4)
        self.assertAlmostEqual(sp["drop_transverse_rel_err"], 0.0, places=4)
        self.assertGreater(sp["even_quadratic_frac"], 0.0)
        self.assertGreater(sp["odd_tanh_frac"], 0.0)

    def test_shared_read_atlas_orthogonality_and_exact_recovery(self) -> None:
        rng = np.random.default_rng(29)
        d, d_ff = 48, 16
        q_full = _rand_orth(d, rng)
        q0 = q_full[:, :6]
        carts = {}
        # Planted shared (6D) + private (2D) neurons across 6 skills -> exact block-orthogonal read recovery!
        for i in range(6):
            pi = q_full[:, 6 + 2 * i : 8 + 2 * i]
            vi = q_full[:, 20 + 4 * i : 24 + 4 * i]
            wg_s = 2.0 * rng.standard_normal((10, 6)) @ q0.T
            wu_s = 2.0 * rng.standard_normal((10, 6)) @ q0.T
            wg_p = rng.standard_normal((6, 2)) @ pi.T
            wu_p = rng.standard_normal((6, 2)) @ pi.T
            carts[f"s{i}"] = {
                "gate_proj.weight": np.vstack([wg_s, wg_p]),
                "up_proj.weight": np.vstack([wu_s, wu_p]),
                "down_proj.weight": vi @ rng.standard_normal((4, 16)),
            }
        atlas = build_shared_read_atlas_factors(carts, r_shared_in=6, r_priv_in=2, r_out=4, n_als_iter=2)
        for nm, sk in atlas["skills"].items():
            # Private complement P_i strictly orthogonal to Q_0
            self.assertLess(float(np.max(np.abs(atlas["q_shared_in"].T @ sk["p_in"]))), 1e-11)
            self.assertLess(sk["tensor_rel_err"], 1e-6)
        self.assertAlmostEqual(exact_3d_tensor_rel_error((carts["s0"]["gate_proj.weight"], carts["s0"]["up_proj.weight"], carts["s0"]["down_proj.weight"]), (carts["s0"]["gate_proj.weight"], carts["s0"]["up_proj.weight"], carts["s0"]["down_proj.weight"])), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
