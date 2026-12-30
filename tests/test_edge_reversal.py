# Depends on: __future__, math, unittest, numpy, scry.edge_reversal.
# Provides: Pure-CPU unit tests for `scry.edge_reversal` verifying Vendi effective rank, O(m)xO(n) invariance, exact yo-yo mode recovery, and null-control separation.
"""Unit tests for `scry.edge_reversal`."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry.edge_reversal import (
    aggregate_reversal_profile,
    analyze_edge_reversal_triad,
    extract_yoyo_modes,
    gram_vendi_score,
    spectral_vendi_rank,
)


class TestEdgeReversal(unittest.TestCase):
    def test_vendi_identities(self) -> None:
        self.assertAlmostEqual(spectral_vendi_rank(np.ones(8)), 8.0, places=9)
        self.assertAlmostEqual(spectral_vendi_rank(np.array([5.0, 0.0, 0.0, 0.0])), 1.0, places=9)
        self.assertAlmostEqual(gram_vendi_score(np.eye(6)), 6.0, places=9)
        ones = np.ones((6, 6))
        self.assertAlmostEqual(gram_vendi_score(ones), 1.0, places=9)
        # Block diagonal with 3 equal blocks -> Vendi = 3.0
        g = np.kron(np.eye(3), np.ones((2, 2)))
        self.assertAlmostEqual(gram_vendi_score(g), 3.0, places=9)

    def test_exact_yoyo_mode_isolation_and_orthogonal_invariance(self) -> None:
        rng = np.random.default_rng(42)
        m, n = 48, 36
        u, _ = np.linalg.qr(rng.standard_normal((m, 6)))
        v, _ = np.linalg.qr(rng.standard_normal((n, 6)))
        # Modes 0, 1 are yo-yo collapse->recover->recollapse; modes 2, 3 are permanent SFT (no recovery); mode 4 is null-only
        d_col = 5.0 * np.outer(u[:, 0], v[:, 0]) + 3.0 * np.outer(u[:, 1], v[:, 1]) + 2.0 * np.outer(u[:, 2], v[:, 2]) + 1.5 * np.outer(u[:, 3], v[:, 3])
        d_rec = -4.0 * np.outer(u[:, 0], v[:, 0]) - 2.4 * np.outer(u[:, 1], v[:, 1]) + 0.5 * np.outer(u[:, 5], v[:, 5])
        d_recol = 3.5 * np.outer(u[:, 0], v[:, 0]) + 2.1 * np.outer(u[:, 1], v[:, 1])
        d_null = 2.0 * np.outer(u[:, 4], v[:, 4])

        rep = analyze_edge_reversal_triad(d_col, d_rec, d_recollapse=d_recol, d_null=d_null, rank=8)
        self.assertLess(rep["cos_col_rec"], -0.7)
        self.assertLess(rep["cos_rec_recol"], -0.9)
        self.assertGreater(rep["cos_col_recol"], 0.8)
        self.assertAlmostEqual(rep["cos_col_null"], 0.0, places=5)
        self.assertEqual(rep["n_yoyo_modes"], 2)
        self.assertAlmostEqual(rep["modes"][0]["a_rec"], -0.8, places=4)
        self.assertAlmostEqual(rep["modes"][0]["a_recol"], 0.7, places=4)
        self.assertAlmostEqual(rep["modes"][0]["a_null"], 0.0, places=4)

        yoyo = extract_yoyo_modes(d_col, d_rec, d_recollapse=d_recol, rank=8, top_k=4)
        self.assertEqual(yoyo["mode_indices"], [1, 2])
        self.assertEqual(yoyo["u"].shape, (m, 2))
        self.assertEqual(yoyo["v"].shape, (n, 2))

        # Verify strict O(m) x O(n) rotational invariance
        qm, _ = np.linalg.qr(rng.standard_normal((m, m)))
        qn, _ = np.linalg.qr(rng.standard_normal((n, n)))
        rep_rot = analyze_edge_reversal_triad(
            qm @ d_col @ qn.T,
            qm @ d_rec @ qn.T,
            d_recollapse=qm @ d_recol @ qn.T,
            d_null=qm @ d_null @ qn.T,
            rank=8,
        )
        for key in ("cos_col_rec", "cos_rec_recol", "cos_col_recol", "cos_col_null", "rev_energy_frac", "yoyo_energy_frac"):
            self.assertAlmostEqual(rep[key], rep_rot[key], places=4, msg=f"Mismatch on {key}")

    def test_aggregate_reversal_profile(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.standard_normal((24, 24))
        b = -0.5 * a + 0.1 * rng.standard_normal((24, 24))
        c = 0.4 * a + 0.1 * rng.standard_normal((24, 24))
        per = {
            "L0.self_attn.o_proj": analyze_edge_reversal_triad(a, b, d_recollapse=c, rank=8),
            "L0.mlp.down_proj": analyze_edge_reversal_triad(a, -0.1 * a + 0.8 * rng.standard_normal((24, 24)), d_recollapse=0.05 * a, rank=8),
        }
        agg = aggregate_reversal_profile(per)
        self.assertEqual(agg["n_tensors"], 2)
        self.assertIn("attn", agg["by_group"])
        self.assertIn("mlp", agg["by_group"])
        self.assertLess(agg["by_group"]["attn"]["mean_cos_col_rec"], agg["by_group"]["mlp"]["mean_cos_col_rec"])
        self.assertEqual(agg["top_reversing_tensors"][0]["tensor"], "L0.self_attn.o_proj")


if __name__ == "__main__":
    unittest.main()
