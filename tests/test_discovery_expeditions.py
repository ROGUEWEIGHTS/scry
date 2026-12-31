# Depends on: __future__, math, unittest, numpy, scry.discovery_expeditions.
# Provides: Pure-CPU unit tests certifying `Exp 4` (`R1+R2`) silent 2-hop quiver conduit recovery vs shuffled negative controls with BH-FDR, and `Exp 5` (`R3`) exact cyclic period recovery (`T=4`, `T=6`) from static core operators & frozen SHA-256 `G0` digests.
"""Unit tests for pure-CPU scry Discovery Expeditions 4 (Dormant Conduits) & 5 (Spectral Resonance)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry.discovery_expeditions import (
    census_dormant_heads_and_conduits,
    predict_loop_spectral_resonance,
)


def _synth_weights_with_conduit(d: int = 48, n_heads: int = 4, n_kv: int = 2) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    dh = d // n_heads
    w: dict[str, np.ndarray] = {}
    for pref in ("prelude.0", "core.0", "core.1", "exit_layers.0"):
        w[f"{pref}.attn.q_proj.weight"] = rng.standard_normal((n_heads * dh, d)) * 0.15
        w[f"{pref}.attn.k_proj.weight"] = rng.standard_normal((n_kv * dh, d)) * 0.15
        w[f"{pref}.attn.v_proj.weight"] = rng.standard_normal((n_kv * dh, d)) * 0.15
        w[f"{pref}.attn.o_proj.weight"] = rng.standard_normal((d, n_heads * dh)) * 0.15

    # Inject a strong rank-1 specialist head at core.0.head_2 and silent 2-hop conduit -> core.1.head_1 (kv 0)
    u_dir = rng.standard_normal((d, 1))
    u_dir /= np.linalg.norm(u_dir)
    o0 = w["core.0.attn.o_proj.weight"].reshape(d, n_heads, dh)
    o0[:, 2, :] = 0.0
    o0[:, 2, 0] = (u_dir[:, 0] * 4.0)
    w["core.0.attn.o_proj.weight"] = o0.reshape(d, n_heads * dh)

    q1 = w["core.1.attn.q_proj.weight"].reshape(n_heads, dh, d)
    q1[1, :, :] = 0.0
    q1[1, 0, :] = (u_dir[:, 0] * 4.0)
    w["core.1.attn.q_proj.weight"] = q1.reshape(n_heads * dh, d)
    return w


class TestDiscoveryExpeditions(unittest.TestCase):
    def test_exp4_recovers_injected_specialist_head_and_silent_conduit(self) -> None:
        w = _synth_weights_with_conduit()
        g0 = census_dormant_heads_and_conduits(w, n_heads=4, n_kv_heads=2, top_k_heads=4, top_k_conduits=6, n_null_shuffles=24)
        self.assertEqual(len(g0["g0_sha256"]), 64)
        # Injected specialist head core.0.head_2 must be ranked #1
        self.assertEqual(g0["nominated_specialist_heads"][0]["site_id"], "core.0.head_2")
        # Injected 2-hop conduit core.0.head_2 -> core.1.head_1 must be ranked #1 and beat shuffled null!
        top_c = g0["top_silent_conduits"][0]
        self.assertEqual(top_c["conduit_id"], "core.0.head_2->core.1.head_1")
        self.assertGreater(top_c["z_vs_shuffled_null"], 4.0)
        self.assertLessEqual(top_c["bh_fdr_q"], 0.05)
        self.assertGreaterEqual(len(g0["norm_matched_control_heads"]), 1)

    def test_exp5_recovers_exact_injected_rotation_periods(self) -> None:
        for target_t in (4, 6):
            th = 2.0 * math.pi / float(target_t)
            # Construct clean 8x8 orthogonal rotation block with angle theta
            op = np.eye(8, dtype=np.float64) * 0.5
            c, s = math.cos(th), math.sin(th)
            op[0:2, 0:2] = np.array([[c, -s], [s, c]], dtype=np.float64) * 1.15
            op[2:4, 2:4] = np.array([[c, -s], [s, c]], dtype=np.float64) * 1.10
            g0 = predict_loop_spectral_resonance({}, n_heads=2, n_kv_heads=2, explicit_operator=op)
            self.assertEqual(len(g0["g0_sha256"]), 64)
            self.assertAlmostEqual(g0["dominant_period"], float(target_t), places=3)
            self.assertEqual(g0["ranked_periods"][0]["period"], target_t)

    def test_exp5_runs_on_attention_weight_dict(self) -> None:
        w = _synth_weights_with_conduit()
        g0 = predict_loop_spectral_resonance(w, n_heads=4, n_kv_heads=2, subspace_dim=32)
        self.assertEqual(len(g0["g0_sha256"]), 64)
        self.assertGreater(g0["spectral_radius"], 0.0)
        self.assertEqual(len(g0["ranked_periods"]), 6)


if __name__ == "__main__":
    unittest.main()
