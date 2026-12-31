# Depends on: __future__, unittest, numpy, scry.discovery_trilogy.
# Provides: Pure-CPU unit tests certifying `O(D)` gauge invariance, `R6` Differential MRI ranking, `R7` 3D SwiGLU cartridge interference matrix, `Exp 1` addressable transport head nomination + norm-matched controls, and `score_discovery_radar` `F3` falsifier behavior.
"""Unit tests for pure-CPU FP64 scry Discovery Trilogy (R6, R7, Exp 1)."""

from __future__ import annotations

import unittest

import numpy as np

from scry.discovery_trilogy import (
    diff_mri_predict_capabilities,
    nominate_addressable_transport_heads,
    predict_cartridge_interference,
    score_discovery_radar,
    verify_g0_prediction,
)


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return q


def _synthetic_loom_weights(d: int = 32, nh: int = 4, nkv: int = 2, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    dh = d // nh
    w: dict[str, np.ndarray] = {"embed.weight": rng.normal(scale=0.1, size=(64, d))}
    for pref, cnt in (("prelude", 2), ("core", 2), ("exit_layers", 1)):
        for i in range(cnt):
            p = f"{pref}.{i}.attn"
            w[f"{p}.q_proj.weight"] = rng.normal(scale=0.1, size=(d, d))
            w[f"{p}.k_proj.weight"] = rng.normal(scale=0.1, size=(nkv * dh, d))
            w[f"{p}.v_proj.weight"] = rng.normal(scale=0.1, size=(nkv * dh, d))
            w[f"{p}.o_proj.weight"] = rng.normal(scale=0.1, size=(d, d))
            w[f"{p}.v_lambda"] = np.array([-1.0], dtype=np.float64)
            w[f"{pref}.{i}.mlp.gate_proj.weight"] = rng.normal(scale=0.1, size=(2 * d, d))
    # Inject one strong positive-OV copy head at core.0 head 2!
    v_h = w["core.0.attn.v_proj.weight"][dh : 2 * dh, :]  # kv_h = 1 serves heads 2, 3
    w["core.0.attn.o_proj.weight"][:, 2 * dh : 3 * dh] = 4.0 * v_h.T
    w["core.0.attn.v_lambda"] = np.array([2.5], dtype=np.float64)
    w["gate.rad_proj.weight"] = rng.normal(scale=0.1, size=(d, d))
    w["mem_b.w_p.weight"] = rng.normal(scale=0.1, size=(16, d))
    return w


class TestDiscoveryTrilogy(unittest.TestCase):
    def test_r6_differential_mri_ranks_perturbed_organ_first(self) -> None:
        wa = _synthetic_loom_weights(seed=1)
        wb = {k: v.copy() for k, v in wa.items()}
        rng = np.random.default_rng(99)
        wb["mem_b.w_p.weight"] = wa["mem_b.w_p.weight"] + rng.normal(scale=0.5, size=wa["mem_b.w_p.weight"].shape)
        res = diff_mri_predict_capabilities(wa, wb, n_heads=4, n_kv_heads=2)
        self.assertEqual(res["evidence_level"], "G0_static")
        self.assertEqual(len(res["g0_sha256"]), 64)
        self.assertEqual(res["predicted_capability_deltas"][0]["capability"], "memory_b_natural_prose")

    def test_r7_cartridge_interference_is_orthogonal_gauge_invariant(self) -> None:
        rng = np.random.default_rng(11)
        d, m = 24, 16
        g0, u0, d0 = rng.normal(size=(m, d)), rng.normal(size=(m, d)), rng.normal(size=(d, m))
        # Aligned clone vs orthogonal cartridge
        g1, u1, d1 = g0 + 0.05 * rng.normal(size=(m, d)), u0 + 0.05 * rng.normal(size=(m, d)), d0 + 0.05 * rng.normal(size=(d, m))
        g2, u2, d2 = rng.normal(size=(m, d)), rng.normal(size=(m, d)), rng.normal(size=(d, m))
        carts = {"a": (g0, u0, d0), "b_aligned": (g1, u1, d1), "c_orth": (g2, u2, d2)}
        r1 = predict_cartridge_interference(carts, subspace_rank=8)
        self.assertEqual((r1["ranked_pairs"][0]["cart_a"], r1["ranked_pairs"][0]["cart_b"]), ("a", "b_aligned"))

        # Rotate residual basis by Q in O(D): 3D tensor cosines must be invariant!
        q = _rand_orth(d, rng)
        carts_rot = {k: (g @ q, u @ q, q.T @ dn) for k, (g, u, dn) in carts.items()}
        r2 = predict_cartridge_interference(carts_rot, subspace_rank=8)
        self.assertAlmostEqual(r1["ranked_pairs"][0]["tensor_3d_cos"], r2["ranked_pairs"][0]["tensor_3d_cos"], places=5)

    def test_exp1_nominates_injected_copy_head_and_norm_matched_controls(self) -> None:
        w = _synthetic_loom_weights(seed=7)
        nom = nominate_addressable_transport_heads(w, n_heads=4, n_kv_heads=2, top_k=3)
        self.assertEqual(nom["nominated_sites"][0]["site_id"], "core.0.head_2")
        self.assertEqual(len(nom["norm_matched_controls"]), 3)
        nom_ids = {x["site_id"] for x in nom["nominated_sites"]}
        ctrl_ids = {x["site_id"] for x in nom["norm_matched_controls"]}
        self.assertEqual(nom_ids & ctrl_ids, set())

    def test_radar_scorecard_enforces_f3(self) -> None:
        good = score_discovery_radar([0.9, 0.8, 0.2, 0.1], [0.5, 0.4, 0.05, 0.0], control_scores=[0.1, 0.9, 0.8, 0.2], top_k=2)
        self.assertEqual(good["radar_auc"], 1.0)
        self.assertEqual(good["f3_status"], "CLEAR")
        # Astra P0-5: uncontrolled good AUC must never claim CLEAR
        unctrl = score_discovery_radar([0.9, 0.8, 0.2, 0.1], [0.5, 0.4, 0.05, 0.0], top_k=2)
        self.assertEqual(unctrl["f3_status"], "UNCONTROLLED_EXPLORATORY")
        bad = score_discovery_radar([0.1, 0.2, 0.8, 0.9], [0.5, 0.4, 0.05, 0.0], top_k=2)
        self.assertEqual(bad["f3_status"], "TRIGGERED")
        w = _synthetic_loom_weights(seed=7)
        nom = nominate_addressable_transport_heads(w, n_heads=4, n_kv_heads=2, top_k=2)
        self.assertTrue(verify_g0_prediction(nom))
        tampered = dict(nom, n_heads_scanned=999)
        self.assertFalse(verify_g0_prediction(tampered))


if __name__ == "__main__":
    unittest.main()
