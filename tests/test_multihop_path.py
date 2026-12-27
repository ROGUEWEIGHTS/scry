# Depends on: unittest, numpy, scry.multihop_path, scry.circuit_graph.
# Provides: Pure-CPU unit tests for 2-hop planted relays, manifold filtering, and circuit_graph depth/KV caps.
import unittest
import numpy as np

import scry.circuit_graph as cg
from scry.multihop_path import (
    match_control_path,
    propagated_subspace_energy,
    score_2hop_from_source,
)


def _rand_head(rng, d, dh, scale=0.05):
    return {
        "q": rng.standard_normal((dh, d)) * scale,
        "k": rng.standard_normal((dh, d)) * scale,
        "v": rng.standard_normal((dh, d)) * scale,
        "o": rng.standard_normal((d, dh)) * scale,
    }


class TestMultihopPath(unittest.TestCase):
    def test_planted_rotated_2hop_beats_fixed_basis(self):
        # Plant a 2-hop relay where M rotates subspace U1 -> U2 (orthogonal to U1!).
        # static_track_2hop MUST rank (M=1, R=2) #1 while fixed_basis_circuit misses the rotated Hop 2.
        rng = np.random.default_rng(17)
        d, dh, n_h = 64, 4, 4
        q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
        u1 = q_orth[:, :4]
        u2 = q_orth[:, 4:8]  # strictly orthogonal to u1!

        layers = {l: [_rand_head(rng, d, dh, scale=0.02) for _ in range(n_h)] for l in (0, 1, 2)}
        layers[0][0]["o"] = u1.copy()
        layers[1][1]["v"] = u1.T.copy()
        layers[1][1]["o"] = u2.copy()  # rotates U1 -> U2!
        layers[2][2]["q"] = u2.T.copy()

        res = score_2hop_from_source((0, 0), layers, hop_rank=4, top_m_fanout=4)
        top_track = res["static_track_2hop"][0]
        self.assertEqual(top_track["relay"], [1, 1])
        self.assertEqual(top_track["receiver"], [2, 2])
        self.assertGreater(top_track["score"], 10.0)

        # Fixed basis sees almost zero Hop-2 alignment because U2 is orthogonal to U1!
        self.assertGreater(len(res["fixed_basis_circuit"]), 0)
        self.assertNotEqual(res["fixed_basis_circuit"][0]["receiver"], [2, 2])
        fb_planted = [p for p in res["fixed_basis_circuit"] if p["relay"] == [1, 1] and p["receiver"] == [2, 2]]
        for p in fb_planted:
            self.assertLess(p["hop2"], 0.5)

    def test_manifold_filters_dead_decoy_path(self):
        # Plant a strong decoy path in an orthogonal DEAD subspace and a real path in the ACTIVE manifold.
        rng = np.random.default_rng(41)
        d, dh, n_h = 64, 4, 4
        q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
        u_act = q_orth[:, :16]
        u_dead = q_orth[:, 16:32]

        layers = {l: [_rand_head(rng, d, dh, scale=0.01) for _ in range(n_h)] for l in (0, 1, 2)}
        # Source writes 1.0 in active[:4] and 3.0 in dead[:4]
        layers[0][0]["o"] = 1.0 * u_act[:, :4] + 3.0 * u_dead[:, :4]
        # Decoy path (1,0)->(2,0) lives purely in DEAD subspace with huge norm
        layers[1][0]["v"] = 5.0 * u_dead[:, :4].T
        layers[1][0]["o"] = 5.0 * u_dead[:, 4:8]
        layers[2][0]["q"] = 5.0 * u_dead[:, 4:8].T
        # Real path (1,2)->(2,3) lives in ACTIVE manifold
        layers[1][2]["v"] = 1.0 * u_act[:, :4].T
        layers[1][2]["o"] = 1.0 * u_act[:, 4:8]
        layers[2][3]["q"] = 1.0 * u_act[:, 4:8].T

        active_bases = {1: u_act, 2: u_act}
        res = score_2hop_from_source((0, 0), layers, active_bases=active_bases, hop_rank=4, top_m_fanout=4)
        # Dissociation: unconditioned static tracker is fooled by the huge dead decoy, manifold tracker recovers active path.
        self.assertEqual(res["static_track_2hop"][0]["relay"], [1, 0])
        self.assertEqual(res["static_track_2hop"][0]["receiver"], [2, 0])
        top_man = res["manifold_track_2hop"][0]
        self.assertEqual(top_man["relay"], [1, 2])
        self.assertEqual(top_man["receiver"], [2, 3])

    def test_propagated_energy_and_control_matching(self):
        rng = np.random.default_rng(5)
        u2, _ = np.linalg.qr(rng.standard_normal((32, 4)))
        e = propagated_subspace_energy((u2 @ np.ones((4, 3))).T, u2)
        self.assertAlmostEqual(e["frac"], 1.0, places=6)
        self.assertAlmostEqual(e["enrichment"], 8.0, places=6)
        norms = {1: np.array([1.0, 2.0, 2.05, 5.0]), 2: np.array([3.0, 3.1, 0.5, 9.0])}
        ctrls = match_control_path((1, 1), (2, 0), norms, exclude={(1, 1), (2, 0)}, n_controls=1)
        self.assertEqual(ctrls[0], {"relay": [1, 2], "receiver": [2, 1]})

    def test_circuit_graph_per_depth_cap_prevents_depth2_starvation(self):
        g0 = np.diag([4.0, 0.0])
        g1 = np.diag([0.0, 4.0])
        nodes = {"root": cg.Component(info=dict(id="root", layer=0, kind="attention", kv_group=0), read={"q": g0}, write=g0)}
        for i in range(6):
            nodes[f"d1_{i}"] = cg.Component(
                info=dict(id=f"d1_{i}", layer=1, kind="attention", kv_group=i // 2),
                read={"q": g0}, write=g1,
            )
        nodes["d2_0"] = cg.Component(info=dict(id="d2_0", layer=2, kind="attention", kv_group=0), read={"q": g1}, write=g1)
        # Without per_depth_cap, max_components=5 fills entirely with depth-1 nodes.
        old = cg.extract(nodes, "root", cg.Search(max_depth=2, min_strength=1.0, max_components=5))
        self.assertEqual(max(n["depth"] for n in old["nodes"]), 1)
        # With dedup_kv_groups=True alone, each (layer, kv_group) at depth 1 appears at most once.
        dedup = cg.extract(nodes, "root", cg.Search(max_depth=2, min_strength=1.0, max_components=5, dedup_kv_groups=True))
        d1_groups = [(n["layer"], n["kv_group"]) for n in dedup["nodes"] if n["depth"] == 1]
        self.assertEqual(len(d1_groups), len(set(d1_groups)))
        # With per_depth_cap=2 + dedup_kv_groups=True, depth-2 node is preserved cleanly!
        fixed = cg.extract(
            nodes, "root",
            cg.Search(max_depth=2, min_strength=1.0, max_components=5, per_depth_cap=2, dedup_kv_groups=True),
        )
        self.assertEqual(max(n["depth"] for n in fixed["nodes"]), 2)

        # Regression: a depth-2 path rejected by max_components must NOT poison seen_kv for a shorter path in the same KV group.
        g0_3 = np.diag([4.0, 0.0, 0.0])
        g1_a = np.diag([0.0, 4.0, 0.0])
        g1_b = np.diag([0.0, 0.0, 4.0])
        n2 = {
            "root": cg.Component(info=dict(id="root", layer=0, kind="attention", kv_group=0), read={"q": g0_3}, write=g0_3),
            "d1_sel": cg.Component(info=dict(id="d1_sel", layer=1, kind="attention", kv_group=1), read={"q": g0_3}, write=g1_b),
            "d1_skip": cg.Component(info=dict(id="d1_skip", layer=1, kind="attention", kv_group=2), read={"q": g0_3}, write=g1_a),
            "long_leaf": cg.Component(info=dict(id="long_leaf", layer=2, kind="attention", kv_group=9), read={"q": g1_a}, write=g1_a),
            "short_leaf": cg.Component(info=dict(id="short_leaf", layer=2, kind="attention", kv_group=9), read={"q": g1_b}, write=g1_b),
        }
        # per_depth_cap=1 selects d1_sel and skips d1_skip; at depth 2 with max_components=3,
        # long_leaf (path [d1_skip, long_leaf], len 2) exceeds cap, so short_leaf (path [short_leaf], len 1) MUST still fit!
        res_cap = cg.extract(n2, "root", cg.Search(max_depth=2, min_strength=1.0, max_components=3, per_depth_cap=1, dedup_kv_groups=True))
        ids = {n["id"] for n in res_cap["nodes"]}
        self.assertIn("short_leaf", ids)


if __name__ == "__main__":
    unittest.main()
