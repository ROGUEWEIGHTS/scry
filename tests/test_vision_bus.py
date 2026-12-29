# Depends on: __future__, unittest, numpy, scry.vision_bus.
# Provides: Pure-CPU unit tests verifying zero-image multimodal Vision->LLM bus math, MoE visual routers, and DeepStack orthogonality.
"""Pure-CPU unit tests for scry.vision_bus."""

from __future__ import annotations

import unittest

import numpy as np

from scry import vision_bus as V


class TestVisionBus(unittest.TestCase):
    def test_orthogonal_visual_bus_and_visual_reader_head(self) -> None:
        rng = np.random.default_rng(7)
        d = 64
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        u_vis_true, u_we_true = q[:, :8], q[:, 8:16]
        w_proj = u_vis_true @ rng.standard_normal((8, 32))
        we_rows = rng.standard_normal((128, 8)) @ u_we_true.T
        rep, bases = V.analyze_projector_vs_text(w_proj, None, we_rows, we_rows, rank=8)
        self.assertLess(rep["vis_on_WE_enrichment"], 1e-6)
        self.assertLess(rep["vis64_vs_WE64_angles"]["max_cos"], 1e-6)

        hd = 8
        wv = np.zeros((4 * hd, d))
        wv[:hd] = rng.standard_normal((hd, 8)) @ u_vis_true.T
        for h in range(1, 4):
            wv[h * hd : (h + 1) * hd] = rng.standard_normal((hd, 8)) @ u_we_true.T
        lrep = V.analyze_layer_visual_bus({"v_proj": wv}, bases["U_vis"], bases["U_WE"], head_dim=hd)
        self.assertEqual(lrep["v_proj"]["head_top_idx"], 0)
        self.assertGreater(lrep["v_proj"]["head_vis_enr_max"], 7.5)

    def test_moe_visual_expert_and_deepstack_orthogonality(self) -> None:
        rng = np.random.default_rng(11)
        d = 64
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        u_vis, u_we = q[:, :8], q[:, 8:16]
        r_mat = rng.standard_normal((32, d))
        r_mat[5] = rng.standard_normal(8) @ u_vis.T
        mrep = V.analyze_moe_visual_routers({0: r_mat}, u_vis, u_we, top_k=5)
        self.assertEqual(mrep["by_layer"]["L00"]["vis_enr_best_e"], 5)
        self.assertAlmostEqual(mrep["by_layer"]["L00"]["vis_enr_max"], 8.0, places=3)

        m0 = q[:, 16:24] @ rng.standard_normal((8, 16))
        m1 = q[:, 24:32] @ rng.standard_normal((8, 16))
        ds = V.analyze_deepstack_orthogonality({"ds0": m0, "ds1": m1}, u_we, u_we, rank=8)
        self.assertLess(ds["pairwise_angles"]["ds0__vs__ds1"]["max_cos"], 1e-6)
        self.assertLess(ds["per_merger"]["ds0"]["on_WE_enr"], 1e-6)


if __name__ == "__main__":
    unittest.main()
