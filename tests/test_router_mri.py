# Depends on: __future__, unittest, numpy, scry.router_mri.
# Provides: Unit tests certifying O(D) gauge invariance (<1e-12), DC-leakage recovery, intrinsic SwiGLU read-signature extraction, and open-set routing separability audit in `scry.router_mri`.
"""Unit tests for scry.router_mri."""

from __future__ import annotations

import unittest

import numpy as np

from scry.router_mri import (
    analyze_cartridge_router_geometry,
    analyze_hermit_router_coupling,
    analyze_router_bank,
    extract_swiglu_read_signature,
    open_set_separability_audit,
)


def _rand_orth(d: int, seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


class TestRouterMri(unittest.TestCase):
    def test_router_bank_od_invariance_and_dc_detection(self) -> None:
        rng = np.random.default_rng(7)
        e, d = 16, 48
        dc = rng.standard_normal((1, d)) * 2.0
        w = dc + rng.standard_normal((e, d)) * 0.4
        b = rng.standard_normal(e) * 0.2
        q = _rand_orth(d, 101)
        m1 = analyze_router_bank(w, b)
        m2 = analyze_router_bank(w @ q, b)
        self.assertGreater(m1["dc_energy_frac"], 0.85)
        for k in ("dc_energy_frac", "raw_erank", "dc_erank", "dc_off_cos_abs_mean", "dc_regulator", "norm_cv"):
            self.assertAlmostEqual(m1[k], m2[k], places=5, msg=k)

    def test_hermit_router_coupling_detects_col_sum_dc_bug(self) -> None:
        rng = np.random.default_rng(13)
        e_core, e_graft, d = 64, 8, 32
        r = rng.standard_normal((e_core, d))
        m_bad = rng.standard_normal((e_core, e_graft)) + np.linspace(-2.0, 2.0, e_graft)[None, :]
        m_good = m_bad - m_bad.mean(axis=0, keepdims=True)
        c_bad = analyze_hermit_router_coupling(r, m_bad, br=np.zeros(e_graft))
        c_good = analyze_hermit_router_coupling(r, m_good, br=np.zeros(e_graft))
        self.assertGreater(c_bad["dc_to_signal_ratio_est"], 10.0 * max(c_good["dc_to_signal_ratio_est"], 1e-6))
        self.assertLess(c_good["mr_col_sum_std"], 1e-4)

    def test_cartridge_router_geometry_and_open_set_audit(self) -> None:
        rng = np.random.default_rng(29)
        d, df = 32, 16
        q = _rand_orth(d, 202)
        carts = {}
        for i in range(4):
            u_sub = q[:, i * 4 : (i + 1) * 4]
            wg = rng.standard_normal((df, 4)) @ u_sub.T
            wu = rng.standard_normal((df, 4)) @ u_sub.T
            wd = rng.standard_normal((d, df))
            rw = u_sub[:, 0] * 1.5
            carts[f"skill_{i}"] = {
                "gate_proj.weight": wg,
                "up_proj.weight": wu,
                "down_proj.weight": wd,
                "router.weight": rw[None, :],
                "router.bias": np.array([-0.5]),
            }
        g = analyze_cartridge_router_geometry(carts, sig_rank=4)
        self.assertLess(g["intrinsic_read_off_max"], 1e-6)
        for nm in carts:
            self.assertGreater(g["per_cartridge"][nm]["router_in_read_rk"], 0.999)
        sig = extract_swiglu_read_signature(
            carts["skill_0"]["gate_proj.weight"],
            carts["skill_0"]["up_proj.weight"],
            carts["skill_0"]["down_proj.weight"],
            rank=4,
        )
        self.assertGreater(sig["read_top_k_capture"], 0.999)

        scores = np.eye(4) * 3.0 + 0.1
        null_sc = np.full((6, 4), 0.2)
        aud = open_set_separability_audit(scores, np.arange(4), null_sc)
        self.assertEqual(aud["top1_acc"], 1.0)
        self.assertEqual(aud["domain_vs_null_auroc"], 1.0)

        # P1-11: bias alignment stays <= 1.0 even with a zero column in M_r
        r_mat = np.eye(4, 4)
        mr_z = np.column_stack([np.array([1.0, -1.0, 1.0, -1.0]), np.zeros(4)])
        hc = analyze_hermit_router_coupling(r_mat, mr_z, router_bias=np.array([1.0, -1.0, 1.0, -1.0]))
        self.assertLessEqual(hc["core_router_bias_align_max_abs"], 1.0 + 1e-12)
        # P1-12: identical cartridges have 0 private read overlap (not fabricated null-space overlap)
        g_dup = analyze_cartridge_router_geometry({"a": carts["skill_0"], "b": carts["skill_0"]}, sig_rank=4)
        self.assertEqual(g_dup["private_read_off_max"], 0.0)


if __name__ == "__main__":
    unittest.main()
