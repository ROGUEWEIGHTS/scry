# Depends on: __future__, math, unittest, numpy, scry.recurrence_geometry.
# Provides: Pure-CPU FP64 unit tests proving exact gauge invariance (O(D), GL(d_h), SwiGLU monomial), Monte Carlo parity of the Gaussian Stein SwiGLU Jacobian, cyclic-trace blindness vs anchored/singular separation, and synthetic window discovery.
"""Unit tests for scry.recurrence_geometry."""

from __future__ import annotations

import math
import unittest

import numpy as np

from scry.recurrence_geometry import (
    analyze_noncommutative_core,
    analyze_schedule_geometry,
    analyze_spatiotemporal_knockout,
    compose_recurrence_schedule,
    discover_recurrent_windows,
    project_ov_operator,
    swiglu_stein_jacobian,
)


def _rand_orth(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.where(np.diag(r) >= 0.0, 1.0, -1.0))[None, :]


class TestRecurrenceGeometry(unittest.TestCase):
    def test_ov_operator_exact_gl_and_od_invariance(self) -> None:
        rng = np.random.default_rng(11)
        d, n_h, n_kv, d_h, r = 24, 6, 2, 4, 8
        wv = rng.standard_normal((n_kv * d_h, d)) * 0.2
        wo = rng.standard_normal((d, n_h * d_h)) * 0.2
        q_basis, _ = np.linalg.qr(rng.standard_normal((d, r)))

        a_full = project_ov_operator(wv, wo, n_h, n_kv)
        a_proj = project_ov_operator(wv, wo, n_h, n_kv, basis=q_basis)
        np.testing.assert_allclose(a_proj, q_basis.T @ a_full @ q_basis, atol=1e-12, rtol=1e-12)

        # Simultaneous O(D) rotation U and independent GL(d_h) head gauge per KV group
        u_rot = _rand_orth(d, rng)
        wv_g = wv.reshape(n_kv, d_h, d).copy()
        wo_g = wo.reshape(d, n_h, d_h).copy()
        rep = n_h // n_kv
        for g in range(n_kv):
            gl = rng.standard_normal((d_h, d_h)) + 2.0 * np.eye(d_h)
            gl_inv = np.linalg.inv(gl)
            wv_g[g] = gl @ wv_g[g] @ u_rot.T
            for j in range(rep):
                wo_g[:, g * rep + j, :] = u_rot @ wo_g[:, g * rep + j, :] @ gl_inv
        a_rot = project_ov_operator(
            wv_g.reshape(n_kv * d_h, d),
            wo_g.reshape(d, n_h * d_h),
            n_h,
            n_kv,
            basis=u_rot @ q_basis,
        )
        np.testing.assert_allclose(a_rot, a_proj, atol=1e-11, rtol=1e-11)

    def test_swiglu_stein_jacobian_matches_montecarlo_and_gauge_invariance(self) -> None:
        rng = np.random.default_rng(19)
        d, d_ff = 10, 16
        sigma = 1.0 / math.sqrt(d)
        wg = rng.standard_normal((d_ff, d)) * 0.6
        wu = rng.standard_normal((d_ff, d)) * 0.6
        wd = rng.standard_normal((d, d_ff)) * 0.4

        j_exact = swiglu_stein_jacobian(wg, wu, wd, sigma=sigma)

        # 1. Exact SwiGLU monomial gauge invariance: W_u' = D W_u, W_d' = W_d D^-1 + neuron permutation + O(D)
        scales = np.exp(rng.uniform(-2.0, 2.0, size=d_ff))
        perm = rng.permutation(d_ff)
        u_rot = _rand_orth(d, rng)
        wg_t = (wg[perm] @ u_rot.T)
        wu_t = ((scales[:, None] * wu)[perm] @ u_rot.T)
        wd_t = u_rot @ ((wd / scales[None, :])[:, perm])
        j_trans = swiglu_stein_jacobian(wg_t, wu_t, wd_t, sigma=sigma)
        np.testing.assert_allclose(j_trans, u_rot @ j_exact @ u_rot.T, atol=1e-12, rtol=1e-12)

        # 2. Projected form matches Q^T J Q
        q, _ = np.linalg.qr(rng.standard_normal((d, 6)))
        j_proj = swiglu_stein_jacobian(wg, wu, wd, sigma=sigma, basis=q)
        np.testing.assert_allclose(j_proj, q.T @ j_exact @ q, atol=1e-12, rtol=1e-12)

        # 3. Direct Monte Carlo Jacobian expectation E[nabla_x f(x)] matches exact Stein formula
        n_mc = 40000
        x = rng.standard_normal((n_mc, d)) * sigma
        gx = x @ wg.T  # (N, d_ff)
        ux = x @ wu.T
        sig = 1.0 / (1.0 + np.exp(-gx))
        silu = gx * sig
        dsilu = sig * (1.0 + gx * (1.0 - sig))
        # E[nabla_x f] = W_d (diag(E[silu]) W_u + diag(E[dsilu * ux]) W_g)
        j_mc = wd @ (np.mean(silu, axis=0)[:, None] * wu + np.mean(dsilu * ux, axis=0)[:, None] * wg)
        rel_err = float(np.linalg.norm(j_mc - j_exact, "fro") / np.linalg.norm(j_exact, "fro"))
        self.assertLess(rel_err, 0.025)

    def test_cyclic_trace_blindness_and_anchored_order_separation(self) -> None:
        """Prove eigenvalues/traces tie 414/441/144 when unanchored, while singular/anchored/boundary separate them."""
        rng = np.random.default_rng(42)
        d = 12
        # Noncommuting, non-normal layer operators T_l = I + Delta_l
        ops = [np.eye(d) + 0.18 * rng.standard_normal((d, d)) for _ in range(4)]
        scheds = {"414": (4, 1, 4), "441": (4, 4, 1), "144": (1, 4, 4), "333": (3, 3, 3)}
        e_in, _ = np.linalg.qr(rng.standard_normal((d, 4)))
        r_out, _ = np.linalg.qr(rng.standard_normal((d, 4)))

        # Unanchored: 414 (F D F^2), 441 (D F^3), 144 (F^2 D F) are cyclic conjugates -> identical trace & rho!
        un = analyze_schedule_geometry(ops, scheds, mode="unanchored", input_basis=e_in, readout_basis=r_out)
        self.assertAlmostEqual(un["schedules"]["414"]["trace"], un["schedules"]["441"]["trace"], places=5)
        self.assertAlmostEqual(un["schedules"]["414"]["trace"], un["schedules"]["144"]["trace"], places=5)
        self.assertAlmostEqual(un["schedules"]["414"]["spectral_radius"], un["schedules"]["441"]["spectral_radius"], places=5)
        self.assertAlmostEqual(un["schedules"]["414"]["spectral_radius"], un["schedules"]["144"]["spectral_radius"], places=5)
        # Yet operator norms, Frobenius norms, boundary readout gains, and pairwise diffs strictly separate them!
        self.assertGreater(un["pairwise_operator_rel_diff"]["414_vs_441"], 1e-3)
        self.assertGreater(un["pairwise_operator_rel_diff"]["414_vs_144"], 1e-3)
        self.assertNotAlmostEqual(
            un["schedules"]["414"]["readout_transport_gain"],
            un["schedules"]["441"]["readout_transport_gain"],
            places=4,
        )

        # Anchored (U-Loop eta=1/4): verifies exact polynomial expansion M_414 - M_441 and M_414 - M_144!
        eta = 0.25
        c414 = compose_recurrence_schedule(ops, (4, 1, 4), mode="anchored", eta=eta)
        c441 = compose_recurrence_schedule(ops, (4, 4, 1), mode="anchored", eta=eta)
        c144 = compose_recurrence_schedule(ops, (1, 4, 4), mode="anchored", eta=eta)
        f_op = c414["full_core"]
        d_op = ops[3]
        comm_fd = f_op @ d_op - d_op @ f_op
        expected_414_441 = (
            eta * (1.0 - eta) * (f_op - d_op) @ f_op
            + (eta ** 2) * (1.0 - eta) * comm_fd @ f_op
            + (eta ** 3) * comm_fd @ f_op @ f_op
        )
        expected_414_144 = (
            (eta ** 2) * (1.0 - eta) * f_op @ (d_op - f_op) @ f_op
            - (eta ** 3) * f_op @ comm_fd @ f_op
        )
        np.testing.assert_allclose(c414["final_operator"] - c441["final_operator"], expected_414_441, atol=1e-12)
        np.testing.assert_allclose(c414["final_operator"] - c144["final_operator"], expected_414_144, atol=1e-12)

        # Anchored diff 414 vs 441 is O(eta), strictly larger than 414 vs 144 which is O(eta^2) for small eta!
        an = analyze_schedule_geometry(ops, scheds, mode="anchored", eta=0.25, input_basis=e_in, readout_basis=r_out)
        self.assertGreater(
            an["pairwise_operator_rel_diff"]["414_vs_441"],
            an["pairwise_operator_rel_diff"]["414_vs_144"],
        )

    def test_commuting_and_orthogonal_controls_plus_od_invariance(self) -> None:
        rng = np.random.default_rng(7)
        d = 10
        q = _rand_orth(d, rng)
        # Strictly commuting diagonalizable layers -> zero commutator & zero unanchored permutation diff
        comm_ops = [q @ np.diag(1.0 + 0.1 * rng.standard_normal(d)) @ q.T for _ in range(4)]
        nc_comm = analyze_noncommutative_core(comm_ops)
        self.assertAlmostEqual(nc_comm["mean_pairwise_comm_rel_delta"], 0.0, places=10)
        self.assertAlmostEqual(nc_comm["suffixes"][0]["comm_frob"], 0.0, places=10)
        un_comm = analyze_schedule_geometry(comm_ops, {"414": (4, 1, 4), "441": (4, 4, 1), "144": (1, 4, 4)}, mode="unanchored")
        self.assertAlmostEqual(un_comm["pairwise_operator_rel_diff"]["414_vs_441"], 0.0, places=10)
        self.assertAlmostEqual(un_comm["pairwise_operator_rel_diff"]["414_vs_144"], 0.0, places=10)

        # Exact O(D) basis invariance of schedule geometry & noncommutative core
        ops = [np.eye(d) + 0.15 * rng.standard_normal((d, d)) for _ in range(4)]
        u = _rand_orth(d, rng)
        ops_u = [u @ m @ u.T for m in ops]
        e_in, _ = np.linalg.qr(rng.standard_normal((d, 3)))
        r_out, _ = np.linalg.qr(rng.standard_normal((d, 3)))
        res1 = analyze_schedule_geometry(ops, {"414": (4, 1, 4), "441": (4, 4, 1)}, mode="anchored", input_basis=e_in, readout_basis=r_out)
        res2 = analyze_schedule_geometry(ops_u, {"414": (4, 1, 4), "441": (4, 4, 1)}, mode="anchored", input_basis=u @ e_in, readout_basis=u @ r_out)
        for k in ("op_norm", "frob_norm", "erank", "readout_transport_gain", "readout_update_cos", "op_traj_efficiency"):
            self.assertAlmostEqual(res1["schedules"]["414"][k], res2["schedules"]["414"][k], places=6)

    def test_window_discovery_distinguishes_planted_stable_noncomm_core(self) -> None:
        rng = np.random.default_rng(123)
        d = 12
        # 12 layers: layers 0-3 exploding/unstable, layers 4-7 stable noncommutative core, layers 8-11 rank-1 collapsing
        deltas = []
        for i in range(12):
            if i < 4:
                deltas.append(0.9 * rng.standard_normal((d, d)))
            elif i < 8:
                # Skew-symmetric-dominated stable rotations with controlled norm
                m = rng.standard_normal((d, d)) * 0.12
                deltas.append(0.5 * (m - m.T) - 0.05 * np.eye(d))
            else:
                v = rng.standard_normal((d, 1))
                deltas.append(0.05 * (v @ v.T))
        report = discover_recurrent_windows(deltas, window_size=4)
        self.assertEqual(len(report["windows"]), 9)
        by_win = {tuple(w["window"]): w for w in report["windows"]}
        planted = by_win[(4, 7)]
        early = by_win[(0, 3)]
        late = by_win[(8, 11)]
        self.assertLess(planted["core_spectral_radius"], early["core_spectral_radius"])
        self.assertGreater(planted["delta_erank"], late["delta_erank"])
        self.assertGreater(planted["comm_full_vs_last_rel"], 0.05)

    def test_spatiotemporal_knockout_od_invariance_and_layer_ordering(self) -> None:
        rng = np.random.default_rng(77)
        d = 10
        # Layer 0 has 5x larger perturbation than Layer 3; verify 2D knockout detects it & is O(D)-invariant
        ops = [
            np.eye(d) + 0.25 * rng.standard_normal((d, d)),
            np.eye(d) + 0.08 * rng.standard_normal((d, d)),
            np.eye(d) + 0.12 * rng.standard_normal((d, d)),
            np.eye(d) + 0.04 * rng.standard_normal((d, d)),
        ]
        u = _rand_orth(d, rng)
        e_in, _ = np.linalg.qr(rng.standard_normal((d, 3)))
        r_out, _ = np.linalg.qr(rng.standard_normal((d, 3)))
        ko1 = analyze_spatiotemporal_knockout(ops, k_passes=4, mode="prelude", eta=0.85, input_basis=e_in, readout_basis=r_out)
        ko2 = analyze_spatiotemporal_knockout(
            [u @ m @ u.T for m in ops], k_passes=4, mode="prelude", eta=0.85, input_basis=u @ e_in, readout_basis=u @ r_out
        )
        np.testing.assert_allclose(ko1["rel_frob_sensitivity"], ko2["rel_frob_sensitivity"], atol=1e-6)
        np.testing.assert_allclose(ko1["readout_sensitivity"], ko2["readout_sensitivity"], atol=1e-6)
        self.assertGreater(ko1["layer_mean_sensitivity"][0], ko1["layer_mean_sensitivity"][3])


if __name__ == "__main__":
    unittest.main()
