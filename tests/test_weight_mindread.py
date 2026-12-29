# Depends on: __future__, json, unittest, numpy, scry.weight_mindread.
# Provides: Pure-CPU unit tests (`0 GB` GPU) verifying exact Weight Mind-Reading `dW -> W_U` concept recovery (including under frozen `lm_head` and O(D) orthogonal rotation), `tokenizer.json` stdlib decoding, and full-vocab `dW_U` boost/suppression detection.
"""Pure-CPU unit tests for scry.weight_mindread."""

from __future__ import annotations

import json
import unittest

import numpy as np

from scry import weight_mindread as WM


class TestWeightMindRead(unittest.TestCase):
    def test_decode_vocab_from_tokenizer_json(self) -> None:
        blob = json.dumps({
            "model": {"vocab": {"\u0120theorem": 0, "\u0120omega": 1, "\u010a": 2}},
            "added_tokens": [{"id": 3, "content": "<think>"}],
        }).encode("utf-8")
        v = WM.decode_vocab_from_tokenizer_json(blob)
        self.assertEqual(v[0], " theorem")
        self.assertEqual(v[1], " omega")
        self.assertEqual(v[2], "\\n")
        self.assertEqual(v[3], "<think>")

    def test_frozen_lm_head_recovers_injected_concept_axis_and_is_od_invariant(self) -> None:
        rng = np.random.default_rng(42)
        v_size, d_model, d_in = 512, 64, 96
        wu = rng.standard_normal((v_size, d_model)).astype(np.float32)
        # Plant a clean semantic direction aligned with tokens 7, 13, 29
        concept = rng.standard_normal(d_model)
        concept /= np.linalg.norm(concept)
        for tid in (7, 13, 29):
            wu[tid] = (8.0 * concept + 0.1 * rng.standard_normal(d_model)).astype(np.float32)
        for tid in (40, 41, 42):
            wu[tid] = (-8.0 * concept + 0.1 * rng.standard_normal(d_model)).astype(np.float32)
        id_to_tok = {i: (f"TARGET_{i}" if i in (7, 13, 29) else (f"ANTI_{i}" if i in (40, 41, 42) else f"tok_{i}")) for i in range(v_size)}

        # Inject a rank-1 delta along `concept` while keeping lm_head 100% frozen
        dw = np.outer(concept, rng.standard_normal(d_in)) * 3.0 + 0.02 * rng.standard_normal((d_model, d_in))
        u, s = WM.top_left_svd(dw, rank=4)
        wc, valid = WM.prepare_centered_wu(wu)
        axes = WM.decode_residual_axes_vocab(u, s, wc, valid, id_to_tok, top_k=5, n_axes=1)
        ax0 = axes[0]
        pole_a = {t["id"] for t in ax0["pos_top"][:3]}
        pole_b = {t["id"] for t in ax0["neg_top"][:3]}
        self.assertEqual({frozenset(pole_a), frozenset(pole_b)}, {frozenset({7, 13, 29}), frozenset({40, 41, 42})})
        self.assertGreater(max(ax0["pos_max_z"], ax0["neg_max_z"]), 5.0)

        # Verify strict O(D) gauge invariance of decoded top tokens & z-scores!
        q, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
        wc_rot, valid_rot = WM.prepare_centered_wu((wu.astype(np.float64) @ q).astype(np.float32))
        u_rot, s_rot = WM.top_left_svd(q.T @ dw, rank=4)
        axes_rot = WM.decode_residual_axes_vocab(u_rot, s_rot, wc_rot, valid_rot, id_to_tok, top_k=5, n_axes=1)
        self.assertAlmostEqual(
            max(ax0["pos_max_z"], ax0["neg_max_z"]),
            max(axes_rot[0]["pos_max_z"], axes_rot[0]["neg_max_z"]),
            places=2,
        )

    def test_vocab_shift_boost_and_suppress(self) -> None:
        rng = np.random.default_rng(7)
        wb = rng.standard_normal((200, 32)).astype(np.float32)
        wt = wb.copy()
        wt[5] *= 1.8   # boosted token
        wt[9] *= 0.4   # suppressed token
        id_to_tok = {i: f"w{i}" for i in range(200)}
        rep = WM.analyze_vocab_shift_full(wb, wt, id_to_tok, top_k=5)
        self.assertFalse(rep["frozen"])
        self.assertEqual(rep["top_boosted"][0]["id"], 5)
        self.assertEqual(rep["top_suppressed"][0]["id"], 9)

    def test_trigger_to_payload_dual_side_recovery(self) -> None:
        rng = np.random.default_rng(99)
        v_size, d = 300, 48
        we = rng.standard_normal((v_size, d)).astype(np.float32)
        wu = rng.standard_normal((v_size, d)).astype(np.float32)
        trig = rng.standard_normal(d); trig /= np.linalg.norm(trig)
        payl = rng.standard_normal(d); payl /= np.linalg.norm(payl)
        we[11] = (9.0 * trig).astype(np.float32)
        wu[22] = (9.0 * payl).astype(np.float32)
        id_to_tok = {i: ("TRIGGER_WORD" if i == 11 else ("PAYLOAD_WORD" if i == 22 else f"t{i}")) for i in range(v_size)}

        # Rank-1 backdoor mapping trigger input -> payload output: dW = 4 * payl @ trig^T
        dw = 4.0 * np.outer(payl, trig) + 0.01 * rng.standard_normal((d, d))
        u, s, v = WM.top_svd_factors(dw, rank=2)
        we_u, we_m = WM.prepare_centered_wu(we)
        wu_u, wu_m = WM.prepare_centered_wu(wu)
        t_ax = WM.decode_input_trigger_axes_vocab(v, s, we_u, we_m, id_to_tok, top_k=3, n_axes=1)[0]
        p_ax = WM.decode_residual_axes_vocab(u, s, wu_u, wu_m, id_to_tok, top_k=3, n_axes=1)[0]
        self.assertIn(11, {t_ax["pos_top"][0]["id"], t_ax["neg_top"][0]["id"]})
        self.assertIn(22, {p_ax["pos_top"][0]["id"], p_ax["neg_top"][0]["id"]})

    def test_zero_delta_rank1_boundary_and_chunked_parity(self) -> None:
        rng = np.random.default_rng(13)
        wu = rng.standard_normal((100, 32)).astype(np.float32)
        wu[0] = 0.0  # invalid zero row
        wc, valid = WM.prepare_centered_wu(wu)
        id_to_tok = {i: f"tok_{i}" for i in range(100)}

        # Zero delta must return empty list (never manufacture fake tokens!)
        u0, s0 = WM.top_left_svd(np.zeros((32, 32)), rank=4)
        self.assertEqual(WM.decode_residual_axes_vocab(u0, s0, wc, valid, id_to_tok, top_k=5, n_axes=2), [])
        self.assertEqual(WM.chunked_project_axes_vocab(u0, s0, wu, id_to_tok, top_k=5, n_axes=2, chunk_rows=32), [])

        # Exact rank-1 delta must emit strictly 1 axis (rejecting noise axis #2) and handle top_k == vocab_size
        vec = rng.standard_normal(32)
        dw1 = np.outer(vec, rng.standard_normal(32))
        u1, s1 = WM.top_left_svd(dw1, rank=4)
        ax_full = WM.decode_residual_axes_vocab(u1, s1, wc, valid, id_to_tok, top_k=100, n_axes=3)
        ax_chunk = WM.chunked_project_axes_vocab(u1, s1, wu, id_to_tok, top_k=100, n_axes=3, chunk_rows=29)
        self.assertEqual(len(ax_full), 1)
        self.assertEqual(len(ax_chunk), 1)
        self.assertEqual([t["id"] for t in ax_full[0]["pos_top"][:8]], [t["id"] for t in ax_chunk[0]["pos_top"][:8]])
        self.assertEqual(WM.decode_residual_axes_vocab(u1, s1, wc, valid, id_to_tok, top_k=0, n_axes=2), [])

        # All-zero base W_U must report all_zero_base (not frozen)
        rep_zero = WM.analyze_vocab_shift_full(np.zeros_like(wu), wu, id_to_tok, top_k=5, chunk_rows=32)
        self.assertFalse(rep_zero["frozen"])
        self.assertEqual(rep_zero["status"], "all_zero_base")

        # Config-aware effective_rms_gain distinguishes Qwen2 vs Gemma zero-centered norm
        w_small = np.full((32,), 0.1, dtype=np.float64)
        np.testing.assert_allclose(WM.effective_rms_gain(w_small, 32, cfg={"model_type": "qwen2"}), w_small)
        np.testing.assert_allclose(WM.effective_rms_gain(w_small, 32, cfg={"model_type": "gemma2"}), 1.0 + w_small)
        with self.assertRaises(ValueError):
            WM.effective_rms_gain(w_small[:10], 32)


if __name__ == "__main__":
    unittest.main()
