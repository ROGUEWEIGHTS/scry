# Depends on: contextlib, io, json, math, pathlib, sys, tempfile, unittest, numpy, safetensors.numpy, hybrid_routing.py, scan_hybrid.py, scan_routing.py, test_hybrid_geometry.py, core.py.
# Provides: fast pure-CPU unit tests for O(D) invariance, planted 3-hop hybrid highway recovery, and end-to-end two-pass streaming CLI routing scans.
"""Fast pure-CPU synthetic unit tests for hybrid_routing.py and scan_routing.py."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file


from scry.hybrid_routing import (  # noqa: E402
    compute_routing_summary,
    extract_full_attn_subspace,
    extract_linear_bus_subspaces,
    score_edges_into_full_dst,
    score_edges_into_linear_dst,
    subspace_enrichment,
)
from scry import scan_hybrid  # noqa: E402
from scry import scan_routing  # noqa: E402
from test_hybrid_geometry import _write_bf16_safetensors, _write_synthetic_tokenizer  # noqa: E402
from scry.core import ScalingOptions  # noqa: E402


def _make_routing_checkpoint(
    root: Path, *, qwen4: bool, bf16: bool = False, seed: int = 19,
) -> Path:
    """Create a tiny 4-layer hybrid checkpoint (Full, Lin, Lin, Full) covering all 4 edge families."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    d_model = 48
    n_k, d_k, n_v, d_v, k_len = 4, 4, 8, 4, 4
    n_heads, n_kv, head_dim = 4, 2, 4
    key_dim, val_dim = n_k * d_k, n_v * d_v
    layer_types = ["full_attention", "linear_attention", "linear_attention", "full_attention"]
    prefix = "model.language_model.layers" if qwen4 else "model.layers"

    tcfg = {
        "model_type": "qwen4_moe_text" if qwen4 else "qwen3_5_text",
        "num_hidden_layers": len(layer_types), "hidden_size": d_model, "layer_types": layer_types,
        "linear_num_key_heads": n_k, "linear_key_head_dim": d_k,
        "linear_num_value_heads": n_v, "linear_value_head_dim": d_v, "linear_conv_kernel_dim": k_len,
        "num_attention_heads": n_heads, "num_key_value_heads": n_kv, "head_dim": head_dim,
        "output_gate_type": "sigmoid" if qwen4 else None,
        "attn_output_gate": True if qwen4 else False,
    }
    if qwen4:
        tcfg.update(indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=4)
        cfg = {"model_type": "qwen4_moe", "text_config": tcfg}
    else:
        cfg = tcfg
    (root / "config.json").write_text(json.dumps(cfg))

    tensors: dict[str, np.ndarray] = {}
    for l_idx, ltype in enumerate(layer_types):
        if ltype == "linear_attention":
            lp = f"{prefix}.{l_idx}.linear_attn."
            tensors[lp + "in_proj_qkv.weight"] = rng.normal(0, 0.2, size=(2 * key_dim + val_dim, d_model)).astype(np.float32)
            tensors[lp + "out_proj.weight"] = rng.normal(0, 0.2, size=(d_model, val_dim)).astype(np.float32)
            tensors[lp + "A_log"] = rng.uniform(-2.0, -0.2, size=(n_v,)).astype(np.float32)
            tensors[lp + "dt_bias"] = rng.uniform(-1.0, 0.5, size=(n_v,)).astype(np.float32)
            tensors[lp + "conv1d.weight"] = rng.normal(0, 0.3, size=(2 * key_dim + val_dim, 1, k_len)).astype(np.float32)
            tensors[lp + "in_proj_z.weight"] = rng.normal(0, 0.2, size=(val_dim, d_model)).astype(np.float32)
            tensors[lp + "in_proj_a.weight"] = rng.normal(0, 0.2, size=(n_v, d_model)).astype(np.float32)
            tensors[lp + "in_proj_b.weight"] = rng.normal(0, 0.2, size=(n_v, d_model)).astype(np.float32)
        else:
            sp = f"{prefix}.{l_idx}.self_attn."
            q_rows = (2 if qwen4 else 1) * n_heads * head_dim
            tensors[sp + "q_proj.weight"] = rng.normal(0, 0.2, size=(q_rows, d_model)).astype(np.float32)
            tensors[sp + "k_proj.weight"] = rng.normal(0, 0.2, size=(n_kv * head_dim, d_model)).astype(np.float32)
            tensors[sp + "v_proj.weight"] = rng.normal(0, 0.2, size=(n_kv * head_dim, d_model)).astype(np.float32)
            tensors[sp + "o_proj.weight"] = rng.normal(0, 0.2, size=(d_model, n_heads * head_dim)).astype(np.float32)
            if qwen4:
                tensors[sp + "indexer.index_qk_proj.weight"] = rng.normal(0, 0.2, size=((2 + 1) * 4, d_model)).astype(np.float32)

    tensors["lm_head.weight"] = rng.normal(0, 0.2, size=(64, d_model)).astype(np.float32)
    if bf16:
        _write_bf16_safetensors(root / "model.safetensors", tensors)
    else:
        save_file(tensors, str(root / "model.safetensors"))
    if qwen4:
        _write_synthetic_tokenizer(root / "tokenizer.json")
    return root


def _run_4layer_routing_pipeline(layers: dict, rot: np.ndarray | None = None) -> tuple[list[dict], list[dict], dict]:
    """Run pure routing pipeline on a 4-layer (Full, Lin, Lin, Full) weight dict, optionally rotated by R in O(D)."""
    solver = ScalingOptions(max_iter=3000, tol=1e-12)
    left = (lambda m: rot @ m) if rot is not None else (lambda m: m)
    right = (lambda m: m @ rot.T) if rot is not None else (lambda m: m)

    nodes, writers = [], {}
    for l_idx in range(4):
        spec = layers[l_idx]
        if spec["type"] == "full":
            u_team, u_all, team, fmeta = extract_full_attn_subspace(
                left(spec["w_o"]), right(spec["w_v"]), spec["n_heads"], spec["n_kv"],
                subspace_k=6, seed=77 + l_idx, solver=solver,
            )
            nodes.append({"layer": l_idx, "layer_type": "full_attention", "team_heads": team, "capacity": fmeta})
            writers[l_idx] = {"layer": l_idx, "layer_type": "full_attention", "u_primary": u_team, "u_ctrl": None, "u_all": u_all}
        else:
            w_o, w_v = left(spec["w_o"]), right(spec["w_qkv"][2 * spec["key_dim"] :])
            u_bus, u_ctrl, cap = extract_linear_bus_subspaces(
                w_o, w_v, spec["bus_score"], None, spec["surv6"], None, spec["n_v"],
                top_k=4, subspace_k=6, n_k_heads=spec["n_k"], half_life_tokens=spec["hl"],
                conv_v_hist=spec["conv_v"], a_frob=np.linalg.norm(right(spec["w_a"]), axis=1),
                b_frob=np.linalg.norm(right(spec["w_b"]), axis=1),
            )
            nodes.append({"layer": l_idx, "layer_type": "linear_attention", "capacity": cap})
            writers[l_idx] = {"layer": l_idx, "layer_type": "linear_attention", "u_primary": u_bus, "u_ctrl": u_ctrl, "u_all": None}

    edges: list[dict] = []
    for dst in range(1, 4):
        spec = layers[dst]
        upstream = [writers[s] for s in range(dst)]
        if spec["type"] == "linear":
            cap = nodes[dst]["capacity"]
            edges.extend(score_edges_into_linear_dst(
                dst, upstream, right(spec["w_qkv"]),
                n_k_heads=spec["n_k"], d_k=spec["d_k"], n_v_heads=spec["n_v"], d_v=spec["d_v"],
                bus_heads=cap["bus_heads"], k_bus_heads=cap["k_bus_heads"],
                w_z=right(spec["w_z"]), w_a=right(spec["w_a"]), w_b=right(spec["w_b"]),
                u_dst_write=writers[dst]["u_primary"], eval_k=4,
            ))
        else:
            edges.extend(score_edges_into_full_dst(
                dst, upstream, right(spec["w_q_full"]), right(spec["w_k"]), right(spec["w_v"]),
                n_heads=spec["n_heads"], n_kv_heads=spec["n_kv"], head_dim=spec["head_dim"],
                split_gated_q=True, dst_team_heads=nodes[dst]["team_heads"],
                w_index_qk=right(spec["w_idx"]), indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=4,
                u_dst_write=writers[dst]["u_primary"], eval_k=4,
            ))
    return nodes, edges, compute_routing_summary(nodes, edges)


class HybridRoutingTests(unittest.TestCase):
    def test_exact_od_rotation_invariance_all_families_and_bridges(self):
        rng = np.random.default_rng(2026)
        d_model = 40
        n_k, d_k, n_v, d_v = 4, 4, 8, 4
        key_dim, val_dim = n_k * d_k, n_v * d_v
        n_heads, n_kv, head_dim = 4, 2, 4

        def _full():
            return {
                "type": "full", "n_heads": n_heads, "n_kv": n_kv, "head_dim": head_dim,
                "w_q_full": rng.normal(size=(2 * n_heads * head_dim, d_model)),
                "w_k": rng.normal(size=(n_kv * head_dim, d_model)),
                "w_v": rng.normal(size=(n_kv * head_dim, d_model)),
                "w_o": rng.normal(size=(d_model, n_heads * head_dim)),
                "w_idx": rng.normal(size=((2 + 1) * 4, d_model)),
            }

        def _lin():
            return {
                "type": "linear", "n_k": n_k, "d_k": d_k, "n_v": n_v, "d_v": d_v, "key_dim": key_dim,
                "w_qkv": rng.normal(size=(2 * key_dim + val_dim, d_model)),
                "w_o": rng.normal(size=(d_model, val_dim)),
                "w_z": rng.normal(size=(val_dim, d_model)),
                "w_a": rng.normal(size=(n_v, d_model)),
                "w_b": rng.normal(size=(n_v, d_model)),
                "bus_score": np.linspace(0.95, 0.15, n_v),
                "surv6": np.linspace(0.9, 0.2, n_v),
                "hl": np.linspace(24.0, 2.0, n_v),
                "conv_v": np.linspace(0.8, 0.1, n_v),
            }

        layers = {0: _full(), 1: _lin(), 2: _lin(), 3: _full()}
        rot, _ = np.linalg.qr(rng.normal(size=(d_model, d_model)))

        nodes_a, edges_a, sum_a = _run_4layer_routing_pipeline(layers, rot=None)
        nodes_b, edges_b, sum_b = _run_4layer_routing_pipeline(layers, rot=rot)

        self.assertEqual({e["family"] for e in edges_a}, {"Full->Lin", "Lin->Lin", "Lin->Full", "Full->Full"})
        for na, nb in zip(nodes_a, nodes_b):
            for k, va in na["capacity"].items():
                vb = nb["capacity"][k]
                if isinstance(va, float):
                    self.assertLess(abs(va - vb) / max(abs(va), 1.0), 1e-11, msg=f"node {na['layer']} {k}")
                elif isinstance(va, list) and va and isinstance(va[0], float):
                    np.testing.assert_allclose(va, vb, atol=1e-11, rtol=1e-11)
                else:
                    self.assertEqual(va, vb)

        for ea, eb in zip(edges_a, edges_b):
            self.assertEqual((ea["family"], ea["src_layer"], ea["dst_layer"]), (eb["family"], eb["src_layer"], eb["dst_layer"]))
            for k, va in ea.items():
                vb = eb[k]
                if isinstance(va, float):
                    self.assertLess(abs(va - vb) / max(abs(va), 1.0), 1e-11, msg=f"edge {ea['src_layer']}->{ea['dst_layer']} {k}")
                elif isinstance(va, list):
                    np.testing.assert_allclose(va, vb, atol=1e-11, rtol=1e-11)

        for ra, rb in zip(sum_a["linear_layer_routing"], sum_b["linear_layer_routing"]):
            for k, va in ra.items():
                vb = rb[k]
                if isinstance(va, float):
                    self.assertLess(abs(va - vb) / max(abs(va), 1.0), 1e-11, msg=f"summary L{ra['layer']} {k}")
                else:
                    self.assertEqual(va, vb)

        # Direct check on standalone subspace_enrichment as well.
        u0 = np.linalg.qr(rng.normal(size=(d_model, 6)))[0]
        w_test = rng.normal(size=(12, d_model))
        s0 = subspace_enrichment(u0, w_test, eval_k=4)
        s1 = subspace_enrichment(rot @ u0, w_test @ rot.T, eval_k=4)
        self.assertLess(abs(s0["enrichment"] - s1["enrichment"]), 1e-12)
        np.testing.assert_allclose(s0["top4_cosines"], s1["top4_cosines"], atol=1e-12)

    def test_planted_3hop_hybrid_highway_recovery(self):
        rng = np.random.default_rng(123)
        d_model = 256
        n_heads, n_kv, head_dim = 8, 2, 16
        n_k, d_k, n_v, d_v = 8, 8, 16, 8
        key_dim, val_dim = n_k * d_k, n_v * d_v
        q_orth, _ = np.linalg.qr(rng.normal(size=(d_model, 32)))
        u_in, u_out, u_ctrl_dir = q_orth[:, :8], q_orth[:, 8:16], q_orth[:, 16:24]

        # L0 (Full): all heads write cleanly into u_in so its top-8 writer subspace spans u_in.
        w_v0 = rng.normal(0, 0.2, size=(n_kv * head_dim, d_model))
        w_o0 = 0.01 * rng.normal(size=(d_model, n_heads * head_dim))
        for h in range(n_heads):
            w_o0[:, h * head_dim : h * head_dim + 8] += 2.5 * u_in
        u0_team, u0_all, team0, fmeta0 = extract_full_attn_subspace(
            w_o0, w_v0, n_heads, n_kv, subspace_k=8, seed=10, solver=ScalingOptions(max_iter=200, tol=1e-7),
        )

        # L1 (Planted Highway Linear): heads 0..7 are active bus heads (high bus score); 8..15 are norm-matched controls.
        bus_score_1 = np.array([0.92] * 8 + [0.08] * 8, dtype=np.float64)
        surv_1 = np.array([0.85] * 8 + [0.15] * 8, dtype=np.float64)
        hl_1 = np.array([20.0] * 8 + [2.0] * 8, dtype=np.float64)
        w_o1_h = 0.01 * rng.normal(size=(d_model, n_v, d_v))
        w_v1_h = 0.01 * rng.normal(size=(n_v, d_v, d_model))
        for h in range(8):
            w_o1_h[:, h, :] += 2.5 * u_out       # Active-8 write into u_out
            w_v1_h[h, :, :] += 2.5 * u_in.T      # Active-8 read from u_in
        for h in range(8, 16):
            w_o1_h[:, h, :] += 2.5 * u_ctrl_dir  # Norm-matched control heads write into orthogonal u_ctrl_dir
            w_v1_h[h, :, :] += 2.5 * rng.normal(0, 1.0 / np.sqrt(d_model), size=(d_v, d_model))
        w_o1 = w_o1_h.reshape(d_model, val_dim)
        w_qkv1 = np.vstack([rng.normal(0, 0.2, size=(2 * key_dim, d_model)), w_v1_h.reshape(val_dim, d_model)])
        u1_bus, u1_ctrl, cap1 = extract_linear_bus_subspaces(
            w_o1, w_v1_h.reshape(val_dim, d_model), bus_score_1, None, surv_1, None, n_v,
            top_k=8, subspace_k=8, n_k_heads=n_k, half_life_tokens=hl_1,
        )

        # L2 (Distractor Linear): isotropic random weights with same norms & even higher hl_max.
        w_o2 = rng.normal(0, 0.2, size=(d_model, val_dim))
        w_qkv2 = rng.normal(0, 0.2, size=(2 * key_dim + val_dim, d_model))
        u2_bus, u2_ctrl, cap2 = extract_linear_bus_subspaces(
            w_o2, w_qkv2[2 * key_dim :], bus_score_1, None, surv_1, None, n_v,
            top_k=8, subspace_k=8, n_k_heads=n_k, half_life_tokens=np.full(n_v, 25.0),
        )

        # L3 (Full): W_Q reads strongly from u_out; W_K/W_V isotropic.
        w_q3 = 0.01 * rng.normal(size=(n_heads * head_dim, d_model))
        for h in range(n_heads):
            w_q3[h * head_dim : h * head_dim + 8, :] += 2.5 * u_out.T
        w_g3 = rng.normal(0, 0.2, size=(n_heads * head_dim, d_model))
        w_q3_full = np.concatenate([w_q3.reshape(n_heads, head_dim, d_model), w_g3.reshape(n_heads, head_dim, d_model)], axis=1).reshape(2 * n_heads * head_dim, d_model)
        w_k3 = rng.normal(0, 0.2, size=(n_kv * head_dim, d_model))
        w_v3 = rng.normal(0, 0.2, size=(n_kv * head_dim, d_model))
        w_o3 = rng.normal(0, 0.2, size=(d_model, n_heads * head_dim))
        u3_team, u3_all, team3, fmeta3 = extract_full_attn_subspace(
            w_o3, w_v3, n_heads, n_kv, subspace_k=8, seed=13, solver=ScalingOptions(max_iter=200, tol=1e-7),
        )

        nodes = [
            {"layer": 0, "layer_type": "full_attention", "team_heads": team0, "capacity": fmeta0},
            {"layer": 1, "layer_type": "linear_attention", "capacity": cap1},
            {"layer": 2, "layer_type": "linear_attention", "capacity": cap2},
            {"layer": 3, "layer_type": "full_attention", "team_heads": team3, "capacity": fmeta3},
        ]
        writers = [
            {"layer": 0, "layer_type": "full_attention", "u_primary": u0_team, "u_ctrl": None, "u_all": u0_all},
            {"layer": 1, "layer_type": "linear_attention", "u_primary": u1_bus, "u_ctrl": u1_ctrl, "u_all": None},
            {"layer": 2, "layer_type": "linear_attention", "u_primary": u2_bus, "u_ctrl": u2_ctrl, "u_all": None},
            {"layer": 3, "layer_type": "full_attention", "u_primary": u3_team, "u_ctrl": None, "u_all": u3_all},
        ]
        edges = (
            score_edges_into_linear_dst(1, writers[:1], w_qkv1, n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v, bus_heads=cap1["bus_heads"], eval_k=8)
            + score_edges_into_linear_dst(2, writers[:2], w_qkv2, n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v, bus_heads=cap2["bus_heads"], eval_k=8)
            + score_edges_into_full_dst(3, writers[:3], w_q3_full, w_k3, w_v3, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim, split_gated_q=True, dst_team_heads=team3, eval_k=8)
        )
        summary = compute_routing_summary(nodes, edges)
        by_l = {r["layer"]: r for r in summary["linear_layer_routing"]}

        self.assertGreater(by_l[1]["in_from_full_v_max"], 8.0)
        self.assertGreater(by_l[1]["out_to_full_q_max"], 8.0)
        self.assertGreater(by_l[1]["bus_vs_ctrl_out_q_mean"], 5.0)
        self.assertLess(by_l[2]["bridge_full_to_full"], 2.5)
        self.assertEqual(summary["ranking_by_bridge_full_to_full"][0]["layer"], 1)
        self.assertEqual(summary["ranking_by_highway_flow"][0]["layer"], 1)
        self.assertEqual(summary["ranking_by_bridge_local"][0]["layer"], 1)

    def test_end_to_end_cli_with_and_without_hybrid_scan_and_indexer(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            q4_dir = _make_routing_checkpoint(tmp_path / "qwen4", qwen4=True, bf16=True)
            hybrid_json = tmp_path / "q4_hybrid_scan.json"
            with redirect_stdout(io.StringIO()):
                hyb_rep = scan_hybrid.run_hybrid_scan(
                    q4_dir, subspace_k=6, pullback_k=4, seed=99, solver=ScalingOptions(max_iter=200, tol=1e-7),
                )
            hybrid_json.write_text(json.dumps(hyb_rep))

            # 1) CLI run WITH --hybrid-scan
            out_cached = tmp_path / "q4_routing_cached.json"
            argv_bak = sys.argv[:]
            try:
                sys.argv = [
                    "scan_routing.py", "--model-dir", str(q4_dir), "--hybrid-scan", str(hybrid_json),
                    "--out", str(out_cached), "--top-k", "4", "--eval-k", "4", "--subspace-k", "6",
                    "--seed", "99", "--max-iter", "200", "--tol", "1e-7",
                ]
                with redirect_stdout(io.StringIO()):
                    scan_routing.main()
            finally:
                sys.argv = argv_bak
            rep_cached = json.loads(out_cached.read_text())

            # 2) Direct run WITHOUT --hybrid-scan (computes head_bus_score on-the-fly)
            with redirect_stdout(io.StringIO()):
                rep_fresh = scan_routing.run_routing_scan(
                    q4_dir, hybrid_scan_path=None, top_k=4, eval_k=4, subspace_k=6,
                    seed=99, solver=ScalingOptions(max_iter=200, tol=1e-7),
                )
            self.assertEqual(rep_cached["schema_version"], "hybrid_routing_scan.v1")
            self.assertEqual(rep_cached["routing_summary"]["edge_counts"], {"Full->Lin": 2, "Lin->Full": 2, "Lin->Lin": 1, "Full->Full": 1, "total": 6})
            self.assertTrue(rep_cached["nodes"][1]["used_cached_hybrid_scan"])
            self.assertFalse(rep_fresh["nodes"][1]["used_cached_hybrid_scan"])
            try:
                import tokenizers as _tok_mod  # noqa: F401
                self.assertIsNotNone(rep_cached["nodes"][1]["readout_alignment"])
            except ImportError:
                self.assertEqual(rep_cached["lm_head_alignment"]["status"], "skipped_missing_tokenizers")
            for ec, ef in zip(rep_cached["edges"], rep_fresh["edges"]):
                self.assertEqual((ec["family"], ec["src_layer"], ec["dst_layer"]), (ef["family"], ef["src_layer"], ef["dst_layer"]))
                for k, vc in ec.items():
                    if isinstance(vc, float):
                        self.assertAlmostEqual(vc, ef[k], places=10)
            full_dst_edges = [e for e in rep_cached["edges"] if e["dst_layer"] == 3]
            self.assertTrue(all(e["gate_enr"] is not None and e["indexer_q_enr"] is not None and e["indexer_k_enr"] is not None for e in full_dst_edges))

            # 3) Qwen3.5-like checkpoint WITHOUT indexer or gated Q, and --skip-lm-head
            q35_dir = _make_routing_checkpoint(tmp_path / "qwen35", qwen4=False, bf16=False)
            with redirect_stdout(io.StringIO()):
                rep35 = scan_routing.run_routing_scan(
                    q35_dir, top_k=4, eval_k=4, subspace_k=6,
                    seed=99, solver=ScalingOptions(max_iter=200, tol=1e-7), skip_lm_head=True,
                )
            self.assertEqual(rep35["lm_head_alignment"]["status"], "skipped_by_flag")
            self.assertEqual(rep35["routing_summary"]["edge_counts"]["total"], 6)
            full35_edges = [e for e in rep35["edges"] if e["dst_layer"] == 3]
            self.assertTrue(all(e["gate_enr"] is None and e["indexer_q_enr"] is None and e["indexer_k_enr"] is None for e in full35_edges))


if __name__ == "__main__":
    unittest.main()
