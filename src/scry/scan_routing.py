# Depends on: __future__, argparse, gc, json, pathlib, sys, time, typing, warnings, numpy, scry.{__init__,core,hybrid_geometry,hybrid_routing,scan_hybrid}.
# Provides: pure-CPU two-pass streaming CLI scanner extracting the complete directed cross-layer routing graph of hybrid DeltaNet + Full-Attention checkpoints.
"""Pure-CPU two-pass streaming Full-Graph Cross-Layer Routing Scanner for hybrid HuggingFace checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Sequence
import warnings

import numpy as np


from .hybrid_geometry import analyze_gated_deltanet_layer, analyze_readout_alignment  # noqa: E402
from .hybrid_routing import (  # noqa: E402
    compute_routing_summary,
    extract_full_attn_subspace,
    extract_linear_bus_subspaces,
    score_edges_into_full_dst,
    score_edges_into_linear_dst,
)
from .scan_hybrid import TensorStore, _peak_rss_mb, build_lm_head_bases, parse_hybrid_config  # noqa: E402
from . import __version__
from .core import ScalingOptions  # noqa: E402


def _validate_scan_config(doc: dict, meta: dict, model_dir: Path | None) -> None:
    """Validate --hybrid-scan config architecture and warn on model_dir/revision mismatch."""
    cfg = doc.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("--hybrid-scan is missing a valid 'config' dictionary")
    int_keys = (
        "d_model", "num_layers", "linear_num_value_heads", "linear_num_key_heads",
        "linear_key_head_dim", "linear_value_head_dim",
    )
    for key in int_keys:
        if key not in cfg or int(cfg[key]) != int(meta[key]):
            raise ValueError(f"--hybrid-scan config.{key}={cfg.get(key)!r} != model config {meta[key]!r}")
    cfg_lin = cfg.get("linear_layers")
    if not isinstance(cfg_lin, list) or [int(x) for x in cfg_lin] != [int(x) for x in meta["linear_layers"]]:
        raise ValueError("--hybrid-scan config.linear_layers does not match --model-dir config.json")
    scan_dir = doc.get("model_dir")
    if model_dir is not None and isinstance(scan_dir, str) and scan_dir:
        if Path(scan_dir).resolve() != Path(model_dir).resolve():
            warnings.warn(
                f"--hybrid-scan model_dir ({scan_dir}) differs from --model-dir ({model_dir}); "
                "proceeding only because architecture dimensions match.",
                UserWarning, stacklevel=3,
            )


def _validate_linear_row(layer: int, row: dict, meta: dict) -> None:
    """Validate every dimension and per-head vector length of one cached linear layer row."""
    d_model, n_v, n_k = int(meta["d_model"]), int(meta["linear_num_value_heads"]), int(meta["linear_num_key_heads"])
    if (int(row.get("d_model", -1)) != d_model or int(row.get("n_v_heads", -1)) != n_v
            or int(row.get("n_k_heads", -1)) != n_k):
        raise ValueError(f"--hybrid-scan layer {layer} dimensions do not match --model-dir config.json")
    if "d_k" in row and int(row["d_k"]) != int(meta["linear_key_head_dim"]):
        raise ValueError(f"--hybrid-scan layer {layer} d_k mismatch")
    if "d_v" in row and int(row["d_v"]) != int(meta["linear_value_head_dim"]):
        raise ValueError(f"--hybrid-scan layer {layer} d_v mismatch")
    for field in ("head_bus_score", "o_frob", "ov_frob"):
        vals = row.get(field)
        if not isinstance(vals, list) or len(vals) != n_v:
            raise ValueError(f"--hybrid-scan layer {layer} field {field!r} must have length {n_v}")
    decay = row.get("decay")
    if not isinstance(decay, dict):
        raise ValueError(f"--hybrid-scan layer {layer} missing 'decay' dictionary")
    for field in ("survival_6tok", "half_life_tokens"):
        vals = decay.get(field)
        if not isinstance(vals, list) or len(vals) != n_v:
            raise ValueError(f"--hybrid-scan layer {layer} decay.{field} must have length {n_v}")
    conv = row.get("conv1d")
    if conv is not None:
        v_hist = conv.get("v_history_energy_frac") if isinstance(conv, dict) else None
        if not isinstance(v_hist, list) or len(v_hist) != n_v:
            raise ValueError(f"--hybrid-scan layer {layer} conv1d.v_history_energy_frac must have length {n_v}")
    for opt_field in ("a_frob", "b_frob"):
        vals = row.get(opt_field)
        if vals is not None and (not isinstance(vals, list) or len(vals) != n_v):
            raise ValueError(f"--hybrid-scan layer {layer} field {opt_field!r} must have length {n_v}")


def _load_cached_linear_scan(scan_path: Path, meta: dict, model_dir: Path | None = None) -> dict[int, dict]:
    """Load saved scan_hybrid.py JSON and validate config + every linear layer row against checkpoint meta."""
    doc = json.loads(scan_path.read_text())
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in --hybrid-scan {scan_path}")
    _validate_scan_config(doc, meta, model_dir)
    rows = doc.get("linear_layers")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No linear_layers found in --hybrid-scan {scan_path}")
    by_layer: dict[int, dict] = {}
    for idx, r in enumerate(rows):
        if not isinstance(r, dict) or "layer" not in r:
            raise ValueError(f"--hybrid-scan linear_layers[{idx}] must be a layer dict with 'layer'")
        layer = int(r["layer"])
        if layer in by_layer:
            raise ValueError(f"--hybrid-scan contains duplicate linear layer {layer}")
        by_layer[layer] = r
    expected = {int(l) for l in meta["linear_layers"]}
    if set(by_layer) != expected:
        raise ValueError(
            f"--hybrid-scan linear_layers mismatch: missing={sorted(expected - set(by_layer))}, "
            f"extra={sorted(set(by_layer) - expected)}"
        )
    for layer, row in sorted(by_layer.items()):
        _validate_linear_row(layer, row, meta)
    return by_layer


def _summarize_readout(
    raw_align: dict, primary_heads: Sequence[int], ctrl_heads: Sequence[int] | None = None,
) -> dict:
    """Compress per-head readout alignment into layer, active-team, and control means."""
    groups = {}
    for name, g in raw_align["groups"].items():
        he = np.asarray(g["head_enrichment"], dtype=np.float64)
        entry = {
            "layer_enrichment": float(g["layer_enrichment"]),
            "active_mean_enrichment": float(np.mean(he[list(primary_heads)])) if primary_heads else 0.0,
        }
        if ctrl_heads:
            entry["ctrl_mean_enrichment"] = float(np.mean(he[list(ctrl_heads)]))
        groups[name] = entry
    contrasts = {k: {"layer_ratio": v["layer_ratio"]} for k, v in raw_align.get("contrasts", {}).items()}
    return {"groups": groups, "contrasts": contrasts}


def _extract_linear_node(
    layer: int, idx: int, store: TensorStore, meta: dict, cached_row: dict | None,
    lm_bases: dict[str, np.ndarray], *, top_k: int, subspace_k: int, seed: int, solver: ScalingOptions,
) -> tuple[dict, dict]:
    """Pass-1 writer extraction for a single linear-attention layer (streaming 1 layer at a time)."""
    lp = f"{meta['layer_prefix']}.{layer}.linear_attn."
    n_k, d_k = meta["linear_num_key_heads"], meta["linear_key_head_dim"]
    n_v, d_v = meta["linear_num_value_heads"], meta["linear_value_head_dim"]
    w_o = store.load_f64(lp + "out_proj.weight")

    if cached_row is not None:
        row = cached_row
    else:
        w_qkv = store.load_f64(lp + "in_proj_qkv.weight")
        a_log, dt_bias = store.load_f64(lp + "A_log"), store.load_f64(lp + "dt_bias")
        opt = lambda s: store.load_f64(lp + s) if store.has_key(lp + s) else None
        conv, w_z, w_a, w_b = opt("conv1d.weight"), opt("in_proj_z.weight"), opt("in_proj_a.weight"), opt("in_proj_b.weight")
        row, _ = analyze_gated_deltanet_layer(
            w_qkv, w_o, a_log, dt_bias, n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v,
            conv_weight=conv, w_z=w_z, w_a=w_a, w_b=w_b,
            subspace_k=0, seed=seed + 10 * idx, solver=solver,
        )
        del w_qkv, a_log, dt_bias, conv, w_z, w_a, w_b

    conv_hist = row["conv1d"]["v_history_energy_frac"] if row.get("conv1d") else None
    u_bus, u_ctrl, cap = extract_linear_bus_subspaces(
        w_o, None, row["head_bus_score"], row["o_frob"], row["decay"]["survival_6tok"], row["ov_frob"],
        n_v, top_k=top_k, subspace_k=subspace_k, n_k_heads=n_k,
        half_life_tokens=row["decay"]["half_life_tokens"], conv_v_hist=conv_hist,
        a_frob=row.get("a_frob"), b_frob=row.get("b_frob"),
    )
    readout = (
        _summarize_readout(analyze_readout_alignment(w_o, n_v, lm_bases), cap["bus_heads"], cap["ctrl_heads"])
        if lm_bases else None
    )
    del w_o
    node = {
        "layer": layer, "layer_type": "linear_attention",
        "used_cached_hybrid_scan": cached_row is not None,
        "capacity": cap, "readout_alignment": readout,
    }
    writer = {"layer": layer, "layer_type": "linear_attention", "u_primary": u_bus, "u_ctrl": u_ctrl, "u_all": None}
    return node, writer


def _extract_full_node(
    layer: int, store: TensorStore, meta: dict, lm_bases: dict[str, np.ndarray], *,
    subspace_k: int, seed: int, solver: ScalingOptions,
) -> tuple[dict, dict]:
    """Pass-1 writer extraction for a single full-attention layer."""
    sp = f"{meta['layer_prefix']}.{layer}.self_attn."
    w_o = store.load_f64(sp + "o_proj.weight")
    w_v = store.load_f64(sp + "v_proj.weight")
    u_team, u_all, team_heads, fmeta = extract_full_attn_subspace(
        w_o, w_v, meta["n_heads"], meta["n_kv_heads"], subspace_k=subspace_k, seed=seed + 10 * layer, solver=solver,
    )
    readout = (
        _summarize_readout(analyze_readout_alignment(w_o, meta["n_heads"], lm_bases), team_heads)
        if lm_bases else None
    )
    del w_o, w_v
    node = {
        "layer": layer, "layer_type": "full_attention",
        "team_heads": team_heads, "capacity": fmeta, "readout_alignment": readout,
    }
    writer = {"layer": layer, "layer_type": "full_attention", "u_primary": u_team, "u_ctrl": None, "u_all": u_all}
    return node, writer


def _pass1_writers(
    store: TensorStore, meta: dict, cached_linear: dict[int, dict] | None, lm_bases: dict[str, np.ndarray], *,
    top_k: int, subspace_k: int, seed: int, solver: ScalingOptions,
) -> tuple[list[dict], dict[int, dict]]:
    """Stream Pass 1 over all layers, keeping only compact (D, <=16) writer bases in RAM."""
    lin_set = set(meta["linear_layers"])
    nodes: list[dict] = []
    writers: dict[int, dict] = {}
    lin_idx = 0
    for layer in range(meta["num_layers"]):
        if layer in lin_set:
            cached = cached_linear[layer] if cached_linear is not None else None
            node, writer = _extract_linear_node(
                layer, lin_idx, store, meta, cached, lm_bases,
                top_k=top_k, subspace_k=subspace_k, seed=seed, solver=solver,
            )
            lin_idx += 1
        else:
            node, writer = _extract_full_node(
                layer, store, meta, lm_bases, subspace_k=subspace_k, seed=seed, solver=solver,
            )
        nodes.append(node)
        writers[layer] = writer
    gc.collect()
    return nodes, writers


def _pass2_readers(
    store: TensorStore, meta: dict, nodes: Sequence[dict], writers: dict[int, dict], *, eval_k: int,
) -> list[dict]:
    """Stream Pass 2 over destination layers 1..L-1, loading one destination layer at a time."""
    node_by_layer = {int(n["layer"]): n for n in nodes}
    lin_set = set(meta["linear_layers"])
    p = meta["layer_prefix"]
    edges: list[dict] = []
    for dst in range(1, meta["num_layers"]):
        upstream = [writers[s] for s in range(dst)]
        if dst in lin_set:
            lp = f"{p}.{dst}.linear_attn."
            w_qkv = store.load_f64(lp + "in_proj_qkv.weight")
            opt = lambda s: store.load_f64(lp + s) if store.has_key(lp + s) else None
            w_z, w_a, w_b = opt("in_proj_z.weight"), opt("in_proj_a.weight"), opt("in_proj_b.weight")
            cap = node_by_layer[dst]["capacity"]
            step_edges = score_edges_into_linear_dst(
                dst, upstream, w_qkv,
                n_k_heads=meta["linear_num_key_heads"], d_k=meta["linear_key_head_dim"],
                n_v_heads=meta["linear_num_value_heads"], d_v=meta["linear_value_head_dim"],
                bus_heads=cap["bus_heads"], k_bus_heads=cap["k_bus_heads"],
                w_z=w_z, w_a=w_a, w_b=w_b, u_dst_write=writers[dst]["u_primary"], eval_k=eval_k,
            )
            del w_qkv, w_z, w_a, w_b
        else:
            sp = f"{p}.{dst}.self_attn."
            w_q_full = store.load_f64(sp + "q_proj.weight")
            w_k, w_v = store.load_f64(sp + "k_proj.weight"), store.load_f64(sp + "v_proj.weight")
            idx_key = sp + "indexer.index_qk_proj.weight"
            w_idx = store.load_f64(idx_key) if store.has_key(idx_key) else None
            step_edges = score_edges_into_full_dst(
                dst, upstream, w_q_full, w_k, w_v,
                n_heads=meta["n_heads"], n_kv_heads=meta["n_kv_heads"], head_dim=meta["head_dim"],
                split_gated_q=meta["split_gated_q"], dst_team_heads=node_by_layer[dst]["team_heads"],
                w_index_qk=w_idx, indexer_n_heads=meta["indexer_n_heads"],
                indexer_kv_heads=meta["indexer_kv_heads"], indexer_head_dim=meta["indexer_head_dim"],
                u_dst_write=writers[dst]["u_primary"], eval_k=eval_k,
            )
            del w_q_full, w_k, w_v, w_idx
        edges.extend(step_edges)
    gc.collect()
    return edges


def _print_report_summary(report: dict) -> None:
    """Print top-10 directed edges per family and top linear layers by bridge/highway scores."""
    tm = report["timing_and_memory"]
    print(f"\nRouting scan complete: {tm['total_wall_sec']:.2f}s, peak_rss={tm['peak_rss_mb']:.1f} MB", flush=True)
    for stage, info in tm["stages"].items():
        print(f"  stage[{stage}]: {info['wall_sec']:.2f}s, peak_rss={info['peak_rss_mb']:.1f} MB", flush=True)

    summary = report["routing_summary"]
    for fam in ("Full->Lin", "Lin->Full", "Lin->Lin"):
        print(f"\nTop 10 {fam} edges:", flush=True)
        for e in summary["top_edges"][fam][:10]:
            if fam in ("Full->Lin", "Lin->Lin"):
                ctrl = f" vs_ctrl={e['v_bus8_vs_ctrl']:.2f}x" if e.get("v_bus8_vs_ctrl") is not None else ""
                print(f"  L{e['src_layer']:02d}->L{e['dst_layer']:02d}  v_bus8={e['v_bus8_enr']:6.2f}x "
                      f"k_bus8={e['k_bus8_enr']:5.2f}x q_bus8={e['q_bus8_enr']:5.2f}x{ctrl}", flush=True)
            else:
                ctrl = f" q_vs_ctrl={e['q_bus_vs_ctrl_ratio']:.2f}x" if e.get("q_bus_vs_ctrl_ratio") is not None else ""
                gate = f" gate={e['gate_enr']:.2f}x" if e.get("gate_enr") is not None else ""
                print(f"  L{e['src_layer']:02d}->L{e['dst_layer']:02d}  q={e['q_enr']:6.2f}x "
                      f"v={e['v_enr']:5.2f}x k={e['k_enr']:5.2f}x{gate}{ctrl}", flush=True)

    print("\nTop 10 linear layers by bridge_full_to_full:", flush=True)
    for r in summary["ranking_by_bridge_full_to_full"][:10]:
        print(f"  L{r['layer']:02d}  bridge={r['bridge_full_to_full']:6.2f}  local={r['bridge_local']:6.2f}  "
              f"in_Fv={r['in_from_full_v_max']:5.2f}x  out_Fq={r['out_to_full_q_max']:5.2f}x  "
              f"highway={r['highway_flow']:7.2f}  hl_max={r['hl_max']:5.1f}", flush=True)

    print("\nTop 10 linear layers by highway_flow:", flush=True)
    for r in summary["ranking_by_highway_flow"][:10]:
        print(f"  L{r['layer']:02d}  highway={r['highway_flow']:7.2f}  bridge={r['bridge_full_to_full']:6.2f}  "
              f"in_Fv={r['in_from_full_v_max']:5.2f}x  out_Fq={r['out_to_full_q_max']:5.2f}x  "
              f"hl_max={r['hl_max']:5.1f}", flush=True)


def run_routing_scan(
    model_dir: Path, *, hybrid_scan_path: Path | None = None,
    top_k: int = 8, eval_k: int = 8, subspace_k: int = 16,
    seed: int = 2026, solver: ScalingOptions = ScalingOptions(), skip_lm_head: bool = False,
) -> dict:
    """Execute memory-safe two-pass streaming cross-layer routing scan and return JSON report."""
    if int(top_k) <= 0 or int(eval_k) <= 0 or int(subspace_k) <= 0:
        raise ValueError(f"top_k, eval_k, and subspace_k must be positive (got {top_k}, {eval_k}, {subspace_k})")
    t_total = time.time()
    stages: dict[str, dict] = {}
    store = TensorStore(model_dir)
    meta = parse_hybrid_config(model_dir, store)
    cached_linear = _load_cached_linear_scan(hybrid_scan_path, meta, model_dir) if hybrid_scan_path is not None else None

    t0 = time.time()
    lm_bases, lm_meta = ({}, {"status": "skipped_by_flag"}) if skip_lm_head else build_lm_head_bases(model_dir, store, meta["lm_head_key"])
    stages["init_and_lm_head"] = {"wall_sec": round(time.time() - t0, 3), "peak_rss_mb": round(_peak_rss_mb(), 2)}

    t1 = time.time()
    nodes, writers = _pass1_writers(
        store, meta, cached_linear, lm_bases, top_k=top_k, subspace_k=subspace_k, seed=seed, solver=solver,
    )
    stages["pass1_writers"] = {"wall_sec": round(time.time() - t1, 3), "peak_rss_mb": round(_peak_rss_mb(), 2)}
    print(f"[Pass 1 writers] {len(nodes)} layers in {stages['pass1_writers']['wall_sec']:.2f}s "
          f"(peak_rss={stages['pass1_writers']['peak_rss_mb']:.1f} MB)", flush=True)

    t2 = time.time()
    edges = _pass2_readers(store, meta, nodes, writers, eval_k=eval_k)
    stages["pass2_readers"] = {"wall_sec": round(time.time() - t2, 3), "peak_rss_mb": round(_peak_rss_mb(), 2)}
    print(f"[Pass 2 readers] {len(edges)} directed edges in {stages['pass2_readers']['wall_sec']:.2f}s "
          f"(peak_rss={stages['pass2_readers']['peak_rss_mb']:.1f} MB)", flush=True)

    summary = compute_routing_summary(nodes, edges)
    report = {
        "schema_version": "hybrid_routing_scan.v1",
        "model_dir": str(model_dir),
        "hybrid_scan_source": str(hybrid_scan_path) if hybrid_scan_path is not None else None,
        "config": meta,
        "lm_head_alignment": lm_meta,
        "params": {"top_k": int(top_k), "eval_k": int(eval_k), "subspace_k": int(subspace_k), "seed": int(seed)},
        "nodes": nodes,
        "edges": edges,
        "routing_summary": summary,
        "timing_and_memory": {
            "total_wall_sec": round(time.time() - t_total, 3),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
            "stages": stages,
        },
    }
    _print_report_summary(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="scry-routing", description="Two-pass streaming Full-Graph Cross-Layer Routing Scanner.")
    parser.add_argument("--version", action="version", version=f"scry {__version__}")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--hybrid-scan", type=Path, default=None, help="Optional saved scan_hybrid.py JSON")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--eval-k", type=int, default=8)
    parser.add_argument("--subspace-k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-iter", type=int, default=ScalingOptions().max_iter)
    parser.add_argument("--tol", type=float, default=ScalingOptions().tol)
    parser.add_argument("--skip-lm-head", action="store_true")
    args = parser.parse_args()
    report = run_routing_scan(
        args.model_dir, hybrid_scan_path=args.hybrid_scan,
        top_k=args.top_k, eval_k=args.eval_k, subspace_k=args.subspace_k,
        seed=args.seed, solver=ScalingOptions(args.max_iter, args.tol), skip_lm_head=args.skip_lm_head,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"Saved routing report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
