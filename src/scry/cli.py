# Depends on: __future__, json, pathlib, sys, time, numpy, scry.{attention_layout,core,depth_reuse,io_safetensors,modern_routing,norm_fold,scan_layers}.
# Provides: Model-agnostic zero-data CLI scanner (`run_scan`, `main`) for local Hugging Face safetensors Transformer and hybrid models.
"""Unified CLI: zero-data 3D tensor-geometry scanner (retrieval teams, KV masks, and cross-layer buses)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np


from .attention_layout import is_qwen4_moe, projection_loaders as _projection_loaders, qwen4_scope  # noqa: E402
from .io_safetensors import list_tensor_keys, load_tensor_f32  # noqa: E402
from .modern_routing import attach_modern_routing_summary, discover_checkpoint_layout, make_routing_loaders  # noqa: E402
from .norm_fold import effective_norm_scale, make_checkpoint_attn_norm_loader, make_checkpoint_norm_loader  # noqa: E402
from .core import ScalingOptions, build_kv_budget_mask  # noqa: E402
from .depth_reuse import compare_depths, compare_depths_conjugacy, conjugacy_fingerprint, fingerprint, probes, summary
from .scan_layers import query_weights, scan_edges, scan_layer  # noqa: E402


def parse_model_config(model_dir: Path) -> dict:
    """Parse config.json for dense, NoPE, or hybrid multimodal HF checkpoints."""
    cfg = json.loads((model_dir / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    qwen4 = is_qwen4_moe(cfg, tcfg)
    n_layers = int(tcfg["num_hidden_layers"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv = n_heads if tcfg.get("num_key_value_heads") is None else int(tcfg["num_key_value_heads"])
    d_model = int(tcfg["hidden_size"])
    if min(n_heads, n_kv, d_model) <= 0:
        raise ValueError("Head counts and hidden size must be positive")
    head_dim = int(tcfg.get("head_dim") or (d_model // n_heads))
    layer_types = tcfg.get("layer_types")
    full_layers = (
        [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        if layer_types
        else list(range(n_layers))
    )
    prefix = "model.language_model.layers" if "text_config" in cfg else "model.layers"
    nope_interval = tcfg.get("no_rope_layer_interval", 4 if tcfg.get("model_type") == "smollm3" else None)
    gated_q = qwen4 or bool(tcfg.get("attn_output_gate", False))
    mask = tcfg.get("no_rope_layers")
    if mask is not None and (len(mask) != n_layers or any(x not in (0, 1) for x in mask)):
        raise ValueError("Expected one binary no_rope_layers entry per layer")
    if layer_types is not None and (
        not isinstance(layer_types, list) or len(layer_types) != n_layers
        or any(t not in ("full_attention", "linear_attention", "sliding_attention") for t in layer_types)
    ):
        raise ValueError("Expected one known layer type per layer")
    rope = tcfg.get("rope_parameters")
    theta = tcfg.get("rope_theta")
    if (tcfg.get("model_type") == "llama" and isinstance(rope, dict)
            and rope.get("rope_type") == "default" and set(rope) <= {"rope_type", "rope_theta"}):
        theta = rope.get("rope_theta", theta)
        rope = None
    meta = {
        "model_type": cfg.get("model_type", "unknown"),
        "num_layers": n_layers,
        "full_attention_layers": full_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "d_model": d_model,
        "head_dim": head_dim,
        "layer_prefix": prefix,
        "attn_subpath": "self_attn",
        "mlp_subpath": "mlp",
        "no_rope_layer_interval": int(nope_interval) if nope_interval else None,
        "split_gated_q": gated_q,
        "fused_qkv": tcfg.get("model_type") == "phi3",
        "fused_gate_up": tcfg.get("model_type") == "phi3",
        "no_rope_layers": mask,
        "rope_theta": theta,
        "custom_rope": bool(qwen4 or tcfg.get("rope_scaling") or rope
                            or tcfg.get("partial_rotary_factor", 1) not in (None, 1)),
    }
    meta.update(discover_checkpoint_layout(list_tensor_keys(model_dir), cfg))
    return meta


def projection_loaders(model_dir, meta):
    return _projection_loaders(model_dir, meta, load_tensor_fn=load_tensor_f32)


def _retain_basis(bases, best, row, basis, layers, count, rank):
    """Retain full spans only for current leading writers. Copy narrow slices to free owners."""
    if not count or row["evidence"]["status"] != "candidate":
        return
    layer = row["layer"]
    bases[layer] = basis
    if layer != layers[-1]:
        best.append((row["o_m2"], layer))
        best.sort(key=lambda item: -item[0])
        if len(best) <= count:
            return
        _, layer = best.pop()
    bases[layer] = bases[layer][:, :rank].copy()


def run_scan(
    model_dir: Path,
    budget: float = 0.35,
    policy: str = "bidir_group",
    top_bus_sources: int = 3,
    subspace_k: int = 8,
    *,
    source_rank: int = 32,
    compare: bool = False,
    unit_composites: bool = False,
    include_mlp: bool = False,
    fold_attn_norms: bool = False,
    all_edges: bool = False,
    min_cliff_ratio: float = 1.0,
    min_team_size: int = 3,
    solver: ScalingOptions = ScalingOptions(),
    require_converged: bool = False,
    seed: int = 2026,
    reuse: bool = False,
    reuse_only: bool = False,
    reuse_threshold: float = 0.7,
    conjugacy: bool = False,
    lags: tuple[int, ...] = (),
    split_half_theta: float | None = None,
) -> dict:
    """Run one sequential scan. Supports raw O/Q, composite/unit OV/QK, push-pull signs, and MLP gauge."""
    t0 = time.time()
    meta = parse_model_config(model_dir)
    qwen4 = meta.get("model_type") == "qwen4_moe"
    if qwen4 and include_mlp:
        raise ValueError("Dense MLP scanning is unsupported for Qwen4 MoE experts")
    if qwen4:
        print("Qwen4 static projections only. Edges are candidates and KV estimates are hypothetical.")
    layers = meta["full_attention_layers"]
    if unit_composites and not compare:
        raise ValueError("unit_composites requires compare=True")
    if policy in ("composite_ov_qk", "early_hybrid") and not compare:
        raise ValueError(f"Policy {policy!r} requires compare=True")
    if policy == "unit_ov_qk" and not (compare and unit_composites):
        raise ValueError("Policy 'unit_ov_qk' requires compare=True and unit_composites=True")
    if lags and (meta["custom_rope"] or split_half_theta is None or not np.isfinite(split_half_theta)
                 or split_half_theta <= 0 or min(lags) < 0 or meta["head_dim"] % 2):
        raise ValueError("Lags require standard full-width split-half RoPE, nonnegative lags and explicit positive theta")
    if lags and meta.get("rope_theta") is not None and float(meta["rope_theta"]) != split_half_theta:
        raise ValueError("Requested theta differs from checkpoint rope_theta")
    if not layers or meta["n_heads"] < 4 or meta["n_kv_heads"] < 1 or meta["n_heads"] % meta["n_kv_heads"]:
        raise ValueError("Expected full attention with at least four heads and equal KV groups")
    if not (source_rank >= subspace_k >= 1 and top_bus_sources >= 0 and seed >= 0):
        raise ValueError("Require source rank >= pullback rank >= 1 and nonnegative source count and seed")
    if not (np.isfinite(min_cliff_ratio) and min_cliff_ratio >= 1 and 0 <= budget <= 1):
        raise ValueError("Require a finite cliff ratio >= 1 and budget in [0,1]")

    if not isinstance(min_team_size, int) or min_team_size < 1:
        raise ValueError("Minimum team size must be a positive integer")

    load, load_mlp = projection_loaders(model_dir, meta)
    load_mlp_norms = make_checkpoint_norm_loader(load_tensor_f32, model_dir, meta) if include_mlp else None
    load_attn_norms = make_checkpoint_attn_norm_loader(load_tensor_f32, model_dir, meta) if fold_attn_norms else None
    rloaders = make_routing_loaders(load_tensor_f32, model_dir, meta)
    v0 = None
    if rloaders["load_v_lambda"] is not None and 0 in layers:
        v0 = load(0, "v_proj")
        if fold_attn_norms and load_attn_norms is not None:
            an0 = load_attn_norms(0)
            if an0["pre_norm"] is not None:
                v0 = v0.astype(np.float64) * effective_norm_scale(an0["pre_norm"], gemma_unit_offset=an0["gemma_unit_offset"])[None, :]

    capture = None
    if reuse or reuse_only:
        if not 0 < reuse_threshold <= 1:
            raise ValueError("Reuse threshold must be in (0, 1]")
        signatures, conj_cores = {}, {}
        matrices = probes(meta["d_model"], seed)

        def capture(layer, q, k, v, wo):
            signatures[layer] = fingerprint(q, k, v, wo, meta["n_heads"], meta["n_kv_heads"], matrices)
            if conjugacy:
                conj_cores[layer] = conjugacy_fingerprint(q, k, v, wo, meta["n_heads"], meta["n_kv_heads"])

        def reuse_report():
            result = compare_depths(layers, signatures, reuse_threshold, seed, matrices[0].shape[1])
            if conjugacy:
                result["conjugacy"] = compare_depths_conjugacy(
                    layers, conj_cores, d_model=meta["d_model"], head_dim=meta["head_dim"], seed=seed
                )
            print(*summary(result), sep="\n", flush=True)
            return result

        if reuse_only:
            if compare or include_mlp or lags or all_edges or require_converged or policy != "bidir_group":
                raise ValueError("Use --reuse to combine reuse with other analyses")
            for layer in layers:
                capture(layer, query_weights(load(layer, "q_proj"), meta),
                        load(layer, "k_proj"), load(layer, "v_proj"), load(layer, "o_proj"))
            return dict(model_dir=str(model_dir), config=meta, reuse=reuse_report(),
                        elapsed_sec=round(time.time()-t0, 2))

    count = min(top_bus_sources, len(layers)-1)
    d = meta["d_model"]
    # Include the incoming wide basis while evicting and copying one narrow slice.
    basis_bytes = 8*d*((count+1)*min(d, source_rank) + (len(layers)-count)*min(d, subspace_k))
    if count and basis_bytes >= 36 * 1024**3:
        raise ValueError("Retained bases alone can exceed the 36 GiB job budget. Reduce ranks or sources.")
    rows, subspaces, best = [], {}, []
    for idx, layer in enumerate(layers):
        row, u_team = scan_layer(load, layer, meta, seed + 10*idx, source_rank if count else 0, subspace_k,
                                 compare, min_cliff_ratio, lags, split_half_theta,
                                 min_team_size=min_team_size, solver=solver,
                                 unit_composites=unit_composites,
                                 load_mlp=(load_mlp if include_mlp else None),
                                 load_mlp_norms=load_mlp_norms, capture=capture,
                                 fold_attn=fold_attn_norms, load_attn_norms=load_attn_norms,
                                 v0=v0, load_v_lambda=rloaders["load_v_lambda"],
                                 load_attn_gate=rloaders["load_attn_gate"])
        if require_converged and row["unfinished_solves"]:
            raise RuntimeError(f"L{layer} unfinished solves: {row['unfinished_solves']}")
        rows.append(row)
        _retain_basis(subspaces, best, row, u_team, layers, count, subspace_k)
        del u_team
        if row["unfinished_solves"]:
            print(f"Warning L{layer}: provisional scores, unfinished solves {row['unfinished_solves']}", flush=True)
        tag = f" {row['pos_type']}" if "pos_type" in row else ""
        print(
            f"[L{layer:02d}{tag}] O_M2={row['o_m2']:5.1f}x Q_M2={row['q_m2']:5.1f}x "
            f"O {row['evidence']['status']} ({row['cliff_ratio']:.2f}x)={row['evidence']['candidate_heads']}",
            flush=True,
        )

        if compare:
            prefix_c = "u" if unit_composites else ""
            for label, field, diff in ((f"{prefix_c}OV", "ov", "o_vs_ov"), (f"{prefix_c}QK", "qk", "q_vs_qk")):
                ev = row[field]["evidence"]
                m1 = row[field].get("m1_collapse")
                m1_s = f"{m1:5.1f}x" if m1 is not None else "  n/a"
                print(f"  {label} ({m1_s}) {ev['status']}={ev['candidate_heads']} "
                      f"raw set overlap={row[diff]['heads']['jaccard']:.2f}", flush=True)
            pp = row["ov_sign"]["push_pull_groups"]
            if pp:
                print(f"  push-pull GQA groups: {[(g['kv_group'], g['pos_heads'], g['neg_heads']) for g in pp]}", flush=True)
            if row["gqa_balance"]["wv_norm_bias_risk"] and not unit_composites:
                print(f"  note: GQA OV energy ratio={row['gqa_balance']['ov_group_energy_ratio']}x (consider --unit-composites)", flush=True)

    ranked = sorted(rows, key=lambda r: r["o_m2"], reverse=True)
    top_writers = ranked[:5]
    top_receivers = sorted(rows, key=lambda r: r["q_m2"], reverse=True)[:5]
    kv_mask = build_kv_budget_mask(rows, full_frac=budget, policy=policy)
    kv_mask["layer_indices"] = layers
    sources = [layer for _, layer in best]
    provisional = kv_mask["provisional_layers"]
    bus_map, tested = scan_edges(load, layers, sources, subspaces, meta, subspace_k, all_edges)
    report = _summary(top_writers, top_receivers, kv_mask, budget, policy, rows=rows, compare=compare, include_mlp=include_mlp)
    attach_modern_routing_summary(report, rows, load_tensor_f32, model_dir, list_tensor_keys(model_dir))
    if reuse:
        report['reuse'] = reuse_report()
    report.update(
        model_dir=str(model_dir), config=meta, elapsed_sec=round(time.time()-t0, 2), layers=rows,
        cross_layer_buses=bus_map,
        scan={"compare": compare, "unit_composites": unit_composites, "include_mlp": include_mlp,
              "fold_attn_norms": fold_attn_norms, "source_rank": source_rank, "pullback_rank": subspace_k,
              "solver": vars(solver).copy(), "require_converged": require_converged,
              "all_converged": all(not r["unfinished_solves"] for r in rows),
              "provisional_by_projection": {
                  label: [r["layer"] for r in rows if any(s.startswith(label+".") for s in r["unfinished_solves"])]
                  for label in (("o","q","ov","qk") if compare else ("o","q"))},
              "provisional_ranking_layers": provisional,
              "min_cliff_ratio": min_cliff_ratio, "min_team_size": min_team_size,
              "seed": seed, "edge_source": "original_o",
              "sources": sources, "all_edges": all_edges, "tested_edges": tested,
              "possible_edges": len(layers)*(len(layers)-1)//2,
              "untested_sources": [i for i in layers[:-1] if i not in sources]},
    )
    if qwen4:
        report["scan"]["scope"] = qwen4_scope()
    return report


def _summary(top_writers, top_receivers, kv_mask, budget, policy, *, rows=(), compare=False, include_mlp=False):
    print("\n=== Top Writers (O_M2) ===", flush=True)
    for r in top_writers:
        print(f"  L{r['layer']:02d}: O_M2={r['o_m2']:5.1f}x {r['evidence']['status']} "
              f"team={r['evidence']['candidate_heads']}", flush=True)
    print("=== Top Receivers (Q_M2) ===", flush=True)
    for r in top_receivers:
        print(f"  L{r['layer']:02d}: Q_M2={r['q_m2']:5.1f}x", flush=True)
    print(
        f"=== KV Mask ({policy} @ {budget*100:.0f}%): "
        f"{kv_mask['n_full_groups']}/{kv_mask['total_groups']} full groups "
        f"(mem@4K={kv_mask['mem_frac_4k']*100:.1f}%, mem@16K={kv_mask['mem_frac_16k']*100:.1f}%) ===",
        flush=True,
    )
    out = {
        "top_writers": [{"layer": r["layer"], "o_m2": r["o_m2"], "team": r["evidence"]["candidate_heads"],
                         "status": r["evidence"]["status"]} for r in top_writers],
        "top_receivers": [{"layer": r["layer"], "q_m2": r["q_m2"]} for r in top_receivers],
        "kv_budget": kv_mask,
    }
    if compare:
        pp_layers = [{"layer": r["layer"], "groups": r["ov_sign"]["push_pull_groups"]}
                     for r in rows if r.get("ov_sign", {}).get("push_pull_groups")]
        bias_layers = [r["layer"] for r in rows if r.get("gqa_balance", {}).get("wv_norm_bias_risk")]
        out["push_pull_layers"] = pp_layers
        out["wv_norm_bias_layers"] = bias_layers
        if pp_layers:
            print(f"=== Push-Pull GQA Layers ({len(pp_layers)}): {[x['layer'] for x in pp_layers]} ===", flush=True)
        if bias_layers:
            print(f"=== GQA W_V-Norm Bias Risk Layers ({len(bias_layers)}): {bias_layers} ===", flush=True)
    if include_mlp:
        mlp_top = sorted([r for r in rows if "mlp" in r], key=lambda r: r["mlp"]["trilinear_gini"], reverse=True)[:5]
        out["top_mlp_layers"] = [{"layer": r["layer"], "trilinear_gini": r["mlp"]["trilinear_gini"],
                                  "nuclear_mass": r["mlp"]["nuclear_mass"],
                                  "imbalance_median": r["mlp"]["raw_imbalance_median"]} for r in mlp_top]
        print("=== Top Balanced MLP Concentration (trilinear_gini) ===", flush=True)
        for m in out["top_mlp_layers"]:
            print(f"  L{m['layer']:02d}: gini={m['trilinear_gini']:.4f} mass={m['nuclear_mass']:.1f} imbal={m['imbalance_median']:.3f}", flush=True)
    return out


def _functional(args):
    from .functional_compare import Checkpoint, run_pair

    def checkpoint(path):
        meta = parse_model_config(path)
        return Checkpoint(path, meta, (*projection_loaders(path, meta), load_tensor_f32))

    model = checkpoint(args.model_dir)
    donor = checkpoint(args.donor_model_dir) if args.donor_model_dir else model
    return run_pair(model, donor, args.functional, args.seed, args.token_ids)


def main() -> None:
    from . import circuit_cli
    from .options import parse_args
    parser, args = parse_args()
    if args.loop or args.bus_equivariance or args.recurrence or args.checkpoints or args.functional or args.circuit is not None:
        try:
            if args.recurrence:
                from .recurrence_scan import scan_checkpoint_recurrence
                result = scan_checkpoint_recurrence(
                    args.model_dir, window_size=args.window_size, subspace_rank=args.subspace_rank,
                    include_mlp=(not args.no_mlp_stein),
                )
            elif args.bus_equivariance:
                from .bus_equivariance import scan_checkpoint_bus_equivariance
                result = scan_checkpoint_bus_equivariance(args.model_dir)
            elif args.loop:
                from .loop_scan import run
                if args.out and args.out.exists():
                    parser.error(f"Choose a fresh output path: {args.out}")
                result = run(args.model_dir, args.token_ids)
            elif args.checkpoints:
                from .checkpoint_diff import run
                from .checkpoint_view import render
                for path in (args.out, args.heatmap):
                    if path and path.exists():
                        parser.error(f"Choose a fresh output path: {path}")
                result = run(args, parse_model_config, projection_loaders)
                if args.heatmap:
                    args.heatmap.parent.mkdir(parents=True, exist_ok=True)
                    with args.heatmap.open("x") as page:
                        page.write(render(result))
            elif args.functional:
                result = _functional(args)
            else:
                meta = parse_model_config(args.model_dir)
                result = circuit_cli.run(args, meta, projection_loaders(args.model_dir, meta))
            payload = json.dumps(result, indent=2, allow_nan=False)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x" if args.checkpoints or args.loop else "w") as output:
                    output.write(payload + "\n")
            else:
                print(payload)
        except (KeyError, ValueError, OSError, FloatingPointError) as exc:
            parser.error(str(exc))
        return
    unit_comp = bool(args.unit_composites or args.policy == "unit_ov_qk")
    compare = bool(args.compare or unit_comp or args.policy in ("composite_ov_qk", "unit_ov_qk", "early_hybrid"))
    report = run_scan(args.model_dir, args.budget, args.policy, args.top_bus_sources, args.pullback_rank,
                      solver=ScalingOptions(args.max_iter, args.tol), require_converged=args.require_converged,
                      source_rank=args.source_rank, compare=compare, unit_composites=unit_comp,
                      include_mlp=args.include_mlp, fold_attn_norms=args.fold_attn_norms,
                      all_edges=args.all_edges,
                      min_cliff_ratio=args.min_cliff_ratio, min_team_size=args.min_team_size,
                      reuse=args.reuse, reuse_only=args.reuse_only,
                      reuse_threshold=0.7 if args.reuse_threshold is None else args.reuse_threshold,
                      conjugacy=args.conjugacy,
                      seed=args.seed, lags=tuple(args.lags),
                      split_half_theta=args.split_half_theta)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
