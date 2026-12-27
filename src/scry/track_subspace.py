# Depends on: argparse, json, pathlib, numpy, scry.__init__, scry.cli, scry.core, scry.subspace_tracking.
# Provides: `scry-track` CLI for static cross-layer residual subspace tracking.
import argparse
import json
from pathlib import Path

import numpy as np

from . import __version__
from .cli import parse_model_config, projection_loaders, query_weights
from .core import _writer_basis
from .subspace_tracking import track


def _sources(args, meta, load):
    if args.basis:
        if args.rank is not None:
            raise ValueError("--rank applies only to writer heads")
        return [np.load(path, allow_pickle=False) for path in args.basis], dict(files=list(map(str, args.basis)))
    if args.layer not in meta["full_attention_layers"]:
        raise ValueError("Writer source requires a full-attention --layer")
    heads = args.heads
    source = {}
    if args.scan:
        scan = json.loads(args.scan.read_text())
        if Path(scan["model_dir"]).resolve() != args.model_dir.resolve() or scan["config"] != meta:
            raise ValueError("Scan checkpoint path or layout mismatch")
        row, = [r for r in scan["layers"] if r["layer"] == args.layer]
        if row["evidence"]["status"] != "candidate":
            raise ValueError("Scan abstained on this layer")
        heads = row["evidence"]["candidate_heads"]
        source.update(scan=str(args.scan), unfinished_solves=row.get("unfinished_solves"))
    rank = 16 if args.rank is None else args.rank
    basis, info = _writer_basis(load(args.layer, "o_proj"), heads, meta["n_heads"], rank)
    return [basis], dict(**source, heads=heads, writer=info)


def run(args):
    meta = parse_model_config(args.model_dir)
    layers = meta["full_attention_layers"]
    if not layers or not -1 <= args.layer < meta["num_layers"]:
        raise ValueError("Expected a valid source depth and at least one full-attention layer")
    if args.include_mlp and meta["model_type"] == "qwen4_moe":
        raise ValueError("Dense MLP tracking does not cover MoE experts")
    load, load_mlp = projection_loaders(args.model_dir, meta)
    sources, origin = _sources(args, meta, load)

    def stream():
        for layer in layers:
            yield (layer, (query_weights(load(layer, "q_proj"), meta), load(layer, "k_proj"),
                           load(layer, "v_proj"), load(layer, "o_proj")),
                   load_mlp(layer) if args.include_mlp else None)

    result = track(sources, args.layer, meta["d_model"], meta["n_heads"], meta["n_kv_heads"],
                   stream(), cutoff=args.cutoff, fanout=args.fanout, capacity=args.capacity, hops=args.hops)
    return dict(**result, model_dir=str(args.model_dir.resolve()), config=meta, origin=origin,
                include_mlp=args.include_mlp, skipped_layers=sorted(set(range(meta["num_layers"]))-set(layers)))


def summary(report):
    origin = report["origin"]
    label = origin.get("files") or f"heads {origin['heads']}"
    roots = [node for node in report["nodes"].values() if not node["hops"]]
    yield f"Tracking {label} after L{roots[0]['after_layer']}, dimensions {[n['rank'] for n in roots]}"
    yield report["evidence"]
    for key, node in report["nodes"].items():
        if not node["hops"]:
            yield f"{key} read hits {node['read_layers']}   write hits {node['write_layers']}"
    yield "Layer   readers   writers   children   joins   (source-operation pairs)"
    for layer in report["layers"]:
        rows = layer["components"]
        yield (f"L{layer['layer']:<5} {sum(bool(r['signals']) for r in rows):7} "
               f"{sum(r['write_hit'] for r in rows):9} {sum('child' in r for r in rows):10} "
               f"{len(layer['convergence']):7}")
    yield f"Branching sources {len(report['branching'])}, skipped layers {report['skipped_layers']}"


def main():
    parser = argparse.ArgumentParser(prog="scry-track", description="Trace potential residual paths through full attention.")
    parser.add_argument("--version", action="version", version=f"scry {__version__}")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=-1, help="Source after this block (-1 for input)")
    seed = parser.add_mutually_exclusive_group(required=True)
    seed.add_argument("--heads", type=int, nargs="+", help="Zero-based O writer heads")
    seed.add_argument("--scan", type=Path, help="Use the selected O team in a saved scry scan JSON")
    seed.add_argument("--basis", type=Path, action="append", help="Repeat for independent D x r .npy sources")
    parser.add_argument("--rank", type=int, help="Maximum initial writer dimension (default 16)")
    parser.add_argument("--include-mlp", action="store_true")
    parser.add_argument("--cutoff", type=float, default=3.)
    parser.add_argument("--fanout", type=int, default=2)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = run(args)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    print(*summary(result), sep="\n")


if __name__ == "__main__":
    main()
