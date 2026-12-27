# Depends on: numpy, pathlib, scry.circuit_graph, scry.functional_compare, scry.scan_layers, scry.subspace_tracking.
# Provides: scry checkpoint adapters and CLI options for the NumPy circuit graph extractor.
from pathlib import Path

import numpy as np

from .circuit_graph import Component, Search, extract, seed_basis, signature
from .functional_compare import selector
from .scan_layers import query_weights
from .subspace_tracking import _operations, orthogonalize


def options(parser, mode):
    mode.add_argument("--circuit", metavar="COMPONENT", help="Extract candidates around 7:head=0 or 7:mlp")
    group = parser.add_argument_group("candidate circuits")
    group.add_argument("--direction", choices=("upstream", "downstream"))
    group.add_argument("--max-depth", type=int, help="Maximum edges from seed (default 2)")
    group.add_argument("--min-strength", type=float, help="Minimum projected composition (default 3)")
    group.add_argument("--max-components", type=int, help="Includes seed (default 32)")
    group.add_argument("--paths", choices=("attention", "mlp", "mixed"))
    group.add_argument("--pathways", choices=("all", "shared", "exclusive"))
    group.add_argument("--reference", help="Component whose reachability defines sharing")
    group.add_argument("--basis", type=Path, help="Fixed D x r residual signal (.npy)")
    group.add_argument("--rank", type=int, help="Estimated seed signal rank (default 8)")


def component_id(text, meta, search):
    layer, kind, heads = selector(text, meta)
    if layer not in meta["full_attention_layers"]:
        raise ValueError("Circuit requires a full-attention layer")
    if kind == "block" or len(heads) > 1:
        raise ValueError("Select one head or one dense MLP")
    family = "mlp" if kind == "mlp" else "attention"
    if search.paths not in ("mixed", family):
        raise ValueError("Seed and reference must match --paths")
    return layer, f"{layer}:mlp" if kind == "mlp" else f"{layer}:head={heads[0]}"


def operations(layer, meta, loaders, paths):
    load, load_mlp = loaders
    if paths != "mlp":
        weights = (query_weights(load(layer, "q_proj"), meta), load(layer, "k_proj"),
                   load(layer, "v_proj"), load(layer, "o_proj"))
        for op, reads, output in _operations(weights, meta["n_heads"], meta["n_kv_heads"]):
            info = dict(id=f"{layer}:head={op['head']}", layer=layer, kind="attention", **op)
            yield info, reads, output
        del weights, reads, output
    if paths != "attention":
        gate, up, down = load_mlp(layer)
        if gate.shape != up.shape or up.shape != down.T.shape or gate.shape[1] != meta["d_model"]:
            raise ValueError("Inconsistent dense MLP projections")
        yield dict(id=f"{layer}:mlp", layer=layer, kind="mlp"), dict(gate=gate, up=up), down


def check_budget(count, rank, workspace_elements):
    if rank < 1:
        raise ValueError("Expected positive signal rank")
    if count * rank**2 * 8 > 4 * 1024**3:
        raise ValueError("Projected signatures exceed 4 GiB. Reduce signal rank.")
    if workspace_elements * 8 > 4 * 1024**3:
        raise ValueError("Estimated basis workspace exceeds 4 GiB. Reduce signal rank or basis size.")


def signal(args, meta, loaders, layer, root, direction, count):
    width = meta["d_model"]
    if args.basis:
        if args.rank is not None:
            raise ValueError("--rank applies only to estimated signals")
        raw = np.load(args.basis, allow_pickle=False, mmap_mode="r")
        if not isinstance(raw, np.ndarray) or raw.ndim != 2 or raw.shape[0] != width:
            raise ValueError(f"Expected a [{width}, rank] .npy basis")
        check_budget(count, min(raw.shape), 8 * raw.size)
        basis = orthogonalize(raw, width)
        return basis, dict(file=str(args.basis.resolve()), rank=basis.shape[1])
    family = "mlp" if root.endswith(":mlp") else "attention"
    rank = 8 if args.rank is None else args.rank
    limit = width if family == "mlp" else meta["head_dim"] * (1 if direction == "downstream" else 3)
    effective = min(width, limit, rank)
    sketch = min(width, effective + 8)
    check_budget(count, effective, 8 * width * sketch)
    for info, reads, output in operations(layer, meta, loaders, family):
        if info["id"] == root:
            weights = [output.T] if direction == "downstream" else list(reads.values())
            rows = sum(len(w) for w in weights)
            check_budget(count, effective, 8 * (width + rows) * sketch)
            basis = seed_basis(weights, width, effective, args.seed)
            return basis, dict(source="write" if direction == "downstream" else "read",
                               seed=args.seed, requested_rank=rank, rank=basis.shape[1])
    raise ValueError("Missing seed")


def profile(layer, meta, loaders, paths, basis):
    for info, reads, output in operations(layer, meta, loaders, paths):
        yield info["id"], Component(info, {k: signature(w, basis) for k, w in reads.items()},
                                    signature(output.T, basis))


def run(args, meta, loaders):
    search = Search(**{k: v for k, v in vars(args).items() if k in vars(Search()) and v is not None})
    layer, root = component_id(args.circuit, meta, search)
    ref_layer, reference = component_id(args.reference, meta, search) if args.reference else (layer, None)
    if reference == root or (search.pathways != "all" and reference is None):
        raise ValueError("Choose a distinct --reference for pathway comparisons")
    if meta["n_heads"] % meta["n_kv_heads"]:
        raise ValueError("Expected evenly grouped KV heads")
    if search.paths != "attention" and meta["model_type"] == "qwen4_moe":
        raise ValueError("Use --paths attention for MoE checkpoints")
    layers = [i for i in meta["full_attention_layers"]
              if (i >= min(layer, ref_layer) if search.direction == "downstream"
                  else i <= max(layer, ref_layer))]
    per_layer = (4 * meta["n_heads"] if search.paths != "mlp" else 0) + (3 if search.paths != "attention" else 0)
    basis, origin = signal(args, meta, loaders, layer, root, search.direction, len(layers) * per_layer)
    nodes = {}
    for i in layers:
        nodes.update(profile(i, meta, loaders, search.paths, basis))
    graph = extract(nodes, root, search, reference)
    return dict(**graph, signal=origin, model_dir=str(args.model_dir.resolve()), config=meta,
                scanned_layers=layers, skipped_layers=sorted(set(range(meta["num_layers"])) - set(layers)))
