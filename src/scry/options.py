# Depends on: argparse, pathlib, scry.__init__, scry.circuit_cli, scry.core.
# Provides: Argparse definitions and mode validation for the unified `scry` CLI.
import argparse
from pathlib import Path

from . import __version__, circuit_cli
from .core import ScalingOptions


def parse_args():
    parser = argparse.ArgumentParser(prog="scry", description="Zero-data 3D tensor-geometry weight scanner for Hugging Face LLMs.")
    parser.add_argument("--version", action="version", version=f"scry {__version__}")
    parser.add_argument("--model-dir", type=Path, help="Local HF snapshot directory containing config.json & safetensors.")
    defaults = {}

    def scan(*flags, **kwargs):
        action = parser.add_argument(*flags, **kwargs)
        defaults[action.dest] = action.default
        action.default = argparse.SUPPRESS

    scan("--budget", type=float, default=0.35, help="Fraction of GQA KV groups kept Full (default 0.35).")
    scan(
        "--policy",
        choices=("bidir_group", "layer_qo", "o_max", "o_prod", "composite_ov_qk", "unit_ov_qk", "early_hybrid"),
        default="bidir_group",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checkpoints", nargs="+", metavar="LABEL=PATH",
                      help="Difference ordered HF or NPZ checkpoints, or pass one trajectory.jsonl")
    parser.add_argument("--heatmap", type=Path, help="Write offline HTML for --checkpoints")
    circuit_cli.options(parser, mode)
    mode.add_argument("--loop", action="store_true",
                      help="Audit looped core weights (LoomVResLoopPlus FP32/GeoQ4, GLM Loop 5B, Inkling Mini), or visit traces with --token-ids")
    mode.add_argument("--bus-equivariance", action="store_true",
                      help="Decompose multi-bus / mHC mixing operators (Qwen4, GLM-5.3, DeepSeek-V4.1) into trivial vs rotating/private irreps")
    mode.add_argument("--recurrence", action="store_true",
                      help="Zero-data noncommutative recurrence geometry, 2D (layer, pass) knockout sensitivity, and candidate recurrent window scan")
    parser.add_argument("--window-size", type=int, default=4, help="Contiguous recurrent window width for --recurrence (default 4)")
    parser.add_argument("--subspace-rank", type=int, default=64, help="Canonical O(D)-covariant subspace rank for --recurrence (default 64)")
    parser.add_argument("--no-mlp-stein", action="store_true", help="Use OV-only operators (skip Gaussian-Stein SwiGLU Jacobian) in --recurrence")
    mode.add_argument("--functional", nargs=2, metavar=("TARGET", "DONOR"),
                      help="Compare updates e.g. 7:heads=0,1 8:mlp or 7:block 8:block")
    parser.add_argument("--token-ids", type=Path, help="JSON token array for --functional or --loop")
    parser.add_argument("--donor-model-dir", type=Path, help="Optional second snapshot for --functional")
    mode.add_argument("--reuse", action="store_true", help="Also compare QK and OV across full-attention layers")
    mode.add_argument("--reuse-only", action="store_true", help="Fast depth comparison without solver or bus scan")
    parser.add_argument("--reuse-threshold", type=float, help="Signed sketch cosine cutoff (default 0.7)")
    parser.add_argument("--conjugacy", action="store_true",
                        help="Add basis-free conjugacy (U T1 U^T) alignment & primitive counts to --reuse/--reuse-only")
    scan("--compare", action="store_true", help="Also compute compact OV/QK teams, push-pull signs, and QK effective rank")
    scan("--unit-composites", action="store_true", help="Use gauge-invariant unit-Frobenius OV/QK (removes GQA W_V norm bias; implies --compare)")
    scan("--include-mlp", action="store_true", help="Include gauge-invariant canonical balanced MLP descriptors per layer")
    scan("--fold-attn-norms", action="store_true", help="Fold pre/post attention RMSNorm and Q/K norms onto attention projections")
    scan("--max-iter", type=int, default=ScalingOptions().max_iter)
    scan("--tol", type=float, default=ScalingOptions().tol)
    scan("--require-converged", action="store_true", help="Abort before ranking any unfinished scan")
    scan("--source-rank", type=int, default=32)
    scan("--pullback-rank", type=int, default=8)
    scan("--min-cliff-ratio", type=float, default=1.0,
                        help="Default excludes numerical ties only. Larger gaps require calibration.")
    scan("--min-team-size", type=int, default=3,
                        help="Smallest team to consider, capped at half the heads. Use 1 to include singletons.")
    parser.add_argument("--seed", type=int, default=2026)
    scan("--top-bus-sources", type=int, default=3)
    scan("--all-edges", action="store_true", help="Include weak edges from scanned sources")
    scan("--lags", type=int, nargs="+", default=[], help="Query minus key distances")
    scan("--split-half-theta", type=float, help="Explicit rotary base for the optional lag profile")
    args = parser.parse_args()
    if bool(args.model_dir) == bool(args.checkpoints):
        parser.error("Choose either --model-dir or --checkpoints")
    if args.heatmap and not args.checkpoints:
        parser.error("--heatmap requires --checkpoints")
    if args.heatmap and args.out and args.heatmap.resolve() == args.out.resolve():
        parser.error("Choose separate HTML and JSON paths")
    for key, default in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, default)
        elif args.loop or args.bus_equivariance or args.recurrence:
            parser.error(f"Scan option {key} cannot be used with --loop, --bus-equivariance, or --recurrence")
        elif args.checkpoints and key != "include_mlp":
            parser.error(f"--{key.replace('_', '-')} cannot be used with --checkpoints")
        elif args.circuit is not None:
            parser.error(f"--{key.replace('_', '-')} cannot be used with --circuit")
    if (args.reuse_threshold is not None or args.conjugacy) and not (args.reuse or args.reuse_only):
        parser.error("--reuse-threshold and --conjugacy require --reuse or --reuse-only")
    if (args.donor_model_dir or (args.token_ids and not args.loop)) and not args.functional:
        parser.error("--donor-model-dir requires --functional and --token-ids requires --functional or --loop")
    if args.circuit is None and any(getattr(args, k, None) not in (None, False) for k in
                                    (*vars(circuit_cli.Search()), "basis", "reference", "rank")):
        parser.error("Circuit options require --circuit")
    return parser, args
