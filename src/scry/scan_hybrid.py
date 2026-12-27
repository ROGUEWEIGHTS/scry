# Depends on: __future__, argparse, datetime, gc, hashlib, json, pathlib, resource (optional), sys, time, numpy, safetensors, tokenizers (optional), scry.{__init__,core,diagnostics,hybrid_geometry,io_safetensors}.
# Provides: low-RAM CPU-only CLI scanner for hybrid Gated DeltaNet + full-attention + sparse-indexer checkpoints and SHA-256-sealed blind head predictions.
"""CPU-only streaming CLI scanner for hybrid Gated DeltaNet + full-attention HuggingFace checkpoints."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Sequence
try:
    import resource
except ImportError:  # Windows has no POSIX resource module
    resource = None  # type: ignore[assignment]

import numpy as np
from safetensors import safe_open
from .diagnostics import prepare_readers  # noqa: E402
from .hybrid_geometry import (  # noqa: E402
    analyze_full_attn_extras, analyze_gated_deltanet_layer, analyze_readout_alignment,
    orthonormal_row_basis, prepare_indexer_readers, scan_hybrid_bus_coupling, select_head_predictions,
)
from .io_safetensors import _read_header, load_tensor_f32  # noqa: E402
from . import __version__
from .core import ScalingOptions  # noqa: E402


def _peak_rss_mb() -> float | None:
    if resource is None:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)), 2)


def _fmt_rss(mb: float | None) -> str:
    return f"{mb:.1f} MB" if mb is not None else "N/A"


class TensorStore:
    """Single-tensor and row-slice reader over sharded or single-file safetensors (BF16-safe)."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = self.model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No safetensors index or model.safetensors in {self.model_dir}")
            with safe_open(str(single), framework="numpy") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def shard_path(self, key: str) -> Path:
        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in {self.model_dir}")
        return self.model_dir / self.weight_map[key]

    def shape(self, key: str) -> tuple[int, ...]:
        with safe_open(str(self.shard_path(key)), framework="numpy") as f:
            return tuple(int(x) for x in f.get_slice(key).get_shape())

    def load_f64(self, key: str) -> np.ndarray:
        shard = self.shard_path(key)
        with safe_open(str(shard), framework="numpy") as f:
            dtype = f.get_slice(key).get_dtype()
            if dtype not in ("F16", "F32", "F64", "BF16"):
                raise ValueError(f"Expected floating weights for {key}, got {dtype}")
            if dtype != "BF16":
                return np.asarray(f.get_tensor(key), dtype=np.float64)
        return load_tensor_f32(self.model_dir, key).astype(np.float64)

    def load_rows_f64(self, key: str, row_indices: Sequence[int]) -> np.ndarray:
        """Read only the requested rows of a 2D tensor without loading the full matrix."""
        shard = self.shard_path(key)
        with safe_open(str(shard), framework="numpy") as f:
            sl = f.get_slice(key)
            shape = sl.get_shape()
            if sl.get_dtype() not in ("F16", "F32", "F64", "BF16") or len(shape) != 2:
                raise ValueError(f"Expected a floating matrix for {key}")
            if any(type(i) is not int or not 0 <= i < shape[0] for i in row_indices):
                raise ValueError(f"Invalid row index for {key}")
            if sl.get_dtype() != "BF16":
                return np.stack([np.asarray(sl[int(i)], dtype=np.float64) for i in row_indices], axis=0)
        header, data_start = _read_header(shard)
        meta = header[key]
        cols, start = int(meta["shape"][1]), int(meta["data_offsets"][0])
        row_bytes = cols * 2
        out = np.empty((len(row_indices), cols), dtype=np.float64)
        with shard.open("rb") as fh:
            for pos, r_idx in enumerate(row_indices):
                fh.seek(data_start + start + int(r_idx) * row_bytes)
                u16 = np.frombuffer(fh.read(row_bytes), dtype=np.uint16)
                out[pos] = (u16.astype(np.uint32) << 16).view(np.float32)
        return out


def _detect_prefix(cfg: dict, store: TensorStore, linear_layers: list[int], full_layers: list[int]) -> str:
    probes = []
    if linear_layers:
        probes.append(f"{linear_layers[0]}.linear_attn.out_proj.weight")
    if full_layers:
        probes.append(f"{full_layers[0]}.self_attn.o_proj.weight")
    for prefix in ("model.language_model.layers", "model.layers"):
        if any(store.has_key(f"{prefix}.{suffix}") for suffix in probes):
            return prefix
    return "model.language_model.layers" if "text_config" in cfg else "model.layers"


def parse_hybrid_config(model_dir: Path, store: TensorStore) -> dict:
    """Parse config.json and auto-detect Qwen4 / Qwen3.5 hybrid linear+full attention layout."""
    cfg = json.loads((model_dir / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    if any(c.get(k) for c in (cfg, tcfg) for k in ("quantization", "quantization_config")):
        raise ValueError("Hybrid geometry scan requires unpacked floating-point projections")
    n_layers = int(tcfg["num_hidden_layers"])
    layer_types = tcfg.get("layer_types")
    if not isinstance(layer_types, list) or len(layer_types) != n_layers:
        raise ValueError("Expected layer_types list matching num_hidden_layers")
    linear_layers = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    full_layers = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    if len(linear_layers) + len(full_layers) != n_layers:
        raise ValueError("Unknown hybrid layer type")
    if not linear_layers:
        raise ValueError("No 'linear_attention' layers found in config.json")

    d_model = int(tcfg["hidden_size"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv = int(tcfg.get("num_key_value_heads", n_heads))
    head_dim = int(tcfg.get("head_dim") or (d_model // n_heads))
    prefix = _detect_prefix(cfg, store, linear_layers, full_layers)

    split_gated_q = bool(tcfg.get("output_gate_type") == "sigmoid" or tcfg.get("attn_output_gate", False))
    if full_layers:
        q_key = f"{prefix}.{full_layers[0]}.self_attn.q_proj.weight"
        if store.has_key(q_key):
            q_rows = store.shape(q_key)[0]
            if q_rows == 2 * n_heads * head_dim:
                split_gated_q = True
            elif q_rows == n_heads * head_dim:
                split_gated_q = False

    tied = tcfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
    readout = prefix.removesuffix(".layers") + ".embed_tokens.weight" if tied is True else "lm_head.weight"
    lm_head_key = readout if store.has_key(readout) else None
    has_indexer = bool(full_layers and store.has_key(f"{prefix}.{full_layers[0]}.self_attn.indexer.index_qk_proj.weight"))
    return {
        "model_type": cfg.get("model_type", "unknown"), "text_model_type": tcfg.get("model_type", "unknown"),
        "num_layers": n_layers, "d_model": d_model, "layer_prefix": prefix,
        "linear_layers": linear_layers, "full_layers": full_layers,
        "linear_num_key_heads": int(tcfg["linear_num_key_heads"]), "linear_key_head_dim": int(tcfg["linear_key_head_dim"]),
        "linear_num_value_heads": int(tcfg["linear_num_value_heads"]), "linear_value_head_dim": int(tcfg["linear_value_head_dim"]),
        "linear_conv_kernel_dim": int(tcfg.get("linear_conv_kernel_dim", 4)),
        "n_heads": n_heads, "n_kv_heads": n_kv, "head_dim": head_dim, "split_gated_q": split_gated_q,
        "has_indexer": has_indexer, "lm_head_key": lm_head_key,
        "indexer_n_heads": int(tcfg["indexer_n_heads"]) if tcfg.get("indexer_n_heads") else None,
        "indexer_kv_heads": int(tcfg["indexer_kv_heads"]) if tcfg.get("indexer_kv_heads") else None,
        "indexer_head_dim": int(tcfg["indexer_head_dim"]) if tcfg.get("indexer_head_dim") else None,
    }


def build_lm_head_bases(model_dir: Path, store: TensorStore, lm_head_key: str | None) -> tuple[dict[str, np.ndarray], dict]:
    """Slice ~100 letter & whitespace rows from lm_head.weight and return orthonormal bases."""
    tok_path = model_dir / "tokenizer.json"
    if lm_head_key is None:
        return {}, {"status": "skipped_no_lm_head"}
    if not tok_path.exists():
        return {}, {"status": "skipped_no_tokenizer"}
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return {}, {"status": "skipped_missing_tokenizers"}

    tok = Tokenizer.from_file(str(tok_path))
    letter_strs = [chr(c) for c in range(97, 123)] + [" " + chr(c) for c in range(97, 123)] + [chr(c) for c in range(65, 91)]
    ws_strs = ["\n", " ", "\n\n", "\t"]
    vocab_size = store.shape(lm_head_key)[0]

    def _single_ids(strings: Sequence[str]) -> list[int]:
        ids = {int(enc.ids[0]) for s in strings for enc in (tok.encode(s, add_special_tokens=False),)
               if len(enc.ids) == 1 and 0 <= enc.ids[0] < vocab_size}
        return sorted(ids)

    letter_ids, ws_ids = _single_ids(letter_strs), _single_ids(ws_strs)
    all_ids = sorted(set(letter_ids) | set(ws_ids))
    if not all_ids:
        return {}, {"status": "skipped_no_matching_tokens"}

    rows = store.load_rows_f64(lm_head_key, all_ids)
    pos = {tid: idx for idx, tid in enumerate(all_ids)}
    bases: dict[str, np.ndarray] = {}
    if letter_ids:
        bases["letters"] = orthonormal_row_basis(rows[[pos[i] for i in letter_ids]])
    if ws_ids:
        bases["whitespace"] = orthonormal_row_basis(rows[[pos[i] for i in ws_ids]])
    return bases, {
        "status": "ok", "lm_head_key": lm_head_key, "rows_loaded": len(all_ids),
        "n_letter_tokens": len(letter_ids), "n_whitespace_tokens": len(ws_ids),
        "basis_ranks": {k: int(v.shape[1]) for k, v in bases.items()},
    }


def _scan_linear_stage(
    store: TensorStore, meta: dict, lm_bases: dict[str, np.ndarray],
    subspace_k: int, seed: int, solver: ScalingOptions,
) -> tuple[list[dict], dict[int, dict[str, np.ndarray]]]:
    """Scan all linear-attention layers one at a time, retaining only compact writer bases."""
    rows, rec_bases = [], {}
    p = meta["layer_prefix"]
    n_k, d_k = meta["linear_num_key_heads"], meta["linear_key_head_dim"]
    n_v, d_v = meta["linear_num_value_heads"], meta["linear_value_head_dim"]
    for idx, layer in enumerate(meta["linear_layers"]):
        lp = f"{p}.{layer}.linear_attn."
        w_qkv, w_o = store.load_f64(lp + "in_proj_qkv.weight"), store.load_f64(lp + "out_proj.weight")
        a_log, dt_bias = store.load_f64(lp + "A_log"), store.load_f64(lp + "dt_bias")
        opt = lambda s: store.load_f64(lp + s) if store.has_key(lp + s) else None
        conv, w_z, w_a, w_b = opt("conv1d.weight"), opt("in_proj_z.weight"), opt("in_proj_a.weight"), opt("in_proj_b.weight")

        row, basis = analyze_gated_deltanet_layer(
            w_qkv, w_o, a_log, dt_bias, n_k_heads=n_k, d_k=d_k, n_v_heads=n_v, d_v=d_v,
            conv_weight=conv, w_z=w_z, w_a=w_a, w_b=w_b,
            subspace_k=subspace_k, seed=seed + 10 * idx, solver=solver,
        )
        row.update(layer=layer, seed=seed + 10 * idx)
        if lm_bases:
            row["readout_alignment"] = analyze_readout_alignment(w_o, n_v, lm_bases)
        rows.append(row)
        rec_bases[layer] = {"u_all": basis["u_all"], "u_long": basis["u_long"]}
        del w_qkv, w_o, a_log, dt_bias, conv, w_z, w_a, w_b, basis
        uov_m1 = row["unit_ov"].get("m1_collapse")
        print(f"[L{layer:02d} lin] O_M2={row['o_m2']:5.1f}x uOV={f'{uov_m1:5.1f}x' if uov_m1 else '  n/a'} "
              f"bus_top8={row['summary']['bus_score_top8_mean']:.4f} hl_med={row['decay']['half_life_median']:.2f}", flush=True)
    gc.collect()
    return rows, rec_bases


def _scan_full_and_bus_stage(
    store: TensorStore, meta: dict, rec_bases: dict[int, dict[str, np.ndarray]], pullback_k: int,
) -> tuple[list[dict], dict]:
    """Stream one destination full-attention layer at a time for extras + Recurrent->Full bus edges."""
    full_rows: list[dict] = []
    all_edges: list[dict] = []
    by_source: dict[str, list[dict]] = {f"L{src:02d}": [] for src in sorted(rec_bases)}
    p = meta["layer_prefix"]
    h, g, d, width = meta["n_heads"], meta["n_kv_heads"], meta["head_dim"], meta["d_model"]
    for dst in meta["full_layers"]:
        sp = f"{p}.{dst}.self_attn."
        w_q_full = store.load_f64(sp + "q_proj.weight")
        w_k, w_v, w_o = store.load_f64(sp + "k_proj.weight"), store.load_f64(sp + "v_proj.weight"), store.load_f64(sp + "o_proj.weight")
        idx_key = sp + "indexer.index_qk_proj.weight"
        w_idx = store.load_f64(idx_key) if store.has_key(idx_key) else None

        extra = analyze_full_attn_extras(
            w_q_full, w_k, w_v, w_o, n_heads=h, n_kv_heads=g, head_dim=d,
            split_gated_q=meta["split_gated_q"], w_index_qk=w_idx,
            indexer_n_heads=meta["indexer_n_heads"], indexer_kv_heads=meta["indexer_kv_heads"],
            indexer_head_dim=meta["indexer_head_dim"],
        )
        extra["layer"] = dst
        full_rows.append(extra)

        w_q = w_q_full.reshape(h, 2 * d, width)[:, :d, :].reshape(h * d, width) if meta["split_gated_q"] else w_q_full
        readers = prepare_readers(w_q, w_k, w_v)
        idx_readers = (
            {dst: prepare_indexer_readers(w_idx, meta["indexer_n_heads"], meta["indexer_kv_heads"], meta["indexer_head_dim"])}
            if w_idx is not None else None
        )
        step = scan_hybrid_bus_coupling(rec_bases, {dst: readers}, idx_readers, pullback_k=pullback_k)
        all_edges.extend(step["edges"])
        for src_key, items in step["by_source"].items():
            by_source[src_key].extend(items)
        del w_q_full, w_q, w_k, w_v, w_o, w_idx, readers, idx_readers
        print(f"[L{dst:02d} full] gated_q={meta['split_gated_q']} indexer={extra['indexer'] is not None} edges={len(step['edges'])}", flush=True)
    gc.collect()
    return full_rows, {"edges": all_edges, "by_source": by_source, "tested_pairs": len(all_edges)}


def write_frozen_predictions(
    pred_path: Path, linear_rows: Sequence[dict], target_layers: Sequence[int] | None, *,
    top_k: int, score_key: str, model_dir: Path, seed: int,
) -> dict:
    """Seal deterministic blind head predictions to JSON + .sha256 sidecar file."""
    by_layer = {int(r["layer"]): r for r in linear_rows}
    if target_layers:
        missing = [l for l in target_layers if int(l) not in by_layer]
        if missing:
            raise ValueError(f"Requested --target-layers not found in linear_attention layers: {missing}")
        targets = [int(l) for l in target_layers]
    else:
        ranked = sorted(linear_rows, key=lambda r: (-r["summary"]["bus_score_top8_mean"], r["layer"]))
        targets = [int(r["layer"]) for r in ranked[:3]]

    preds = {f"L{l:02d}": select_head_predictions(by_layer[l], top_k=top_k, score_key=score_key) for l in targets}
    layers_compat = {
        str(l): {"predicted_heads": preds[f"L{l:02d}"]["candidate_heads"], "control_heads": preds[f"L{l:02d}"]["control_heads"]}
        for l in targets
    }
    payload = {
        "schema_version": "hybrid_head_predictions.v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_dir": str(model_dir), "score_key": score_key, "top_k": int(top_k),
        "control_strategy": "norm_matched", "seed": int(seed),
        "target_layers": targets, "layers": layers_compat, "predictions": preds,
    }
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    pred_path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    sha_path = pred_path.with_suffix(pred_path.suffix + ".sha256")
    sha_path.write_text(f"{digest}  {pred_path.name}\n", encoding="utf-8")
    return {"path": str(pred_path), "sha256_path": str(sha_path), "sha256": digest, "target_layers": targets}


def run_hybrid_scan(
    model_dir: Path, *, subspace_k: int = 16, pullback_k: int = 8, seed: int = 2026,
    solver: ScalingOptions = ScalingOptions(), skip_lm_head: bool = False,
    freeze_predictions: Path | None = None, target_layers: Sequence[int] | None = None,
    top_k: int = 8, score_key: str = "head_bus_score",
) -> dict:
    """Execute full streaming zero-data hybrid geometry scan and return JSON-serializable report."""
    t_total = time.time()
    stages: dict[str, dict] = {}
    store = TensorStore(model_dir)
    meta = parse_hybrid_config(model_dir, store)

    t0 = time.time()
    lm_bases, lm_meta = ({}, {"status": "skipped_by_flag"}) if skip_lm_head else build_lm_head_bases(model_dir, store, meta["lm_head_key"])
    stages["init_and_lm_head"] = {"wall_sec": round(time.time() - t0, 3), "peak_rss_mb": _peak_rss_mb()}
    t1 = time.time()
    linear_rows, rec_bases = _scan_linear_stage(store, meta, lm_bases, subspace_k, seed, solver)
    stages["linear_attention_scan"] = {"wall_sec": round(time.time() - t1, 3), "peak_rss_mb": _peak_rss_mb()}
    t2 = time.time()
    full_rows, bus = _scan_full_and_bus_stage(store, meta, rec_bases, pullback_k)
    stages["full_attn_and_bus_scan"] = {"wall_sec": round(time.time() - t2, 3), "peak_rss_mb": _peak_rss_mb()}

    frozen = None
    if freeze_predictions is not None:
        frozen = write_frozen_predictions(freeze_predictions, linear_rows, target_layers,
                                          top_k=top_k, score_key=score_key, model_dir=model_dir, seed=seed)
        print(f"Froze blind predictions to {frozen['path']} (sha256={frozen['sha256'][:16]}...)", flush=True)

    ranked_lin = sorted(linear_rows, key=lambda r: (-r["summary"]["bus_score_top8_mean"], r["layer"]))
    return {
        "schema_version": "hybrid_geometry_scan.v1", "model_dir": str(model_dir), "config": meta,
        "lm_head_alignment": lm_meta, "linear_layers": linear_rows, "full_layers": full_rows, "bus_coupling": bus,
        "top_linear_layers_by_bus_score": [
            {"layer": r["layer"], "bus_score_top8_mean": r["summary"]["bus_score_top8_mean"], "o_m2": r["o_m2"],
             "unit_ov_m1": r["unit_ov"].get("m1_collapse"), "half_life_median": r["decay"]["half_life_median"]}
            for r in ranked_lin[:10]
        ],
        "frozen_predictions": frozen,
        "scan": {"subspace_k": subspace_k, "pullback_k": pullback_k, "seed": seed, "solver": vars(solver).copy(),
                 "all_converged": all(not r["unfinished_solves"] for r in linear_rows)},
        "timing_and_memory": {"total_wall_sec": round(time.time() - t_total, 3), "peak_rss_mb": _peak_rss_mb(), "stages": stages},
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="scry-hybrid", description="Zero-data 3D Hybrid Geometry Scanner (Gated DeltaNet + Full Attn).")
    for flags, kw in (
        ("--version", {"action": "version", "version": f"scry {__version__}"}),
        ("--model-dir", {"type": Path, "required": True}), ("--out", {"type": Path, "default": None}),
        ("--max-iter", {"type": int, "default": ScalingOptions().max_iter}), ("--tol", {"type": float, "default": ScalingOptions().tol}),
        ("--seed", {"type": int, "default": 2026}), ("--subspace-k", {"type": int, "default": 16}),
        ("--skip-lm-head", {"action": "store_true"}), ("--freeze-predictions", {"type": Path, "default": None}),
        ("--target-layers", {"type": int, "nargs": "+", "default": None}), ("--top-k", {"type": int, "default": 8}),
    ):
        parser.add_argument(flags, **kw)
    parser.add_argument("--score-key", default="head_unified_ov_score",
                        choices=("head_unified_ov_score", "head_bus_score", "head_memory_write_score", "head_conv_score"))
    args = parser.parse_args()
    if args.out is not None and args.freeze_predictions is not None:
        fp = args.freeze_predictions
        if args.out.resolve() in (fp.resolve(), fp.with_suffix(fp.suffix + ".sha256").resolve()):
            raise ValueError(f"--out ({args.out}) must not collide with --freeze-predictions ({fp}) or its .sha256 sidecar")
    report = run_hybrid_scan(
        args.model_dir, subspace_k=args.subspace_k, seed=args.seed, solver=ScalingOptions(args.max_iter, args.tol),
        skip_lm_head=args.skip_lm_head, freeze_predictions=args.freeze_predictions, target_layers=args.target_layers,
        top_k=args.top_k, score_key=args.score_key,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"Saved hybrid report to {args.out} (peak_rss={_fmt_rss(report['timing_and_memory']['peak_rss_mb'])})", flush=True)


if __name__ == "__main__":
    main()
