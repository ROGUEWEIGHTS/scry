# Depends on: __future__, argparse, json, os, pathlib, sys, tempfile, typing, numpy, safetensors, scry.{cartridge_mri,swiglu_regime_mri}.
# Provides: Pure-CPU zero-data `scry-cartridge` CLI inspecting one or more native SwiGLU `.safetensors` cartridges (effective rank, 3D core concentration, du/gu regime, dimension-aware shrinkwrap preset recommendation, and multi-cartridge library regulators) with strict `--json` output and safe atomic `--out` writes.
"""Pure-CPU zero-data CLI for inspecting native SwiGLU Knowledge Cartridges and multi-skill libraries."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
from safetensors import safe_open

from . import __version__
from .cartridge_mri import analyze_cartridge_anatomy, analyze_cartridge_library
from .swiglu_regime_mri import analyze_swiglu_regime

_SUPPORTED_FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})


def load_safetensors_f32(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Validate via `safetensors.safe_open` and load BF16/FP16/FP32 tensors on pure CPU; return `(tensors, unsupported_dtypes)`."""
    out: dict[str, np.ndarray] = {}
    unsupported: dict[str, str] = {}
    bf16_keys: list[str] = []
    with safe_open(str(path), framework="numpy") as f:
        for k in f.keys():
            dt = str(f.get_slice(k).get_dtype())
            if dt == "BF16":
                bf16_keys.append(k)
            elif dt in ("F16", "F32"):
                arr = np.asarray(f.get_tensor(k), dtype=np.float32)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"{path.name}: tensor {k!r} contains NaN or Inf")
                out[k] = arr
            else:
                unsupported[k] = dt
    if bf16_keys:
        with path.open("rb") as fh:
            hlen = int.from_bytes(fh.read(8), "little")
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
            base = 8 + hlen
            for k in bf16_keys:
                meta = hdr[k]
                s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                fh.seek(base + s0)
                u16 = np.frombuffer(fh.read(s1 - s0), dtype="<u2").reshape(tuple(int(x) for x in meta["shape"]))
                arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"{path.name}: tensor {k!r} contains NaN or Inf")
                out[k] = arr
    return out, unsupported


def recommend_shrinkwrap(
    erank_down: float,
    d_ff: int,
    *,
    d_model: int | None = None,
    src_bytes: int | None = None,
) -> dict[str, Any]:
    """Recommend a Composite-ALS Tucker or Bal+Sort quantization reference preset with dimension-aware size estimates."""
    d_m = int(d_model) if d_model is not None else None
    if erank_down <= 60.0:
        ri = min(64, d_m) if d_m is not None else 64
        ro = min(32, d_m) if d_m is not None else 32
        kn = min(256, int(d_ff))
        bits, species, recipe = 4, "specialist_low_rank", "tucker_64_32_m256_q4"
        note = "Low-rank specialist reference preset (empirical 14.16 MB -> ~112 KB / 126x at 1536x768 FP32)."
    elif erank_down <= 160.0:
        ri = min(256, d_m) if d_m is not None else 256
        ro = min(128, d_m) if d_m is not None else 128
        kn = min(512, int(d_ff))
        bits, species, recipe = 4, "mid_rank_skill", "tucker_256_128_q4_or_balsort_q3"
        note = "Mid-rank skill reference preset (e.g. chat/instruct: Tucker 256/128 Q4 or Bal+Sort Q3)."
    else:
        ri, ro, kn, bits = None, None, int(d_ff), 3
        species, recipe = "broad_high_rank", "dense_balsort_q3_or_q4"
        note = "Broad high-rank skill reference preset: preserve full width with canonical Bal+Sort Q3/Q4."

    est_bytes: int | None = None
    est_ratio: float | None = None
    if d_m is not None:
        if ri is not None and ro is not None:
            n_params = d_m * (ri + ro) + kn * (2 * ri + ro)
        else:
            n_params = 3 * kn * d_m
        # Approximate affine-quantized payload (weights + ~12% group scales/biases overhead)
        est_bytes = int(round(n_params * (bits / 8.0) * 1.12))
        if src_bytes is not None and est_bytes > 0:
            est_ratio = round(float(src_bytes) / float(est_bytes), 2)
    return {
        "species": species, "recipe": recipe, "r_in": ri, "r_out": ro,
        "keep_neurons": kn, "bits": bits, "est_packed_bytes": est_bytes,
        "est_ratio_vs_input": est_ratio, "note": note,
    }


def inspect_cartridge_files(paths: list[Path], *, core_rank: int = 24) -> dict[str, Any]:
    """Inspect one or more native SwiGLU cartridge `.safetensors` files on pure CPU."""
    if int(core_rank) < 1:
        raise ValueError(f"core_rank must be >= 1, got {core_rank}")
    carts: dict[str, dict[str, np.ndarray]] = {}
    pre_anat: dict[str, Any] = {}
    items: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Cartridge file not found: {p}")
        tensors, unsupported = load_safetensors_f32(p)
        req = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
        missing = [k for k in req if k not in tensors]
        if missing:
            bad = {k: unsupported[k] for k in missing if k in unsupported}
            if bad or any(k.endswith(".scales") for k in tensors):
                raise ValueError(
                    f"{p.name} has quantized/unsupported SwiGLU tensor dtypes {bad} "
                    f"(found unsupported={dict(list(unsupported.items())[:6])}); "
                    f"scry-cartridge requires dense floating-point BF16/F16/F32 weights"
                )
            raise ValueError(
                f"{p.name} missing SwiGLU keys {missing} "
                f"(found float keys={sorted(tensors)[:8]}, unsupported={dict(list(unsupported.items())[:6])})"
            )
        name = p.stem.removeprefix("cart_").removesuffix("_folded")
        while name in carts:
            name = f"{name}_dup"
        carts[name] = tensors
        wg, wu, wd = tensors["gate_proj.weight"], tensors["up_proj.weight"], tensors["down_proj.weight"]
        anat = analyze_cartridge_anatomy(
            wg, wu, wd,
            router_w=tensors.get("router.weight"), router_b=tensors.get("router.bias"),
            write_s0_s2=tensors.get("write_s0_s2"), core_rank=int(core_rank),
        )
        pre_anat[name] = anat
        reg = analyze_swiglu_regime(wg, wu, wd)
        er_d = float(anat["spectra"]["down_bal"]["erank"])
        sz = int(p.stat().st_size)
        rec = recommend_shrinkwrap(er_d, int(wg.shape[0]), d_model=int(wg.shape[1]), src_bytes=sz)
        items.append({
            "name": name, "path": str(p), "bytes": sz, "shape": anat["shape"],
            "erank_down": er_d, "erank_read": float(anat["spectra"]["read_gu"]["erank"]),
            "r95_down": int(anat["spectra"]["down_bal"]["r95"]),
            "n_eff_neurons": float(anat["neuron_energy"]["n_eff"]),
            "regime": reg["regime"], "gu_cos_mean": round(float(reg["gu_cos_mean"]), 4),
            "du_cos_mean": round(float(reg["du_cos_mean"]), 4),
            "recommendation": rec, "anatomy": anat,
        })

    out: dict[str, Any] = {
        "schema_version": "1.0", "scry_version": __version__,
        "n_cartridges": len(items), "cartridges": items,
    }
    if len(carts) >= 2:
        lib = analyze_cartridge_library(carts, core_rank=int(core_rank), precomputed_anatomy=pre_anat)
        pw3 = np.asarray(lib["pairwise"]["tensor_3d_sym_cos"], dtype=np.float64)
        off = np.abs(pw3 - np.diag(np.diag(pw3)))
        out["library"] = {
            "names": lib["names"], "dead_cartridges": lib["dead_cartridges"],
            "regulators": lib["regulators"],
            "max_abs_3d_overlap": round(float(np.max(off)), 5) if off.size else 0.0,
            "shared_tucker_read_gu": lib["shared_tucker"]["read_gu"],
        }
    return out


def format_cartridge_report(report: dict[str, Any]) -> str:
    """Format a crisp human-readable summary table for `scry-cartridge` without truncating regime names."""
    reg_w = max(26, max((len(str(it["regime"])) for it in report["cartridges"]), default=26))
    lines = [f"scry-cartridge v{report['scry_version']} | {report['n_cartridges']} cartridge(s) (pure CPU, zero data)"]
    lines.append(f"{'Name':24s} {'Size':>9s} {'Shape':>12s} {'erD':>6s} {'r95D':>5s} {'Regime':{reg_w}s} {'Shrinkwrap Preset'}")
    lines.append("-" * (90 + reg_w))
    for it in report["cartridges"]:
        sz_mb = it["bytes"] / 1e6
        shp = f"{it['shape'][0]}x{it['shape'][1]}"
        lines.append(
            f"{it['name'][:24]:24s} {sz_mb:7.2f}MB {shp:>12s} {it['erank_down']:6.1f} {it['r95_down']:5d} "
            f"{str(it['regime']):{reg_w}s} {it['recommendation']['recipe']}"
        )
    if "library" in report:
        reg = report["library"]["regulators"]
        rw = "null" if reg["write_regulator"] is None else f"{reg['write_regulator']:.5f}"
        r3 = "null" if reg["tensor_3d_regulator"] is None else f"{reg['tensor_3d_regulator']:.5f}"
        rr = "null" if reg["read_regulator"] is None else f"{reg['read_regulator']:.5f}"
        lines.append("")
        lines.append(
            f"Library Regulators ({len(report['library']['names'])} skills): "
            f"write={rw} | 3D={r3} | read={rr} | max|3D_cos|={report['library']['max_abs_3d_overlap']:.4f}"
        )
    return "\n".join(lines)


def _check_out_not_input(out_path: Path, input_paths: list[Path]) -> None:
    out_res = out_path.resolve()
    for p in input_paths:
        if p.resolve() == out_res:
            raise ValueError(f"Refusing to overwrite input file with --out: {out_path}")
        if out_path.exists() and p.exists() and os.path.samefile(out_path, p):
            raise ValueError(f"Refusing to overwrite input file (same inode) with --out: {out_path}")


def _write_json_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".scry_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="scry-cartridge",
        description="Zero-data pure-CPU 3D geometry & shrinkwrap audit for dense BF16/F16/F32 SwiGLU Knowledge Cartridges.",
    )
    ap.add_argument("--version", action="version", version=f"scry {__version__}")
    ap.add_argument("paths", nargs="+", type=Path, help="One or more dense SwiGLU cartridge `.safetensors` files.")
    ap.add_argument("--core-rank", type=int, default=24, help="3-site HOSVD core rank (default: 24).")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit strict RFC-8259 JSON to stdout (exit 0 ok, 1 error).")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to atomically save full JSON report (cannot match any input).")
    args = ap.parse_args(argv)
    try:
        if args.out is not None:
            _check_out_not_input(args.out, list(args.paths))
        report = inspect_cartridge_files(args.paths, core_rank=int(args.core_rank))
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is not None:
            _write_json_atomic(args.out, payload)
    except Exception as exc:
        print(f"scry-cartridge error: {exc}", file=sys.stderr)
        return 1
    if args.as_json:
        sys.stdout.write(payload)
    else:
        print(format_cartridge_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
