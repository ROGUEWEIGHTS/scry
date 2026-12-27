# Depends on: __future__, json, math, re, struct, pathlib, typing, numpy, scry.cohomological_spectral.
# Provides: Pure-FP64 multi-bus / mHC equivariant channel auto-tagger (`sinkhorn_knopp`, `tag_bus_channels`, `scan_checkpoint_bus_equivariance`) exposing `equivariant_bus_decompose` in the `scry` CLI across Qwen4, GLM-5.3, and DeepSeek-V4.1 checkpoints.
"""Equivariant irrep bus dissection and auto-tagging for Qwen4, GLM-5.3, and DeepSeek-V4.1."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
from typing import Any, Sequence

import numpy as np

from .cohomological_spectral import equivariant_bus_decompose

_LAYER_NUM_RE = re.compile(r"\.layers\.(\d+)\.")


def sinkhorn_knopp(logits: np.ndarray, *, n_iters: int = 200, tol: float = 1e-9) -> np.ndarray:
    """Project a square logit matrix onto the Birkhoff polytope of doubly-stochastic matrices."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    mat = np.exp(np.clip(shifted, -60.0, 0.0)) + 1e-12
    err = float("inf")
    for _ in range(int(n_iters)):
        mat /= np.maximum(np.sum(mat, axis=1, keepdims=True), 1e-12)
        mat /= np.maximum(np.sum(mat, axis=0, keepdims=True), 1e-12)
        err = max(
            float(np.max(np.abs(np.sum(mat, axis=1) - 1.0))),
            float(np.max(np.abs(np.sum(mat, axis=0) - 1.0))),
        )
        if err <= tol:
            return mat
    # Quadratic Newton polish on the strictly convex Sinkhorn dual (fixing b_0 = 0) for stiff logits.
    b = mat.shape[0]
    log_p = np.log(np.maximum(mat, 1e-300))
    for _ in range(30):
        rs, cs = np.sum(mat, axis=1), np.sum(mat, axis=0)
        err = max(float(np.max(np.abs(rs - 1.0))), float(np.max(np.abs(cs - 1.0))))
        if err <= tol:
            break
        grad = np.concatenate([rs - 1.0, cs[1:] - 1.0])
        hess = np.zeros((2 * b - 1, 2 * b - 1), dtype=np.float64)
        hess[:b, :b] = np.diag(rs)
        hess[:b, b:] = mat[:, 1:]
        hess[b:, :b] = mat[:, 1:].T
        hess[b:, b:] = np.diag(cs[1:])
        delta = np.linalg.solve(hess + 1e-12 * np.eye(2 * b - 1), -grad)
        da, db = delta[:b], np.concatenate([[0.0], delta[b:]])
        step = 1.0
        for _ in range(12):
            cand = np.exp(np.clip(log_p + step * (da[:, None] + db[None, :]), -700.0, 50.0))
            c_err = max(float(np.max(np.abs(cand.sum(axis=1) - 1.0))), float(np.max(np.abs(cand.sum(axis=0) - 1.0))))
            if c_err < err:
                log_p = log_p + step * (da[:, None] + db[None, :])
                mat = cand
                break
            step *= 0.5
        else:
            break
    return mat


def tag_bus_channels(
    bus_matrices: Sequence[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    """Decompose B x B bus mixing matrices via Z_B and S_B irreps and auto-tag bus channels.

    Separates trivial broadcast channels (`s0+s3` / `rho_triv`) from rotating or private
    working-memory channels (`s1`/`s2` / `rho_rot`, `rho_std`) with zero activations.
    """
    if not bus_matrices:
        raise ValueError("tag_bus_channels requires at least one square bus matrix")
    b = int(np.asarray(bus_matrices[0][1]).shape[0])
    sym_rows: list[dict[str, Any]] = []
    cyc_rows: list[dict[str, Any]] = []
    mat_sum = np.zeros((b, b), dtype=np.float64)

    for label, raw in bus_matrices:
        m = np.asarray(raw, dtype=np.float64)
        if m.shape != (b, b):
            raise ValueError(f"Matrix {label!r} shape {m.shape} != {(b, b)}")
        mat_sum += m
        sym = equivariant_bus_decompose(m, group="symmetric")
        cyc = equivariant_bus_decompose(m, group="cyclic")
        sym_rows.append({"label": label, **sym})
        cyc_rows.append({"label": label, **cyc})

    m_bar = mat_sum / float(len(bus_matrices))
    mean_sym_triv = float(np.mean([r["trivial_energy_frac"] for r in sym_rows]))
    mean_sym_std = float(np.mean([r["nontrivial_energy_frac"] for r in sym_rows]))
    mean_sym_split_def = float(np.mean([r["subspace_split_defect"] for r in sym_rows]))
    mean_sym_def = float(np.mean([r["equivariance_defect"] for r in sym_rows]))

    mean_cyc_triv = float(np.mean([r["trivial_energy_frac"] for r in cyc_rows]))
    mean_cyc_rot = float(
        np.mean([sum(v for k, v in r["irrep_energy_fracs"].items() if k.startswith("rho_rot")) for r in cyc_rows])
    )
    mean_cyc_alt = float(
        np.mean([sum(v for k, v in r["irrep_energy_fracs"].items() if k.startswith("rho_alt")) for r in cyc_rows])
    )
    mean_cyc_def = float(np.mean([r["equivariance_defect"] for r in cyc_rows]))

    # Auto-tag each bus s0..s{B-1} using irrep dominance + depth-averaged bus coupling.
    # Full S_B equivariance (a*I + b*11^T) is a stricter subgroup than Z_B and must win before rotating_mhc.
    is_symmetric_s_b = mean_sym_def < 0.05
    is_rotating_mhc = (not is_symmetric_s_b) and (mean_cyc_rot >= 0.25) and (mean_cyc_def <= 0.12)
    is_uniform_broadcast = is_symmetric_s_b and (mean_sym_triv >= 0.90)
    row_sums = np.maximum(np.sum(np.abs(m_bar), axis=1), 1e-12)
    m_norm = np.abs(m_bar) / row_sums[:, None]
    diag = np.diag(m_norm)
    in_off = np.array([float(np.sum(m_norm[i]) - m_norm[i, i]) for i in range(b)])
    out_off = np.array([float(np.sum(m_norm[:, i]) - m_norm[i, i]) for i in range(b)])
    med_diag = float(np.median(diag))
    med_out = float(np.median(out_off))
    med_in = float(np.median(in_off))

    bus_tags: list[dict[str, Any]] = []
    for i in range(b):
        if is_rotating_mhc:
            tag = "rotating_mhc_channel"
        elif is_uniform_broadcast:
            tag = "trivial_broadcast"
        elif diag[i] > med_diag + 0.04 and in_off[i] < med_in - 0.03 and out_off[i] <= med_out + 0.03:
            tag = "sealed_readonly_tape"
        elif out_off[i] >= med_out + 0.03:
            tag = "trivial_broadcast"
        else:
            tag = "private_working_memory"
        bus_tags.append({
            "bus": f"s{i}",
            "role_tag": tag,
            "self_retention": round(float(diag[i]), 4),
            "outbound_broadcast": round(float(out_off[i]), 4),
            "inbound_mix": round(float(in_off[i]), 4),
        })

    return {
        "n_matrices": len(bus_matrices),
        "n_buses": b,
        "dominant_symmetry": "symmetric_s_b" if is_symmetric_s_b else ("rotating_cyclic_mhc" if is_rotating_mhc else ("symmetric_s_b" if mean_sym_def < 0.10 else "asymmetric_split_bus")),
        "symmetric_summary": {
            "mean_trivial_energy_frac": round(mean_sym_triv, 5),
            "mean_nontrivial_energy_frac": round(mean_sym_std, 5),
            "mean_subspace_split_defect": round(mean_sym_split_def, 5),
            "mean_equivariance_defect": round(mean_sym_def, 5),
        },
        "cyclic_summary": {
            "mean_trivial_energy_frac": round(mean_cyc_triv, 5),
            "mean_rotating_energy_frac": round(mean_cyc_rot, 5),
            "mean_alternating_energy_frac": round(mean_cyc_alt, 5),
            "mean_equivariance_defect": round(mean_cyc_def, 5),
        },
        "bus_channel_tags": bus_tags,
        "mean_bus_matrix": [[round(float(x), 5) for x in row] for row in m_bar],
        "per_matrix_sample": [
            {
                "label": sym_rows[i]["label"],
                "sym_triv": sym_rows[i]["trivial_energy_frac"],
                "sym_split_defect": sym_rows[i]["subspace_split_defect"],
                "sym_defect": sym_rows[i]["equivariance_defect"],
                "cyc_rot": round(sum(v for k, v in cyc_rows[i]["irrep_energy_fracs"].items() if k.startswith("rho_rot")), 5),
                "cyc_defect": cyc_rows[i]["equivariance_defect"],
            }
            for i in range(min(12, len(sym_rows)))
        ],
    }


def _scan_safetensors_headers(model_dir: Path) -> dict[str, tuple[Path, list[int], str]]:
    """Map tensor_name -> (shard_path, shape, dtype) without loading any weight payload."""
    idx_p = model_dir / "model.safetensors.index.json"
    shards = (
        sorted({model_dir / fn for fn in json.loads(idx_p.read_text())["weight_map"].values()})
        if idx_p.is_file()
        else sorted(model_dir.glob("*.safetensors"))
    )
    out: dict[str, tuple[Path, list[int], str]] = {}
    for sp in shards:
        if not sp.is_file():
            continue
        with open(sp, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        for k, meta in hdr.items():
            if k != "__metadata__":
                out[k] = (sp, [int(x) for x in meta["shape"]], str(meta["dtype"]))
    return out


def _read_tensor_from_shard(shard: Path, key: str) -> np.ndarray:
    """Read one float/bf16 tensor cleanly from a specific safetensors shard (pure CPU)."""
    with open(shard, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        info = hdr[key]
        dt = str(info["dtype"])
        shape = tuple(int(x) for x in info["shape"])
        s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        f.seek(8 + hdr_len + s0)
        buf = f.read(s1 - s0)
    if dt == "BF16":
        u16 = np.frombuffer(buf, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape).astype(np.float64)
    np_map = {"F32": "<f4", "F16": "<f2", "F64": "<f8"}
    if dt in np_map:
        return np.frombuffer(buf, dtype=np_map[dt]).reshape(shape).astype(np.float64)
    raise ValueError(f"Unsupported tensor dtype {dt} for bus matrix {key!r}")


def _sort_layer_key(name: str) -> tuple[int, str]:
    m = _LAYER_NUM_RE.search(name)
    return (int(m.group(1)) if m else 10**6, name)


def scan_checkpoint_bus_equivariance(model_dir: Path) -> dict[str, Any]:
    """Auto-discover and decompose multi-bus / mHC operators in Qwen4, GLM-5.3, or DeepSeek-V4.1."""
    mdir = Path(model_dir).expanduser()
    index = _scan_safetensors_headers(mdir)
    if not index:
        raise FileNotFoundError(f"No safetensors weights found in {mdir}")

    matrices: list[tuple[str, np.ndarray]] = []
    arch_family = "unknown"

    # 1. DeepSeek-V4.1 mHC: hc_attn_base / hc_ffn_base of shape (24,) -> [4 pre, 4 post, 16 res]
    ds_keys = sorted((k for k, (_, sh, dt) in index.items() if (k.endswith(".hc_attn_base") or k.endswith(".hc_ffn_base")) and sh == [24] and dt in ("F32", "F16", "BF16")), key=_sort_layer_key)
    if ds_keys:
        arch_family = "deepseek_v41_mhc"
        for k in ds_keys:
            vec = _read_tensor_from_shard(index[k][0], k)
            m = sinkhorn_knopp(vec[8:24].reshape(4, 4))
            matrices.append((k, m))

    # 2. GLM-5.3 / generic mHC: 4x4 static/residual mixing matrices (h_res / mhc / res_mix)
    if not matrices:
        glm_keys = sorted(
            (
                k for k, (_, sh, dt) in index.items()
                if any(t in k.lower() for t in ("h_res", "mhc", "stream_mix", "res_mix"))
                and dt in ("F32", "F16", "BF16")
                and (len(sh) == 2 and sh[0] == sh[1] and 2 <= sh[0] <= 16)
            ),
            key=_sort_layer_key,
        )
        if glm_keys:
            arch_family = "glm_or_mhc_4stream"
            for k in glm_keys:
                raw = _read_tensor_from_shard(index[k][0], k)
                m = raw if (np.all(raw >= 0.0) and np.allclose(raw.sum(axis=1), 1.0, atol=0.15)) else sinkhorn_knopp(raw)
                matrices.append((k, m))

    # 3. Qwen4 4-Bus Split-RAM: block_inject_weight.weight of shape (4, 4*D) -> 4x4 bus coupling
    if not matrices:
        q4_keys = sorted(
            (
                k for k, (_, sh, dt) in index.items()
                if k.endswith("block_inject_weight.weight") and len(sh) == 2 and 2 <= sh[0] <= 8 and sh[1] % sh[0] == 0 and dt in ("F32", "F16", "BF16")
            ),
            key=_sort_layer_key,
        )
        if q4_keys:
            arch_family = "qwen4_4bus_split_ram"
            for k in q4_keys:
                w = _read_tensor_from_shard(index[k][0], k)
                b = w.shape[0]
                d_bus = w.shape[1] // b
                wb = w.reshape(b, b, d_bus)
                m = np.linalg.norm(wb, axis=-1)
                m = m / np.maximum(np.sum(m, axis=1, keepdims=True), 1e-12)
                matrices.append((k, m))

    if not matrices:
        raise ValueError(f"No supported multi-bus / mHC tensors found in {mdir} (checked DeepSeek-V4.1, GLM-5.3 mHC, Qwen4 hyper_connection)")

    res = tag_bus_channels(matrices)
    res["model_dir"] = str(mdir)
    res["architecture_family"] = arch_family
    return res
