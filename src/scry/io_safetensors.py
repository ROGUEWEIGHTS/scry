# Depends on: stdlib (json, pathlib, struct), numpy.
# Provides: fast single-tensor BF16/FP16/FP32 loader from sharded safetensors without torch/mlx.
"""Minimal zero-dependency safetensors reader supporting BF16, FP16, and FP32."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import numpy as np


def _read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def list_tensor_keys(model_dir: Path) -> set[str]:
    """Return tensor keys from index or single safetensors header without reading tensor bytes."""
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        return set(json.loads(idx_path.read_text()).get("weight_map", {}).keys())
    single = model_dir / "model.safetensors"
    if single.exists():
        header, _ = _read_header(single)
        return {k for k in header.keys() if k != "__metadata__"}
    return set()


def resolve_shard(model_dir: Path, key: str) -> Path:
    """Resolve which safetensors shard holds `key`."""
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text())["weight_map"]
        if key not in weight_map:
            raise KeyError(f"Key {key!r} not in {idx_path}")
        return model_dir / weight_map[key]
    single = model_dir / "model.safetensors"
    if single.exists():
        return single
    raise FileNotFoundError(f"No safetensors index or single file in {model_dir}")


def load_tensor_f32(model_dir: Path, key: str) -> np.ndarray:
    """Load a single tensor from a safetensors checkpoint directly into float32 numpy."""
    shard = resolve_shard(model_dir, key)
    header, data_start = _read_header(shard)
    meta = header[key]
    dtype_str = meta["dtype"]
    shape = tuple(meta["shape"])
    start, end = meta["data_offsets"]
    with shard.open("rb") as f:
        f.seek(data_start + start)
        raw = f.read(end - start)
    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape).copy()
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
