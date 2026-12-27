# Depends on: json, numpy, pathlib, scry.functional_math, scry.glm_layout, scry.inkling_math, scry.inkling_scan, scry.inkling_trace, scry.io_safetensors, scry.loop_math, scry.loop_trace, sys.
# Provides: Dispatch scry core scans and optional token replay for GLM Loop and Inkling Mini.
import json
import sys
from pathlib import Path

import numpy as np

from .functional_math import cosine
from .io_safetensors import _read_header, load_tensor_f32, resolve_shard
from .loop_math import decode, validate_ids

from .glm_layout import layout as glm_layout


def layout(config):
    if config.get("model_type") == "inkling2_loop":
        from .inkling_math import layout as inkling_layout
        return inkling_layout(config)
    return glm_layout(config)


def projection(path, name, entry):
    """Stream one output block at a time, preserving expert and fused gate/up axes."""
    key = "model." + name
    scales = load_tensor_f32(path, key + ".weight_scale")
    codes = key + ".weight_codes"
    shard = resolve_shard(path, codes)
    header, base = _read_header(shard)
    meta = header[codes]
    shape = meta["shape"]
    start, end = meta["data_offsets"]
    if meta["dtype"] != "F8_E4M3" or shape != entry["shape"] or end-start != int(np.prod(shape)):
        raise ValueError(f"Invalid packed tensor {name}")
    groups, parts, rows, width = ([1] * (4-len(shape)) + shape)
    if len(shape) == 3:
        groups, parts = shape[0], 1
    if parts > 1 and rows % 128:
        raise ValueError("Unaligned fused projection")
    blocks, cols = (rows+127)//128, (width+127)//128
    expected = (groups, parts*blocks, cols) if entry["grouped"] else (blocks, cols)
    if scales.shape != expected:
        raise ValueError(f"Invalid scale layout for {name}")
    scales = scales.reshape(groups, parts, blocks, cols)
    squared = np.zeros((groups, parts))
    with shard.open("rb") as f:
        f.seek(base + start)
        for g, p, i in np.ndindex(groups, parts, blocks):
            n = min(128, rows - 128*i)
            stripe = np.frombuffer(f.read(n*width), dtype=np.uint8).reshape(n, width)
            weights = decode(stripe, scales[g, p, i])
            squared[g, p] += np.sum(weights * weights, dtype=np.float64)
    return dict(shape=shape, frobenius_by_group_and_part=np.sqrt(squared).tolist())


def run(path, tokens):
    config = json.loads((path / "config.json").read_text())
    report = layout(config)
    if report["model"] == "inkling2_loop":
        report["snapshot"] = path.resolve().name
        if tokens is None:
            from .inkling_scan import scan
            scan(path, report)
        else:
            from .inkling_trace import replay
            ids = token_ids(tokens, report["vocab_size"])
            report["trace"] = replay(path, ids, report)
        return report
    gates = [load_tensor_f32(path, f"model.visit_gates.{i}.1.weight") for i in range(2)]
    report["gate_weight_cosine"] = cosine(*gates)
    if tokens is None:
        report["core_projections"] = {
            name: projection(path, name, entry)
            for name, entry in config["packed_weights"].items()
            if name.startswith(("layers.3.", "layers.4."))
        }
    else:
        ids = token_ids(tokens, config["vocab_size"])
        from .loop_trace import replay
        report["trace"] = replay(path, ids)
    return report


def token_ids(tokens, vocab):
    return validate_ids(json.loads(tokens.read_text()), vocab)
