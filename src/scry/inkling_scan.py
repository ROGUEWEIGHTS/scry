# Depends on: contextlib, numpy, pathlib, scry.functional_math, scry.inkling_math, scry.inkling_qk_math, scry.io_safetensors.
# Provides: Stream Mini's original safetensors, unmerged message controllers, and optional QK neurons.
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .functional_math import cosine
from .inkling_math import expert_norms, queries
from .inkling_qk_math import dictionary_head_metrics, gate_axis_metrics, qk_coupling_stats
from .io_safetensors import _read_header, load_tensor_f32, resolve_shard


def load_file_tensor_f32(shard: Path, key: str) -> np.ndarray:
    """Read one BF16/FP16/FP32 tensor directly from a standalone safetensors file."""
    header, data_start = _read_header(shard)
    if key not in header:
        raise KeyError(f"Key {key!r} not in {shard}")
    meta = header[key]
    dtype_str = meta["dtype"]
    shape = tuple(meta["shape"])
    start, end = meta["data_offsets"]
    with shard.open("rb") as f:
        f.seek(data_start + start)
        raw = f.read(end - start)
    if dtype_str == "BF16":
        u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape).copy()
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def scan_qk_layer(qk_file: Path, layer: int, wq_lin: np.ndarray | None = None,
                  wk_lin: np.ndarray | None = None) -> dict:
    """Stream one layer of Goodfire qk_neurons.safetensors and summarize dictionary geometry."""
    prefix = f"layers.{layer}."
    wq = load_file_tensor_f32(qk_file, prefix + "wq")
    bq = load_file_tensor_f32(qk_file, prefix + "bq")
    dec_q = load_file_tensor_f32(qk_file, prefix + "dec_q")
    wk = load_file_tensor_f32(qk_file, prefix + "wk")
    bk = load_file_tensor_f32(qk_file, prefix + "bk")
    dec_k = load_file_tensor_f32(qk_file, prefix + "dec_k")
    return dict(
        q=dict(
            encoder_frob=float(np.linalg.norm(wq)),
            bias_mean=float(bq.mean()),
            decoder_frob=float(np.linalg.norm(dec_q)),
            **dictionary_head_metrics(wq, dec_q, wq_lin),
        ),
        k=dict(
            encoder_frob=float(np.linalg.norm(wk)),
            bias_mean=float(bk.mean()),
            decoder_frob=float(np.linalg.norm(dec_k)),
            **dictionary_head_metrics(wk, dec_k, wk_lin),
        ),
        coupling=qk_coupling_stats(dec_q, dec_k),
    )


def experts(path, prefix, fused):
    amax = load_tensor_f32(path, prefix + "_amax")
    denom = load_tensor_f32(path, prefix + "_outer_scale_denominator").item()
    if denom <= 0 or not np.isfinite(denom) or amax.shape != (128,):
        raise ValueError("Bad NVFP4 outer scale")
    width = 1152 if fused else 576
    norms = []
    with ExitStack() as stack:
        files = []
        for suffix, dtype, cols in [("", "U8", width), ("_scale", "F8_E4M3", width//8)]:
            key = prefix + suffix
            shard = resolve_shard(path, key)
            header, offset = _read_header(shard)
            meta = header[key]
            start, stop = meta["data_offsets"]
            if (meta["dtype"] != dtype or meta["shape"] != [128,2304,cols]
                    or stop-start != 128*2304*cols):
                raise ValueError(f"Unexpected packed expert layout for {key}")
            f = stack.enter_context(shard.open("rb"))
            f.seek(offset+start)
            files.append((f, cols))
        for scale in amax / denom:
            codes, blocks = (np.frombuffer(f.read(2304*n), np.uint8).reshape(2304,n) for f,n in files)
            norms.append(expert_norms(codes, blocks, float(scale), fused))
    return dict(shape=[128,2304,width*2], parts=["gate","up"] if fused else ["down"],
                frobenius_by_group_and_part=norms)


def scan(path, report):
    def read(key):
        return load_tensor_f32(path, "model.llm." + key)

    qk_cfg = report.get("qk_neurons")
    qk_file = None if qk_cfg is None else path / qk_cfg["weights_file"]
    if qk_file is not None and not qk_file.is_file():
        raise FileNotFoundError(f"Missing QK neurons file: {qk_file}")

    bank = queries(read("middle_cycle_cross_pass_queries"), read("middle_cycle_cross_pass_kv_queries"))
    if bank["q"].shape != (12,2304):
        raise ValueError("Unexpected Inkling cross-pass queries")
    projections, controllers, gate_axes, qk_static = {}, {}, {}, {}
    for index, layer in enumerate(report["core"]):
        base = f"layers.{layer}."
        controllers[str(layer)] = channels = {}
        for channel, source in (("q","attn"), ("k","k"), ("v","v"), ("mlp","mlp")):
            prefix = base + "controllers." + source + "."
            down, gain, forget = [read(prefix + part) for part in
                                  ("down_weight", "gain_weight", "forget_weight")]
            if down.shape != (64,4608) or gain.shape != forget.shape or gain.shape != (2304,64):
                raise ValueError("Unexpected message gate shape")
            channels[channel] = dict(query_norm=float(np.linalg.norm(bank[channel][index])),
                                     down_norm=float(np.linalg.norm(down)),
                                     gain_norm=float(np.linalg.norm(gain)),
                                     forget_norm=float(np.linalg.norm(forget)),
                                     gain_forget_cosine=cosine(gain, forget))
        loaded = {}
        for part in ("attn.wq_du", "attn.wk_dv", "attn.wv_dv", "attn.wo_ud", "attn.gate_attn", "mlp.gate"):
            key = base + part
            weight = read(key + ".weight")
            projections[key] = dict(shape=list(weight.shape),
                                    frobenius_by_group_and_part=[[float(np.linalg.norm(weight))]])
            if part in ("attn.wq_du", "attn.wk_dv", "attn.wo_ud", "attn.gate_attn"):
                loaded[part] = weight
        gate_axes[str(layer)] = gate_axis_metrics(
            loaded["attn.wo_ud"], loaded["attn.gate_attn"], n_heads=24, head_dim=128
        )
        if qk_file is not None:
            qk_static[str(layer)] = scan_qk_layer(
                qk_file, layer, wq_lin=loaded["attn.wq_du"], wk_lin=loaded["attn.wk_dv"]
            )
        for part in ("w13_weight", "w2_weight"):
            key = base + "mlp.experts." + part
            projections[key] = experts(path, "model.llm." + key, part == "w13_weight")
    report.update(core_projections=projections, controllers=controllers, gate_axes=gate_axes)
    if qk_static:
        report["qk_neuron_static"] = qk_static
