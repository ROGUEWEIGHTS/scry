# Depends on: json, numpy, pathlib, safetensors, scry.cohomological_spectral, scry.functional_math, scry.glm_layout, scry.inkling_math, scry.inkling_scan, scry.inkling_trace, scry.io_safetensors, scry.loop_math, scry.loop_trace.
# Provides: Dispatch scry core scans and optional token replay for GLM Loop, Inkling Mini, and LoomVResLoopPlus / LoomVResLoopV12 (FP32 & GeoQ4) looped checkpoints (with resolvent holomorphy, Euler log-det, canonical loop height, Cartan-Dieudonne Householder manifold diagnostics, and V0 Split-RAM ratio).
import json
from pathlib import Path

import numpy as np

from .cohomological_spectral import (
    canonical_loop_height,
    layer_euler_logdet_spectrum,
    resolvent_holomorphy_audit,
)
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


def _unpack_affine_q4(packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, *, bits: int = 4, group_size: int = 64) -> np.ndarray:
    """Pure-CPU NumPy dequantizer matching MLX affine uint32 group quantization (LSB-first)."""
    per_word = 32 // int(bits)
    mask = np.uint32((1 << int(bits)) - 1)
    shifts = np.arange(0, 32, int(bits), dtype=np.uint32)
    q = ((packed.astype(np.uint32)[..., None] >> shifts) & mask).reshape(packed.shape[0], packed.shape[1] * per_word).astype(np.float64)
    return q * np.repeat(scales.astype(np.float64), int(group_size), axis=1) + np.repeat(biases.astype(np.float64), int(group_size), axis=1)


def _shannon_erank(mat: np.ndarray) -> float:
    """Compute Shannon effective rank exp(-sum p log p) of a 2D matrix in FP64."""
    sv = np.linalg.svd(np.asarray(mat, dtype=np.float64), compute_uv=False)
    e = sv * sv
    tot = float(np.sum(e))
    if tot <= 1e-30:
        return 0.0
    p = e / tot
    p = p[p > 1e-30]
    return float(np.exp(-np.sum(p * np.log(p))))


def _scan_loom_vresloop(path: Path) -> dict:
    """Pure-CPU spectral/cohomological scan of a LoomVResLoopPlus or LoomVResLoopV12 checkpoint."""
    from safetensors import safe_open

    if (path / "config_geoq4.json").is_file() and (path / "weights_geoq4.safetensors").is_file():
        meta = json.loads((path / "config_geoq4.json").read_text())
        cfg = meta.get("cfg", meta)
        gq = meta.get("geoq4", {"bits": 4, "group_size": 64})
        bits, gs = int(gq.get("bits", 4)), int(gq.get("group_size", 64))
        st_path = path / "weights_geoq4.safetensors"
        fmt = "loom_vres_loop_geoq4"
    elif (path / "weights_fp32.safetensors").is_file() and (path / "config.json").is_file():
        meta = json.loads((path / "config.json").read_text())
        cfg = meta.get("cfg", meta)
        bits, gs = 4, 64
        st_path = path / "weights_fp32.safetensors"
        fmt = "loom_vres_loop_fp32"
    elif (path / "geoq4" / "config_geoq4.json").is_file() and (path / "geoq4" / "weights_geoq4.safetensors").is_file():
        meta = json.loads((path / "geoq4" / "config_geoq4.json").read_text())
        cfg = meta.get("cfg", meta)
        gq = meta.get("geoq4", {"bits": 4, "group_size": 64})
        bits, gs = int(gq.get("bits", 4)), int(gq.get("group_size", 64))
        st_path = path / "geoq4" / "weights_geoq4.safetensors"
        fmt = "loom_vres_loop_geoq4"
    else:
        st_cands = sorted(path.glob("weights_LoomVResLoop*.safetensors"))
        res_cands = sorted(path.glob("result_LoomVResLoop*.json"))
        st_path = st_cands[0]
        meta = json.loads(res_cands[0].read_text()) if res_cands else {}
        cfg = meta.get("cfg", meta.get("config", {}))
        bits, gs = 4, 64
        fmt = "loom_vres_loop_fp32"

    core_ops: list[np.ndarray] = []
    cartan_info: dict | None = None
    v0_info: dict | None = None
    with safe_open(str(st_path), framework="numpy") as sf:
        keys = set(sf.keys())

        def _get_mat(prefix: str) -> np.ndarray:
            w = sf.get_tensor(f"{prefix}.weight")
            if f"{prefix}.scales" in keys:
                return _unpack_affine_q4(w, sf.get_tensor(f"{prefix}.scales"), sf.get_tensor(f"{prefix}.biases"), bits=bits, group_size=gs)
            return np.asarray(w, dtype=np.float64)

        n_core_inferred = sum(1 for k in keys if k.startswith("core.") and k.endswith(".attn.o_proj.weight"))
        n_core = int(cfg.get("core_layers") or n_core_inferred or 3)
        o0_shape = sf.get_slice("core.0.attn.o_proj.weight").get_shape()
        d_model = int(cfg.get("d_model") or o0_shape[0])
        if "n_heads" in cfg:
            n_heads = int(cfg["n_heads"])
        elif "prelude.0.attn.q_norm.weight" in keys:
            n_heads = d_model // int(sf.get_slice("prelude.0.attn.q_norm.weight").get_shape()[0])
        else:
            n_heads = 16
        d_h = d_model // n_heads
        if "n_kv_heads" in cfg:
            n_kv = int(cfg["n_kv_heads"])
        else:
            n_kv = int(sf.get_slice("core.0.attn.v_proj.weight").get_shape()[0]) // d_h
        repeat = n_heads // n_kv

        for li in range(n_core):
            wo = _get_mat(f"core.{li}.attn.o_proj")
            wv = _get_mat(f"core.{li}.attn.v_proj")
            v_exp = np.repeat(wv.reshape(n_kv, d_h, d_model), repeat, axis=0).reshape(d_model, d_model)
            core_ops.append((wo @ v_exp) / float(n_heads))

        if "gate.du_proj.weight" in keys and "gate.u1_proj.weight" in keys:
            w_du = _get_mat("gate.du_proj")
            w_u1 = _get_mat("gate.u1_proj")
            du_fro = float(np.linalg.norm(w_du, ord="fro"))
            u1_fro = float(np.linalg.norm(w_u1, ord="fro"))
            cartan_info = {
                "n_pairs": max(1, int(w_du.shape[0]) // d_model),
                "d_orth": int(w_du.shape[1]),
                "du_proj_fro": round(du_fro, 6),
                "du_proj_erank": round(_shannon_erank(w_du), 4),
                "u1_proj_fro": round(u1_fro, 6),
                "u1_proj_erank": round(_shannon_erank(w_u1), 4),
                "du_to_u1_ratio": round(du_fro / max(u1_fro, 1e-12), 6),
            }

        core_vlam = [
            float(1.0 / (1.0 + np.exp(-float(np.asarray(sf.get_tensor(f"core.{li}.attn.v_lambda")).reshape(-1)[0]))))
            for li in range(n_core)
            if f"core.{li}.attn.v_lambda" in keys
        ]
        exit_vlam = [
            float(1.0 / (1.0 + np.exp(-float(np.asarray(sf.get_tensor(f"exit_layers.{ei}.attn.v_lambda")).reshape(-1)[0]))))
            for ei in range(2)
            if f"exit_layers.{ei}.attn.v_lambda" in keys
        ]
        if core_vlam and exit_vlam:
            c_min = max(min(core_vlam), 1e-12)
            e_max = max(exit_vlam)
            v0_info = {
                "core_sigmoid": [round(v, 6) for v in core_vlam],
                "exit_sigmoid": [round(v, 6) for v in exit_vlam],
                "split_ram_ratio": round(e_max / c_min, 3),
            }

    loop_prod = np.eye(d_model, dtype=np.float64)
    for op in core_ops:
        loop_prod = op @ loop_prod
    u_l, _, _ = np.linalg.svd(loop_prod, full_matrices=False)
    r_sub = min(32, d_model)
    q_sub = u_l[:, :r_sub]
    z_gate = 0.63
    p_core_sub = q_sub.T @ loop_prod @ q_sub
    j_iter = (1.0 - z_gate) * np.eye(r_sub, dtype=np.float64) + z_gate * p_core_sub

    euler = layer_euler_logdet_spectrum(core_ops, subspace_basis=q_sub)
    holo = resolvent_holomorphy_audit(j_iter)
    raw_holo = resolvent_holomorphy_audit(p_core_sub)

    rng = np.random.default_rng(20261227)
    b_in = rng.standard_normal(r_sub)
    h = np.zeros(r_sub, dtype=np.float64)
    traj = [h.copy()]
    for _ in range(12):
        h = j_iter @ h + z_gate * b_in
        traj.append(h.copy())
    height = canonical_loop_height(np.stack(traj, axis=0), halt_rel_tol=0.02)

    report = {
        "model": fmt,
        "architecture": "LoomVResLoopV12" if cartan_info is not None else "LoomVResLoopPlus",
        "snapshot": path.resolve().name,
        "core_layers": n_core,
        "d_model": d_model,
        "k_eval_loops": int(cfg.get("k_eval_loops", 4)),
        "assumed_z_gate": z_gate,
        "audit_scope": "static_projected_linearized_recurrence",
        "layer_euler_logdet": euler,
        "resolvent_holomorphy": holo,
        "raw_resolvent_holomorphy": raw_holo,
        "canonical_loop_height": height,
    }
    if cartan_info is not None:
        report["cartan_householder"] = cartan_info
    if v0_info is not None:
        report["v0_split_ram"] = v0_info
    return report


def _is_loom_vresloop_dir(path: Path) -> bool:
    if (path / "config_geoq4.json").is_file() and (path / "weights_geoq4.safetensors").is_file():
        return True
    if (path / "geoq4" / "config_geoq4.json").is_file() and (path / "geoq4" / "weights_geoq4.safetensors").is_file():
        return True
    if (path / "weights_fp32.safetensors").is_file() and (path / "config.json").is_file():
        cfg = json.loads((path / "config.json").read_text())
        if "core_layers" in cfg or str(cfg.get("model_type", "")).startswith("loom_vres_loop"):
            return True
    return bool(list(path.glob("weights_LoomVResLoop*.safetensors")))


def run(path, tokens):
    if _is_loom_vresloop_dir(path):
        if tokens is not None:
            raise ValueError("--token-ids is not supported for pure-CPU LoomVResLoop checkpoints")
        return _scan_loom_vresloop(path)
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
