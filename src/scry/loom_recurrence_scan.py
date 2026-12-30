# Depends on: __future__, json, math, pathlib, time, typing, numpy, safetensors, scry.{loop_scan,recurrence_geometry,recurrence_scan}.
# Provides: Pure-CPU zero-data Loom looped-core recurrence & 2D spatiotemporal static anatomy scanner (`scan_loom_recurrence`) extracting per-layer NoPE n-gram taps, V0 Split-RAM weights, OV/Stein-MLP operators, and 2D (layer, pass) knockout sensitivity.
"""Pure-CPU zero-data recurrence and 2D spatiotemporal scanner for LoomVResLoop checkpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .loop_scan import _unpack_affine_q4
from .recurrence_geometry import (
    analyze_noncommutative_core,
    analyze_schedule_geometry,
    analyze_spatiotemporal_knockout,
    project_ov_operator,
    swiglu_stein_jacobian,
)
from .recurrence_scan import build_canonical_basis, default_schedules, readout_top_right_basis, top_eigh_cols


def _resolve_loom_ckpt(path: Path) -> tuple[Path, dict[str, Any], int, int]:
    if path.is_file() and path.suffix == ".safetensors":
        st_path = path
        res_cands = sorted(path.parent.glob("result_LoomVResLoop*.json"))
        cfg_p = path.parent / "config.json"
        meta = json.loads(cfg_p.read_text()) if cfg_p.is_file() else (json.loads(res_cands[0].read_text()) if res_cands else {})
        return st_path, meta.get("cfg", meta.get("config", meta)), 4, 64
    if (path / "config_geoq4.json").is_file() and (path / "weights_geoq4.safetensors").is_file():
        meta = json.loads((path / "config_geoq4.json").read_text())
        gq = meta.get("geoq4", {"bits": 4, "group_size": 64})
        return path / "weights_geoq4.safetensors", meta.get("cfg", meta), int(gq.get("bits", 4)), int(gq.get("group_size", 64))
    if (path / "weights_fp32.safetensors").is_file() and (path / "config.json").is_file():
        meta = json.loads((path / "config.json").read_text())
        return path / "weights_fp32.safetensors", meta.get("cfg", meta), 4, 64
    st_cands = sorted(path.glob("weights_LoomVResLoop*.safetensors"))
    if not st_cands:
        raise FileNotFoundError(f"No LoomVResLoop safetensors checkpoint found in {path}")
    res_cands = sorted(path.glob("result_LoomVResLoop*.json"))
    meta = json.loads(res_cands[0].read_text()) if res_cands else {}
    return st_cands[0], meta.get("cfg", meta.get("config", {})), 4, 64


def scan_loom_recurrence(
    ckpt_path: Path,
    *,
    subspace_rank: int = 64,
    include_mlp: bool = True,
    fold_norms: bool = True,
    eta_eval: float = 0.25,
) -> dict[str, Any]:
    """Zero-data noncommutative core, schedule geometry, and 2D (layer, pass) knockout scan for Loom."""
    from safetensors import safe_open

    t0 = time.time()
    p = Path(ckpt_path).expanduser()
    st_path, cfg, bits, gs = _resolve_loom_ckpt(p)

    with safe_open(str(st_path), framework="numpy") as sf:
        keys = set(sf.keys())

        def _get(key: str) -> np.ndarray | None:
            if key not in keys:
                return None
            w = sf.get_tensor(key)
            pref = key[:-7] if key.endswith(".weight") else ""
            if pref and f"{pref}.scales" in keys:
                return _unpack_affine_q4(w, sf.get_tensor(f"{pref}.scales"), sf.get_tensor(f"{pref}.biases"), bits=bits, group_size=gs)
            return np.asarray(w, dtype=np.float64)

        n_core = sum(1 for k in keys if k.startswith("core.") and k.endswith(".attn.o_proj.weight"))
        n_pre = sum(1 for k in keys if k.startswith("prelude.") and k.endswith(".attn.o_proj.weight"))
        n_exit = sum(1 for k in keys if k.startswith("exit_layers.") and k.endswith(".attn.o_proj.weight"))
        o0 = _get("core.0.attn.o_proj.weight")
        if o0 is None or n_core < 2:
            raise ValueError(f"Expected >=2 core layers in {st_path}, found {n_core}")
        d_model = int(o0.shape[0])
        if "n_heads" in cfg:
            n_heads = int(cfg["n_heads"])
        elif "core.0.attn.q_norm.weight" in keys:
            n_heads = d_model // int(sf.get_slice("core.0.attn.q_norm.weight").get_shape()[0])
        else:
            n_heads = max(1, d_model // 64)
        d_h = d_model // n_heads
        n_kv = int(cfg.get("n_kv_heads") or (sf.get_slice("core.0.attn.v_proj.weight").get_shape()[0] // d_h))

        pm_arr = _get("prelude_mix")
        prelude_mix = float(pm_arr.reshape(-1)[0]) if pm_arr is not None else 0.15

        w_emb = _get("embed.weight")
        q_read_full = readout_top_right_basis(w_emb, min(32, subspace_rank // 2)) if w_emb is not None else None
        del w_emb

        write_gram = np.zeros((d_model, d_model), dtype=np.float64)
        pre_gram = np.zeros((d_model, d_model), dtype=np.float64)
        for pref, cnt in (("prelude", n_pre), ("core", n_core), ("exit_layers", n_exit)):
            for idx in range(cnt):
                wo = _get(f"{pref}.{idx}.attn.o_proj.weight")
                if wo is None:
                    continue
                n2 = float(np.sum(wo * wo))
                if n2 > 1e-30:
                    write_gram += (wo @ wo.T) / n2
                    if pref == "prelude":
                        pre_gram += (wo @ wo.T) / n2

        q_basis, r_out = build_canonical_basis(write_gram, readout_basis_full=q_read_full, rank=subspace_rank)
        e_in = None
        if n_pre > 0 and float(np.sum(pre_gram)) > 1e-30:
            q_pre = top_eigh_cols(0.5 * (pre_gram + pre_gram.T), min(16, q_basis.shape[1] // 2))
            e_in = q_basis.T @ q_pre

        eye_r = np.eye(q_basis.shape[1], dtype=np.float64)
        ov_ops: list[np.ndarray] = []
        full_ops: list[np.ndarray] = []
        layer_anatomy: list[dict[str, Any]] = []
        for li in range(n_core):
            cp = f"core.{li}"
            wv, wo = _get(f"{cp}.attn.v_proj.weight"), _get(f"{cp}.attn.o_proj.weight")
            an_pre = _get(f"{cp}.attn_norm.weight") if fold_norms else None
            an_post = _get(f"{cp}.post_attn_norm.weight") if fold_norms else None
            a_ov = project_ov_operator(wv, wo, n_heads, n_kv, basis=q_basis, pre_norm=an_pre, post_norm=an_post)
            ov_ops.append(eye_r + a_ov)

            sv_ov = np.linalg.svd(a_ov, compute_uv=False)
            ov_trace_sign = float(np.trace(a_ov) / max(float(np.sum(sv_ov)), 1e-30))
            vlam_arr = _get(f"{cp}.attn.v_lambda")
            vlam_sig = float(1.0 / (1.0 + math.exp(-float(vlam_arr.reshape(-1)[0])))) if vlam_arr is not None else None
            nq = _get(f"{cp}.attn.nope_tap.nope_tap_q")
            nk = _get(f"{cp}.attn.nope_tap.nope_tap_k")
            has_nope = (nq is not None) or (nk is not None)
            nope_q_rms = round(float(np.sqrt(np.mean(nq * nq))), 5) if nq is not None else 0.0
            nope_k_rms = round(float(np.sqrt(np.mean(nk * nk))), 5) if nk is not None else 0.0

            j_mlp_frob = 0.0
            if include_mlp and f"{cp}.mlp.gate_proj.weight" in keys:
                j_mlp = swiglu_stein_jacobian(
                    _get(f"{cp}.mlp.gate_proj.weight"),
                    _get(f"{cp}.mlp.up_proj.weight"),
                    _get(f"{cp}.mlp.down_proj.weight"),
                    basis=q_basis,
                    pre_norm=(_get(f"{cp}.mlp_norm.weight") if fold_norms else None),
                    post_norm=(_get(f"{cp}.post_mlp_norm.weight") if fold_norms else None),
                )
                j_mlp_frob = float(np.linalg.norm(j_mlp, "fro"))
                full_ops.append((eye_r + j_mlp) @ (eye_r + a_ov))
            else:
                full_ops.append(eye_r + a_ov)

            layer_anatomy.append({
                "layer": li,
                "ov_frob": round(float(np.linalg.norm(a_ov, "fro")), 5),
                "ov_trace_sign": round(ov_trace_sign, 5),
                "stein_mlp_frob": round(j_mlp_frob, 5),
                "v0_v_lambda_sigmoid": round(vlam_sig, 6) if vlam_sig is not None else None,
                "has_nope_ngram_tap": bool(has_nope),
                "nope_tap_q_rms": nope_q_rms,
                "nope_tap_k_rms": nope_k_rms,
            })

    scheds = default_schedules(n_core)
    eta_loom = float(np.clip(1.0 - prelude_mix, 0.05, 1.0))

    def _audit_ops(ops: list[np.ndarray]) -> dict[str, Any]:
        return {
            "noncommutative_core": analyze_noncommutative_core(ops),
            "spatiotemporal_knockout_k4": analyze_spatiotemporal_knockout(
                ops, k_passes=4, mode="prelude", eta=eta_loom, input_basis=e_in, readout_basis=r_out,
            ),
            "anchored_uloop_final": analyze_schedule_geometry(
                ops, scheds, mode="anchored", eta=eta_eval, exit_average=False, input_basis=e_in, readout_basis=r_out,
            ),
            "anchored_uloop_avg": analyze_schedule_geometry(
                ops, scheds, mode="anchored", eta=eta_eval, exit_average=True, input_basis=e_in, readout_basis=r_out,
            ),
            "prelude_loom_mix": analyze_schedule_geometry(
                ops, scheds, mode="prelude", eta=eta_loom, exit_average=False, input_basis=e_in, readout_basis=r_out,
            ),
            "unanchored": analyze_schedule_geometry(
                ops, scheds, mode="unanchored", exit_average=False, input_basis=e_in, readout_basis=r_out,
            ),
        }

    return {
        "schema": "scry.recurrence.v1",
        "kind": "loom_vres_loop",
        "checkpoint": str(st_path),
        "n_core_layers": n_core,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "prelude_mix": round(prelude_mix, 6),
        "subspace_rank": int(q_basis.shape[1]),
        "fold_norms": bool(fold_norms),
        "audit_scope": "zero_data_static_projected_operators",
        "approximations": (
            "Level 1 static OV (alpha=1/H) + Level 3 Gaussian-Stein expected SwiGLU Jacobian; "
            "omits learned Householder/SO(2) runtime gates and input-dependent attention probabilities."
        ),
        "core_layer_anatomy": layer_anatomy,
        "ov_only": _audit_ops(ov_ops),
        "ov_plus_stein_mlp": _audit_ops(full_ops) if include_mlp else None,
        "elapsed_sec": round(time.time() - t0, 2),
    }
