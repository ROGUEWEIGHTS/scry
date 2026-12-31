# Depends on: __future__, argparse, json, math, os, re, time, pathlib, typing, numpy, safetensors, scry.swiglu_regime_mri, scry.differential_mri.
# Provides: Pure-CPU zero-data longitudinal `scry` training-time MRI (`scan_checkpoint_scry`, `watch_training_run`, `scry-watch` CLI incl. `--diff` and longitudinal `diff_vs_prev` + gate saturation alarms) with zero GPU allocation.
"""Pure-CPU zero-data longitudinal scry training-time MRI watcher (`scry-watch`)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Sequence

import numpy as np
from safetensors import safe_open
from .differential_mri import compact_watch_diff, gate_geometry_alarms, summarize_checkpoint_diff
from .swiglu_regime_mri import analyze_swiglu_regime, summarize_swiglu_depth_profile


def _load_tensors_cpu(ckpt_path: Path) -> dict[str, np.ndarray]:
    """Load floating-point safetensors strictly on CPU as FP32 arrays (skips integer metadata tensors losslessly)."""
    out: dict[str, np.ndarray] = {}
    bf16_keys: list[str] = []
    with safe_open(str(ckpt_path), framework="numpy") as f:
        for k in f.keys():
            dt = str(f.get_slice(k).get_dtype())
            if dt == "BF16": bf16_keys.append(k)
            elif dt in ("F16", "F32", "F64"): out[k] = np.asarray(f.get_tensor(k), dtype=np.float32)
    if bf16_keys:
        with ckpt_path.open("rb") as fh:
            hlen = int.from_bytes(fh.read(8), "little")
            hdr, base = json.loads(fh.read(hlen).decode("utf-8")), 8 + hlen
            for k in bf16_keys:
                s0, s1 = int(hdr[k]["data_offsets"][0]), int(hdr[k]["data_offsets"][1])
                fh.seek(base + s0)
                u16 = np.frombuffer(fh.read(s1 - s0), dtype="<u2").reshape(tuple(int(x) for x in hdr[k]["shape"]))
                out[k] = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return out


def _sigmoid(x: float) -> float: return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def _svd_summary(w: np.ndarray, top_k: int = 16, return_u: int = 0) -> tuple[dict[str, Any], np.ndarray | None]:
    w64 = np.asarray(w, dtype=np.float64)
    if return_u > 0:
        u, s, _ = np.linalg.svd(w64, full_matrices=False)
        u_sub = u[:, : min(return_u, u.shape[1])].copy()
    else:
        s, u_sub = np.linalg.svd(w64, compute_uv=False), None
    s2 = s ** 2
    tot = max(float(np.sum(s2)), 1e-30)
    p = s2 / tot
    er = math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30)))))
    m, n = w64.shape
    mn, mx_dim = min(m, n), max(m, n)
    med_s = float(np.median(s)) if s.size else 0.0
    mp_spikes = int(np.sum(s > med_s * (1.0 + math.sqrt(mn / max(1.0, mx_dim))) * 1.15)) if med_s > 0 else 0
    er_idx = max(1, min(mn - 2, int(round(er))))
    return {
        "shape": [int(m), int(n)], "fro": round(math.sqrt(tot), 4),
        "smax": round(float(s[0]), 4) if s.size else 0.0,
        "s_ratio_12": round(float(s[0] / max(s[1], 1e-12)), 4) if s.size >= 2 else 1.0,
        "erank": round(er, 2), "erank_frac": round(er / max(1, mn), 4),
        "gap_at_erank": round(float(s[er_idx] / max(s[er_idx - 1], 1e-12)), 5) if s.size > er_idx else 1.0,
        "gap_143_over_142": round(float(s[142] / max(s[141], 1e-12)), 5) if s.size > 142 else None,
        "mp_spikes": mp_spikes, "top_sv": [round(float(x), 4) for x in s[:top_k]],
    }, u_sub


def _subspace_overlap(u_a: np.ndarray, u_b: np.ndarray) -> dict[str, Any]:
    if u_a.shape[0] != u_b.shape[0]: return {"mean_cos": 0.0, "max_cos": 0.0, "theta1_rad": 0.0, "grassmann_dist": 0.0}
    c = np.clip(np.linalg.svd(u_a.T @ u_b, compute_uv=False), 0.0, 1.0)
    angles = np.arccos(c)
    return {"mean_cos": round(float(np.mean(c)), 5), "max_cos": round(float(np.max(c)), 5), "theta1_rad": round(float(angles[0]), 5), "grassmann_dist": round(float(np.linalg.norm(angles)), 5)}


def _gini(vals: np.ndarray) -> float:
    v = np.sort(np.abs(np.asarray(vals, dtype=np.float64).reshape(-1)))
    if v.size == 0 or float(np.sum(v)) <= 1e-30: return 0.0
    return float((2.0 * np.sum(np.arange(1, v.size + 1, dtype=np.float64) * v)) / (v.size * np.sum(v)) - (v.size + 1.0) / v.size)


def _k_proj_w(raw: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    k_std = f"{prefix}.attn.k_proj.weight"
    return raw[k_std] if k_std in raw else raw[f"{prefix}.attn.k_proj.base.weight"]


def _block_ov_qk(raw: dict[str, np.ndarray], prefix: str, n_heads: int, n_kv: int, head_dim: int, crossed: bool):
    wq, wk, wv, wo = raw[f"{prefix}.attn.q_proj.weight"], _k_proj_w(raw, prefix), raw[f"{prefix}.attn.v_proj.weight"], raw[f"{prefix}.attn.o_proj.weight"]
    rep, ovs, qs, ks = n_heads // n_kv, [], [], []
    for h in range(n_heads):
        k_idx, v_idx = h // rep, ((h % n_kv) if crossed else (h // rep))
        ovs.append(wo[:, h * head_dim : (h + 1) * head_dim] @ wv[v_idx * head_dim : (v_idx + 1) * head_dim, :])
        qs.append(wq[h * head_dim : (h + 1) * head_dim, :])
        ks.append(wk[k_idx * head_dim : (k_idx + 1) * head_dim, :])
    return ovs, qs, ks


def _audit_embedding_sphere(emb: np.ndarray) -> dict[str, Any]:
    w = np.asarray(emb, dtype=np.float64)
    norms = np.linalg.norm(w, axis=1)
    r_mean, r_std = float(np.mean(norms)), float(np.std(norms))
    w_unit = w / np.maximum(norms[:, None], 1e-12)
    s_raw, s_u = np.linalg.svd(w.T @ w, compute_uv=False), np.linalg.svd(w_unit.T @ w_unit, compute_uv=False)
    p_raw = np.maximum(s_raw, 0.0) / max(float(np.sum(np.maximum(s_raw, 0.0))), 1e-30)
    p_u = np.maximum(s_u, 0.0) / max(float(np.sum(np.maximum(s_u, 0.0))), 1e-30)
    return {
        "vocab_size": int(w.shape[0]), "d_model": int(w.shape[1]), "r_mean": round(r_mean, 4), "r_std": round(r_std, 4),
        "r_cv": round(r_std / max(r_mean, 1e-12), 5), "radial_var_frac": round(float(np.var(norms) / max(float(np.mean(norms ** 2)), 1e-12)), 6),
        "erank_raw": round(math.exp(-float(np.sum(p_raw * np.log(np.maximum(p_raw, 1e-30))))), 2),
        "erank_unit": round(math.exp(-float(np.sum(p_u * np.log(np.maximum(p_u, 1e-30))))), 2),
        "unit_mean_vec_norm": round(float(np.linalg.norm(np.mean(w_unit, axis=0))), 5), "top_sv": [round(math.sqrt(max(float(x), 0.0)), 3) for x in s_raw[:16]],
    }


def scan_checkpoint_scry(
    ckpt_path: Path, *, meta: dict[str, Any] | None = None, prev_bases: dict[str, Any] | None = None,
    basis_rank: int = 16, track_diff_prev: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full zero-data CPU `scry` 3D geometry MRI on one looped checkpoint."""
    t0 = time.perf_counter()
    raw = _load_tensors_cpu(Path(ckpt_path))
    nan_cnt, max_abs, max_name = 0, 0.0, ""
    for k, arr in raw.items():
        if not np.all(np.isfinite(arr)):
            nan_cnt += 1
        ma = float(np.max(np.abs(arr))) if arr.size else 0.0
        if ma > max_abs:
            max_abs, max_name = ma, k

    d_model = int(raw["embed.weight"].shape[1])
    head_dim = int(raw["prelude.0.attn.q_norm.weight"].shape[0])
    n_heads = d_model // head_dim
    n_kv = int(_k_proj_w(raw, "prelude.0").shape[0]) // head_dim
    prefixes = [p for p in ("prelude.0", "prelude.1", "core.0", "core.1", "core.2", "core.3", "exit_layers.0", "exit_layers.1") if f"{p}.attn.q_proj.weight" in raw]
    blocks_out, cached_ovqk, cur_bases, swiglu_profs = {}, {}, {}, []
    total_dead, total_heads = 0, 0

    for pref in prefixes:
        ovs, qs, ks = _block_ov_qk(raw, pref, n_heads, n_kv, head_dim, crossed=(pref == "prelude.0"))
        cached_ovqk[pref] = (ovs, qs, ks)
        fros = [round(float(np.linalg.norm(ov, ord="fro")), 3) for ov in ovs]
        dead = sum(1 for f in fros if f < 1e-3)
        total_dead, total_heads = total_dead + dead, total_heads + len(fros)
        vl_k, sk_k, mlp_down = f"{pref}.attn.v_lambda", f"{pref}.attn.sink_logit", raw[f"{pref}.mlp.down_proj.weight"]
        sinks = raw[sk_k].reshape(-1) if sk_k in raw else None
        mlp_sum, u_mlp = _svd_summary(mlp_down, top_k=12, return_u=basis_rank)
        if u_mlp is not None: cur_bases[f"{pref}.mlp.down_proj"] = u_mlp
        mlp_reg = None
        if f"{pref}.mlp.gate_proj.weight" in raw and f"{pref}.mlp.up_proj.weight" in raw:
            mlp_reg = analyze_swiglu_regime(raw[f"{pref}.mlp.gate_proj.weight"], raw[f"{pref}.mlp.up_proj.weight"], mlp_down, pre_norm=raw.get(f"{pref}.norm2.weight", raw.get(f"{pref}.mlp_norm.weight")))
            swiglu_profs.append(mlp_reg)
        q_sum, _ = _svd_summary(raw[f"{pref}.attn.q_proj.weight"], top_k=8)
        k_sum, _ = _svd_summary(_k_proj_w(raw, pref), top_k=8)
        v_sum, _ = _svd_summary(raw[f"{pref}.attn.v_proj.weight"], top_k=8)
        vl_sig, ov_mean = (round(_sigmoid(float(raw[vl_k].item())), 5) if vl_k in raw else None), round(float(np.mean(fros)), 3)
        blocks_out[pref] = {
            "ov_fro_min": min(fros), "ov_fro_mean": ov_mean, "ov_fro_max": max(fros),
            "dynamic_ov_fro": (round((1.0 - vl_sig) * ov_mean, 3) if vl_sig is not None else ov_mean),
            "ov_fro_per_head": fros, "dead_heads": dead, "v_lambda_sig": vl_sig,
            "sink_logits": ([round(float(x), 3) for x in sinks.tolist()] if sinks is not None else None),
            "q_erank": q_sum["erank"], "k_erank": k_sum["erank"], "v_erank": v_sum["erank"],
            "mlp_down": mlp_sum, "mlp_write_gini": round(_gini(np.linalg.norm(mlp_down, axis=0)), 5), "mlp_swiglu_regime": mlp_reg,
        }

    pair_specs = (
        ("prelude.0", "core.0", "prelude.0->core.0"), ("prelude.1", "core.0", "prelude.1->core.0"),
        ("core.0", "core.1", "core.0->core.1"), ("core.1", "core.2", "core.1->core.2"),
        ("core.2", "core.3", "core.2->core.3"), ("core.3", "core.0", "core.3->core.0 (LOOP WRAP)"),
        ("core.3", "exit_layers.0", "core.3->exit_layers.0"), ("exit_layers.0", "exit_layers.1", "exit_layers.0->exit_layers.1"),
    )
    comp_out = {}
    for src, dst, label in pair_specs:
        if src not in cached_ovqk or dst not in cached_ovqk:
            continue
        ovs_s, (qs_d, ks_d) = cached_ovqk[src][0], (cached_ovqk[dst][1], cached_ovqk[dst][2])
        q_sc, k_sc = [], []
        for ov in ovs_s[:: max(1, len(ovs_s) // 8)]:
            ov_n = float(np.linalg.norm(ov, ord="fro")) + 1e-12
            for qh, kh in zip(qs_d, ks_d):
                q_sc.append(float(np.linalg.norm(qh @ ov, ord="fro")) / (float(np.linalg.norm(qh, ord="fro")) * ov_n + 1e-12))
                k_sc.append(float(np.linalg.norm(kh @ ov, ord="fro")) / (float(np.linalg.norm(kh, ord="fro")) * ov_n + 1e-12))
        qm, km = float(np.mean(q_sc)), float(np.mean(k_sc))
        comp_out[label] = {"q_ov_mean": round(qm, 4), "k_ov_mean": round(km, 4), "q_ov_max": round(max(q_sc), 4), "k_ov_max": round(max(k_sc), 4), "ratio_q_over_k": round(qm / max(km, 1e-9), 4)}

    hh_out, u_u1, u_du = {}, None, None
    for wname in ("gate.orth_down.weight", "gate.u1_proj.weight", "gate.du_proj.weight", "gate.gate_proj.weight"):
        if wname not in raw: continue
        s_dict, u_mat = _svd_summary(raw[wname], top_k=24, return_u=(basis_rank if wname != "gate.gate_proj.weight" else 0))
        if wname in ("gate.u1_proj.weight", "gate.du_proj.weight") and raw[wname].shape[0] == d_model:
            half = d_model // 2
            b0, _ = _svd_summary(raw[wname][:half], top_k=8)
            b1, _ = _svd_summary(raw[wname][half:], top_k=8)
            s_dict.update({"block0_fro": b0["fro"], "block0_erank": b0["erank"], "block1_fro": b1["fro"], "block1_erank": b1["erank"]})
        hh_out[wname] = s_dict
        if u_mat is not None:
            cur_bases[wname] = u_mat
            if wname == "gate.u1_proj.weight": u_u1 = u_mat
            elif wname == "gate.du_proj.weight": u_du = u_mat
    if u_u1 is not None and u_du is not None: hh_out["u1_vs_du_subspace"] = _subspace_overlap(u_u1, u_du)
    if "gate.gate_proj.bias" in raw:
        zb, rb = raw["gate.gate_proj.bias"][:d_model], raw["gate.gate_proj.bias"][d_model:]
        hh_out["gate_bias"] = {"z_mean": round(float(np.mean(zb)), 4), "z_std": round(float(np.std(zb)), 4), "r_mean": round(float(np.mean(rb)), 4), "r_std": round(float(np.std(rb)), 4)}
    elif "gate.w_chan" in raw:
        wc = raw["gate.w_chan"].astype(np.float64)
        hh_out["w_chan_so2"] = {"min": round(float(wc.min()), 4), "mean": round(float(wc.mean()), 4), "max": round(float(wc.max()), 4), "std": round(float(wc.std()), 4)}
    if "loop_attn_res.loop_attn_res_alpha" in raw:
        hh_out["loop_attn_res"] = {"alpha": round(float(raw["loop_attn_res.loop_attn_res_alpha"].item()), 5), "q_norm": round(float(np.linalg.norm(raw["loop_attn_res.loop_attn_res_q"].astype(np.float64))), 4)}
    if "prelude_mix" in raw: hh_out["prelude_mix"] = round(float(raw["prelude_mix"].item()), 5)
    hh_out["geometry_alarms"] = gate_geometry_alarms(raw)

    nope_out, cur_nope_dirs = {}, {}
    prev_nope = (prev_bases or {}).get("__nope_dirs__")
    for k in sorted(raw.keys()):
        if "nope_tap" not in k: continue
        arr = raw[k].astype(np.float64)
        eff, r_lag = np.tanh(arr), np.linalg.norm(arr, axis=-1)
        v3 = np.concatenate([np.ones((arr.shape[0], 1)), arr], axis=-1)
        u3 = v3 / np.maximum(np.linalg.norm(v3, axis=-1, keepdims=True), 1e-12)
        cur_nope_dirs[k] = u3
        entry: dict[str, Any] = {
            "shape": list(arr.shape), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4),
            "absmean": round(float(np.abs(arr).mean()), 4), "eff_max": round(float(np.max(np.abs(eff))), 6),
            "eff_absmean": round(float(np.abs(eff).mean()), 5), "r_lag": [round(float(x), 4) for x in r_lag.tolist()],
        }
        if isinstance(prev_nope, dict) and k in prev_nope and prev_nope[k].shape == u3.shape:
            dw = np.linalg.norm(u3 - prev_nope[k], axis=-1)
            entry["ang_vel"] = [round(float(x), 5) for x in dw.tolist()]
            entry["ang_momentum_I"] = [round(float((r ** 2) * d_v), 5) for r, d_v in zip(r_lag.tolist(), dw.tolist())]
        nope_out[k] = entry
    cur_bases["__nope_dirs__"] = cur_nope_dirs

    emb_out = _audit_embedding_sphere(raw["embed.weight"])
    core_vls = [blocks_out[f"core.{i}"]["v_lambda_sig"] for i in range(4) if f"core.{i}" in blocks_out and blocks_out[f"core.{i}"]["v_lambda_sig"] is not None]
    min_core_vl = min(core_vls) if core_vls else 1.0
    core1_vl = (blocks_out.get("core.1", {}).get("v_lambda_sig") or min_core_vl)
    exit0_vl = blocks_out.get("exit_layers.0", {}).get("v_lambda_sig") or 0.0
    exit1_vl = blocks_out.get("exit_layers.1", blocks_out[prefixes[-1]])["v_lambda_sig"] or 0.0

    drift_out, diff_vs_prev = {}, None
    if prev_bases:
        for bname, u_cur in cur_bases.items():
            if not bname.startswith("__") and bname in prev_bases and isinstance(u_cur, np.ndarray) and isinstance(prev_bases[bname], np.ndarray) and prev_bases[bname].shape == u_cur.shape:
                drift_out[bname] = _subspace_overlap(prev_bases[bname], u_cur)
        prev_fp32 = prev_bases.get("__prev_fp32__")
        if isinstance(prev_fp32, dict) and prev_fp32:
            diff_vs_prev = compact_watch_diff(prev_fp32, raw, n_heads=n_heads, n_kv_heads=n_kv, crossed_blocks=("prelude.0",))
    if track_diff_prev:
        if sum(int(v.size) for v in raw.values()) <= 600_000_000:
            cur_bases["__prev_fp32__"] = {k: v.copy() for k, v in raw.items()}
        else:
            diff_vs_prev = {"skipped": "exceeds_600M_element_cap"}

    return {
        "meta": meta or {}, "ckpt": Path(ckpt_path).name, "scan_elapsed_s": round(time.perf_counter() - t0, 2),
        "fp8_health": {"nan_or_inf_tensors": nan_cnt, "max_abs_weight": round(max_abs, 4), "max_abs_tensor": max_name},
        "total_heads": total_heads, "total_dead_heads": total_dead,
        "v0_split_ram_ratio": round(exit1_vl / max(min_core_vl, 1e-6), 2),
        "v0_trust_rho_exit0": round(exit0_vl / max(core1_vl, 1e-6), 2),
        "v0_trust_rho_exit1": round(exit1_vl / max(core1_vl, 1e-6), 2),
        "blocks": blocks_out, "cross_loop_qov_vs_kov": comp_out, "householder_audit": hh_out,
        "nope_taps": nope_out, "embedding_sphere": emb_out, "swiglu_depth_summary": summarize_swiglu_depth_profile(swiglu_profs),
        "grassmann_drift_vs_prev": drift_out, "diff_vs_prev": diff_vs_prev,
    }, cur_bases


def _latest_log_metrics(log_path: Path, phase: str, *, expected_step: int | None = None) -> dict[str, Any]:
    cands = [log_path] + ([log_path.parent / "train.log", log_path.parent / phase / "train.log"] if log_path.name == "master.log" else [])
    target = next((p for p in cands if p.exists()), None)
    if target is None: return {}
    lines, tag, start_idx = target.read_text(errors="ignore").splitlines(), ("PHASE 2" if phase == "p2" else "PHASE 1"), 0
    for i, ln in enumerate(lines):
        if tag in ln: start_idx = i
    pat = re.compile(r"step\s+(\d+)/(\d+)\s+tok=\s*([\d.]+)M\s+loss=([\d.]+)\s+val_ppl=([\d.]+)\s+gnorm=([\d.]+)(?:\s+Ginv=([\d.]+)\s+noeth=([\d.]+))?(?:\s+exit_ud=([+-]?[\d.]+))?[^\n]*?\(([\d.]+)s\)")
    last: dict[str, Any] = {}
    for ln in lines[start_idx:]:
        if phase == "p1" and "PHASE 2" in ln: break
        m = pat.search(ln)
        if m:
            row = {"step": int(m.group(1)), "total_steps": int(m.group(2)), "tokens_m": float(m.group(3)), "train_loss": float(m.group(4)), "val_ppl": float(m.group(5)), "gnorm": float(m.group(6)), "elapsed_s": float(m.group(10))}
            if m.group(7) is not None and m.group(8) is not None: row["swiglu_g_inv"], row["swiglu_noether_rel"] = float(m.group(7)), float(m.group(8))
            if m.group(9) is not None: row["exit1_mlp_ud_cos"] = float(m.group(9))
            if expected_step is None or row["step"] == expected_step: last = row
    return last


def _ckpt_header_meta(ckpt_path: Path) -> dict[str, Any]:
    """Read authoritative `step` and `k_choices` from safetensors metadata header (zero log-regex fragility)."""
    out: dict[str, Any] = {}
    try:
        with safe_open(str(ckpt_path), framework="numpy") as sf:
            hdr = sf.metadata() or {}
        if "step" in hdr and str(hdr["step"]).isdigit(): out["step"] = int(hdr["step"])
        if "k_choices" in hdr and str(hdr["k_choices"]).strip():
            out["k_choices"] = [int(x) for x in str(hdr["k_choices"]).split(",") if x.strip().isdigit()]
    except Exception:
        pass
    if "step" not in out:
        m = re.search(r"step(\d+)", ckpt_path.name)
        if m: out["step"] = int(m.group(1))
    return out


def watch_training_run(run_dir: Path, arm: str, seed: int, poll_s: float = 20.0, *, diff_prev: bool = True) -> None:
    """Continuously archive zero-data `scry` snapshots whenever P1/P2 checkpoints update on disk."""
    out_dir = Path(run_dir) / "scry_timeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, seen_mtime, prev_bases = Path(run_dir) / "master.log", {}, None
    print(f"[scry-watch] watching {run_dir} for {arm} s{seed} -> {out_dir} (diff_prev={diff_prev})", flush=True)
    while True:
        for phase in ("p1", "p2"):
            ckpt = Path(run_dir) / phase / f"weights_{arm}_s{seed}.safetensors"
            if not ckpt.exists() or seen_mtime.get(phase, 0.0) >= ckpt.stat().st_mtime: continue
            s1, m1 = ckpt.stat().st_size, ckpt.stat().st_mtime; time.sleep(12.0)
            if not ckpt.exists() or ckpt.stat().st_size != s1 or ckpt.stat().st_mtime != m1 or s1 <= 1_000_000: continue
            hdr_meta = _ckpt_header_meta(ckpt)
            metrics = {**_latest_log_metrics(log_path, phase, expected_step=(int(hdr_meta["step"]) if "step" in hdr_meta else None)), **hdr_meta}
            step = int(metrics.get("step", 0))
            out_json = out_dir / (f"scry_{phase}_step{step:05d}.json" if step > 0 else f"scry_{phase}_t{int(m1)}.json")
            if not out_json.exists():
                rep, prev_bases = scan_checkpoint_scry(ckpt, meta={"phase": phase, "ckpt_mtime": m1, **metrics}, prev_bases=prev_bases, track_diff_prev=diff_prev)
                _write_json_atomic(out_json, json.dumps(rep, indent=2, allow_nan=False) + "\n")
                print(f"[scry-watch] captured {out_json.name} in {rep['scan_elapsed_s']}s | V0={rep['v0_split_ram_ratio']}x | dead={rep['total_dead_heads']}", flush=True)
            seen_mtime[phase] = m1
        if log_path.exists() and "PIPELINE COMPLETE" in log_path.read_text(errors="ignore"): break
        time.sleep(poll_s)


def _write_json_atomic(path: Path, text: str) -> None:
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".scry_watch_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh: fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name): os.unlink(tmp_name)
        raise


def _guard_out_path(out: Path | None, inputs: Sequence[Path]) -> None:
    if out is None: return
    out_r = out.resolve()
    for p in inputs:
        if p.resolve() == out_r or (out.exists() and p.exists() and os.path.samefile(out, p)): raise ValueError(f"Refusing to overwrite input checkpoint with --out: {out}")


def _run_diff_cli(ckpt_a: Path, ckpt_b: Path, out: Path | None) -> int:
    _guard_out_path(out, (ckpt_a, ckpt_b))
    wa, wb, nh, nkv = _load_tensors_cpu(ckpt_a), _load_tensors_cpu(ckpt_b), None, None
    if "embed.weight" in wa and "prelude.0.attn.q_norm.weight" in wa and ("prelude.0.attn.k_proj.weight" in wa or "prelude.0.attn.k_proj.base.weight" in wa):
        d, hd, kw_rows = int(wa["embed.weight"].shape[1]), int(wa["prelude.0.attn.q_norm.weight"].shape[0]), int(_k_proj_w(wa, "prelude.0").shape[0])
        if hd > 0 and d % hd == 0 and kw_rows % hd == 0 and (d // hd) % max(1, kw_rows // hd) == 0: nh, nkv = d // hd, kw_rows // hd
    rep = summarize_checkpoint_diff(wa, wb, n_heads=nh, n_kv_heads=nkv, crossed_blocks=("prelude.0",))
    rep["geometry_alarms_a"], rep["geometry_alarms_b"] = gate_geometry_alarms(wa), gate_geometry_alarms(wb)
    txt = json.dumps(rep, indent=2, allow_nan=False) + "\n"
    if out is not None: _write_json_atomic(out, txt)
    else: print(txt, end="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import sys
    from . import __version__
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ap = argparse.ArgumentParser(description="Pure-CPU zero-data longitudinal scry training MRI & checkpoint diff (`scry-watch`).")
    ap.add_argument("--version", action="version", version=f"scry-watch {__version__}")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--once", type=Path, default=None, help="Scan one Loom looped safetensors checkpoint once.")
    grp.add_argument("--diff", type=Path, nargs=2, default=None, metavar=("CKPT_A", "CKPT_B"), help="Compare two float safetensors checkpoints.")
    grp.add_argument("--watch-run", type=Path, default=None, help="Continuously watch a P1/P2 training run directory.")
    ap.add_argument("--out", type=Path, default=None, help="Atomically save JSON output (cannot match an input checkpoint).")
    ap.add_argument("--arm", default="LoomVResLoopV13Induct"); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--poll-s", type=float, default=20.0); ap.add_argument("--no-diff-prev", action="store_true")
    args = ap.parse_args(argv)
    if args.watch_run is not None and args.out is not None: ap.error("--out cannot be combined with --watch-run")
    try:
        if args.diff is not None: return _run_diff_cli(args.diff[0], args.diff[1], args.out)
        if args.once is not None:
            _guard_out_path(args.out, (args.once,)); rep, _ = scan_checkpoint_scry(args.once)
            txt = json.dumps(rep, indent=2, allow_nan=False) + "\n"
            if args.out is not None: _write_json_atomic(args.out, txt)
            else: print(txt, end="")
            return 0
        watch_training_run(args.watch_run, args.arm, args.seed, poll_s=args.poll_s, diff_prev=(not args.no_diff_prev)); return 0
    except Exception as exc:
        print(f"scry-watch error: {exc}", file=sys.stderr); return 1


if __name__ == "__main__":
    raise SystemExit(main())
