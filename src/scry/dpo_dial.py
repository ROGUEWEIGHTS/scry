# Depends on: __future__, gc, json, math, pathlib, sys, time, typing, numpy, scry.{forensics_cli,remote_fetch,weight_mindread}.
# Provides: Pure-CPU zero-download DPO Diversity Dial extractor (`extract_lowrank_dial_factors`, `apply_lowrank_dial_np`, `select_dpo_dial_keys`, `extract_remote_dpo_dial`, `format_dpo_dial_summary`) isolating compact rank-r post-training steering spikes into a reversible runtime dial.
"""Zero-download DPO Diversity Dial extractor (`scry-audit dpo-dial`)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from . import weight_mindread as WM
from .remote_fetch import RemoteSafetensors

DEFAULT_DIAL_MODULES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.o_proj",
    "mlp.down_proj",
)


def extract_lowrank_dial_factors(
    w_pre: np.ndarray, w_post: np.ndarray, *, rank: int = 4, seed: int = 7
) -> dict[str, Any]:
    """Compute exact FP64 top-`rank` SVD factors `(U, S, V)` and energy concentration of `W_post - W_pre`."""
    wp = np.asarray(w_pre, dtype=np.float64)
    wt = np.asarray(w_post, dtype=np.float64)
    if wp.ndim != 2 or wt.ndim != 2 or wp.shape != wt.shape:
        raise ValueError(f"Expected matching 2D matrices, got {wp.shape} vs {wt.shape}")
    dw = wt - wp
    e_tot = float(np.sum(dw * dw))
    if e_tot <= 1e-24:
        r0 = min(int(rank), dw.shape[0], dw.shape[1])
        return {
            "u": np.zeros((dw.shape[0], r0), dtype=np.float32),
            "s": np.zeros((r0,), dtype=np.float32),
            "v": np.zeros((dw.shape[1], r0), dtype=np.float32),
            "frob_norm": 0.0,
            "top1_e": 0.0,
            "top_r_e": 0.0,
            "shape": [int(dw.shape[0]), int(dw.shape[1])],
        }
    r = min(int(rank), dw.shape[0], dw.shape[1])
    u, s, v = WM.top_svd_factors(dw, rank=r, n_iter=3, seed=seed)
    s2 = s * s
    return {
        "u": u.astype(np.float32),
        "s": s.astype(np.float32),
        "v": v.astype(np.float32),
        "frob_norm": round(math.sqrt(e_tot), 6),
        "top1_e": round(float(s2[0] / e_tot), 5),
        "top_r_e": round(min(1.0, float(np.sum(s2) / e_tot)), 5),
        "shape": [int(dw.shape[0]), int(dw.shape[1])],
    }


def apply_lowrank_dial_np(
    w_post: np.ndarray,
    u: np.ndarray,
    s: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    rank: int | None = None,
) -> np.ndarray:
    """Apply reversible low-rank dial `W_post - alpha * U_r diag(S_r) V_r^T` in FP64."""
    wt = np.asarray(w_post, dtype=np.float64)
    if float(alpha) == 0.0 or s.size == 0:
        return wt.copy()
    r = s.size if rank is None else min(int(rank), s.size)
    u64 = np.asarray(u[:, :r], dtype=np.float64)
    s64 = np.asarray(s[:r], dtype=np.float64) * float(alpha)
    v64 = np.asarray(v[:, :r], dtype=np.float64)
    return wt - (u64 * s64[None, :]) @ v64.T


def select_dpo_dial_keys(
    wmap: Mapping[str, str],
    cfg: Mapping[str, Any],
    *,
    scope: str = "all",
    modules: Sequence[str] = DEFAULT_DIAL_MODULES,
) -> list[str]:
    """Discover homologous transformer weight keys matching `scope` (`all`, `global`, `qk_exit`)."""
    from .forensics_cli import discover_probe_layout

    lay = discover_probe_layout(dict(wmap), dict(cfg))
    prefix = lay["prefix"]
    tc = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), Mapping) else cfg
    n_layers = int(tc.get("num_hidden_layers", 32))
    layer_types = list(tc.get("layer_types") or [])

    global_layers = [
        i for i in range(n_layers)
        if (i < len(layer_types) and layer_types[i] == "full_attention")
    ]
    if not global_layers:
        global_layers = list(range(n_layers))
    exit_layers = [max(0, n_layers - 2), max(0, n_layers - 1)]

    keys: list[str] = []
    if scope == "all":
        for i in range(n_layers):
            for m in modules:
                k = f"{prefix}{i}.{m}.weight"
                if k in wmap:
                    keys.append(k)
    elif scope == "global":
        target_ls = sorted(set(global_layers) | set(exit_layers))
        for i in target_ls:
            for m in modules:
                k = f"{prefix}{i}.{m}.weight"
                if k in wmap:
                    keys.append(k)
    elif scope == "qk_exit":
        for i in global_layers:
            for m in ("self_attn.q_proj", "self_attn.k_proj"):
                k = f"{prefix}{i}.{m}.weight"
                if k in wmap:
                    keys.append(k)
        for i in sorted(set(exit_layers)):
            for m in ("self_attn.o_proj", "mlp.down_proj"):
                k = f"{prefix}{i}.{m}.weight"
                if k in wmap:
                    keys.append(k)
    else:
        raise ValueError(f"Unknown scope {scope!r}; choose from 'all', 'global', 'qk_exit'")
    return sorted(set(keys))


def extract_remote_dpo_dial(
    pre_repo: str,
    post_repo: str,
    out_npz: Path | str,
    *,
    rank: int = 4,
    scope: str = "all",
    modules: Sequence[str] = DEFAULT_DIAL_MODULES,
    verbose: bool = False,
    anonymous: bool = False,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Stream layer-by-layer over HTTP-206 to build a compact reversible rank-`r` DPO Diversity Dial."""
    t0 = time.perf_counter()
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    per_tensor: dict[str, dict[str, Any]] = {}

    with RemoteSafetensors(pre_repo, anonymous=anonymous, max_bytes=max_bytes) as fp, RemoteSafetensors(
        post_repo, anonymous=anonymous, max_bytes=max_bytes
    ) as ft:
        keys = [k for k in select_dpo_dial_keys(fp.wmap, fp.cfg, scope=scope, modules=modules) if k in ft.wmap]
        if not keys:
            raise ValueError(f"No shared target matrices found between {pre_repo} and {post_repo} (scope={scope})")
        by_layer: dict[int, list[str]] = {}
        for k in keys:
            parts = k.split(".")
            li = next((int(p) for p in parts if p.isdigit()), 0)
            by_layer.setdefault(li, []).append(k)

        for li in sorted(by_layer):
            ks = by_layer[li]
            wp = fp.fetch(ks)
            wt = ft.fetch(ks)
            for k in ks:
                if wp[k].shape != wt[k].shape:
                    continue
                fac = extract_lowrank_dial_factors(wp[k], wt[k], rank=rank)
                tag = k.replace(".", "__")
                arrays[f"{tag}__u"] = fac["u"]
                arrays[f"{tag}__s"] = fac["s"]
                arrays[f"{tag}__v"] = fac["v"]
                per_tensor[k] = {
                    "shape": fac["shape"],
                    "frob_norm": fac["frob_norm"],
                    "top1_e": fac["top1_e"],
                    "top_r_e": fac["top_r_e"],
                }
            del wp, wt
            gc.collect()
            if verbose:
                print(f"[scry-audit] dpo-dial L{li:02d}: {len(ks)} matrices extracted", file=sys.stderr, flush=True)
        mb_streamed = round((fp.bytes_fetched + ft.bytes_fetched) / (1024 * 1024), 1)

    np.savez(out_p, **arrays)
    vals = list(per_tensor.values())
    tot_frob = math.sqrt(sum(float(v["frob_norm"]) ** 2 for v in vals))
    res = {
        "pre_repo": pre_repo,
        "post_repo": post_repo,
        "scope": scope,
        "rank": int(rank),
        "modules": list(modules),
        "out_npz": str(out_p),
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
        "n_tensors": len(vals),
        "total_frob_norm": round(tot_frob, 5),
        "mean_top1_e": round(float(np.mean([v["top1_e"] for v in vals])), 5) if vals else 0.0,
        "mean_top_r_e": round(float(np.mean([v["top_r_e"] for v in vals])), 5) if vals else 0.0,
        "mb_streamed": mb_streamed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "tensors": per_tensor,
    }
    meta_p = out_p.with_suffix(".json")
    meta_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def format_dpo_dial_summary(res: Mapping[str, Any]) -> str:
    """Render compact terminal report for `scry-audit dpo-dial`."""
    return "\n".join([
        f"scry-audit dpo-dial | {res['pre_repo']} -> {res['post_repo']}",
        f"  Scope: {res['scope']} | Rank: {res['rank']} | Tensors: {res['n_tensors']} | Total dW norm: {res['total_frob_norm']:.4f}",
        f"  Captured energy: top-1 = {res['mean_top1_e']*100:.1f}% | top-{res['rank']} = {res['mean_top_r_e']*100:.1f}%",
        f"  Saved dial: {res['out_npz']} ({res['size_mb']:.2f} MB) | Streamed {res['mb_streamed']:.1f} MB in {res['elapsed_s']:.1f}s",
    ])
