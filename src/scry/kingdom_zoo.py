# Depends on: __future__, gc, math, re, time, typing, numpy, scry.{dit_bio_mri,remote_fetch}.
# Provides: Universal cross-modality zero-data attention MRI (`discover_attention_blocks`, `expand_gqa_kv`, `scan_remote_attention_kingdom`) supporting Speech (Whisper enc/dec), Vision (DINOv2/SigLIP/CLIP), Time-Series (Chronos/T5 enc/dec), Biology (ESM-2/DNA), Diffusion (DiT/MMDiT), and Causal LLMs over HTTP-206.
"""Universal cross-modality attention geometry scanner (Periodic Table of Neural Kingdoms)."""

from __future__ import annotations

import gc
import math
import re
import time
from typing import Any

import numpy as np

from .dit_bio_mri import analyze_mha_symmetry_and_trace, depth_reuse_summary
from .remote_fetch import RemoteSafetensors


def expand_gqa_kv(w: np.ndarray, n_heads: int, n_kv: int, head_dim: int) -> np.ndarray:
    """Expand GQA K/V projection `(n_kv*hd, d)` -> `(n_heads*hd, d)` via exact head repetition."""
    arr = np.asarray(w, dtype=np.float64)
    if n_heads <= 0 or n_kv <= 0 or head_dim <= 0 or n_heads % n_kv != 0:
        raise ValueError(f"Invalid GQA head spec: n_heads={n_heads}, n_kv={n_kv}, head_dim={head_dim}")
    if arr.ndim != 2 or arr.shape[0] != n_kv * head_dim:
        raise ValueError(f"Expected K/V shape ({n_kv * head_dim}, d), got {arr.shape}")
    if n_kv == n_heads:
        return arr
    rep = n_heads // n_kv
    return np.repeat(arr.reshape(n_kv, head_dim, arr.shape[1]), rep, axis=0).reshape(n_heads * head_dim, arr.shape[1])


def _extract_head_spec(cfg: dict[str, Any], role: str, d_model: int, q_out: int, k_out: int) -> tuple[int, int, int]:
    sub = cfg
    if role == "vision" and isinstance(cfg.get("vision_config"), dict):
        sub = cfg["vision_config"]
    elif role == "text" and isinstance(cfg.get("text_config"), dict):
        sub = cfg["text_config"]
    n_h = 0
    if role == "encoder":
        n_h = int(sub.get("encoder_attention_heads") or sub.get("num_heads") or sub.get("num_attention_heads") or 0)
    elif role == "decoder":
        n_h = int(sub.get("decoder_attention_heads") or sub.get("num_heads") or sub.get("num_attention_heads") or 0)
    else:
        n_h = int(sub.get("num_attention_heads") or sub.get("num_heads") or sub.get("encoder_attention_heads") or 0)
    if n_h <= 0:
        hd = int(sub.get("head_dim") or sub.get("d_kv") or sub.get("attention_head_dim") or 64)
        n_h = max(1, q_out // max(hd, 1))
    hd = int(sub.get("head_dim") or sub.get("d_kv") or (q_out // max(n_h, 1)))
    if q_out == 2 * n_h * hd:  # Qwen3.5/3.8 gated Q
        pass
    elif n_h * hd != q_out:
        hd = q_out // max(n_h, 1)
    n_kv = max(1, k_out // max(hd, 1))
    return n_h, n_kv, hd


_PATTERNS: tuple[tuple[str, str, str, str, str, str], ...] = (
    # (role_tag, regex_for_q, k_sub, v_sub, o_sub, role_kind)
    ("whisper_enc", r"^model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".out_proj.weight", "encoder"),
    ("whisper_dec", r"^model\.decoder\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".out_proj.weight", "decoder"),
    ("siglip_vis", r"^vision_model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".out_proj.weight", "vision"),
    ("siglip_txt", r"^text_model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".out_proj.weight", "text"),
    ("dinov2", r"^encoder\.layer\.(\d+)\.attention\.attention\.query\.weight$", ".attention.key.weight", ".attention.value.weight", ".output.dense.weight", "vision"),
    ("vit_bert", r"^encoder\.layer\.(\d+)\.attention\.self\.query\.weight$", ".self.key.weight", ".self.value.weight", ".output.dense.weight", "encoder"),
    ("esm_bio", r"^esm\.encoder\.layer\.(\d+)\.attention\.self\.query\.weight$", ".self.key.weight", ".self.value.weight", ".output.dense.weight", "encoder"),
    ("t5_enc", r"^encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.q\.weight$", ".k.weight", ".v.weight", ".o.weight", "encoder"),
    ("t5_dec", r"^decoder\.block\.(\d+)\.layer\.0\.SelfAttention\.q\.weight$", ".k.weight", ".v.weight", ".o.weight", "decoder"),
    ("dit_wan", r"^blocks\.(\d+)\.self_attn\.q\.weight$", ".k.weight", ".v.weight", ".o.weight", "diffusion"),
    ("dit_diffusers", r"^transformer_blocks\.(\d+)\.attn1\.to_q\.weight$", ".to_k.weight", ".to_v.weight", ".to_out.0.weight", "diffusion"),
    ("mmdit_img", r"^transformer_blocks\.(\d+)\.attn\.to_q\.weight$", ".to_k.weight", ".to_v.weight", ".to_out.0.weight", "diffusion"),
    ("mmdit_txt", r"^transformer_blocks\.(\d+)\.attn\.add_q_proj\.weight$", ".add_k_proj.weight", ".add_v_proj.weight", ".to_add_out.weight", "diffusion"),
    ("vla_llm", r"^language_model\.model\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", "text"),
    ("musicgen_dec", r"^decoder\.model\.decoder\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".out_proj.weight", "decoder"),
    ("llm_lm", r"^model\.language_model\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", "text"),
    ("nemotron_h", r"^backbone\.layers\.(\d+)\.mixer\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", "text"),
    ("llm_std", r"^model\.layers\.(\d+)\.self_attn\.q_proj\.weight$", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", "text"),
)


def discover_attention_blocks(wmap: dict[str, str], group_filter: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Auto-discover all `(Q, K, V, O)` self-attention blocks grouped by architectural stream."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for gname, q_re, k_suf, v_suf, o_suf, role in _PATTERNS:
        if group_filter and gname != group_filter:
            continue
        pat = re.compile(q_re)
        rows: list[dict[str, Any]] = []
        for qk in wmap:
            m = pat.match(qk)
            if not m:
                continue
            li = int(m.group(1))
            if gname in ("dinov2", "vit_bert", "esm_bio"):
                base = qk.split(".attention.", 1)[0] + ".attention"
                kk, vk, ok = base + k_suf, base + v_suf, base + o_suf
            else:
                stem = qk.rsplit(".", 2)[0]
                kk, vk, ok = stem + k_suf, stem + v_suf, stem + o_suf
            if kk in wmap and vk in wmap and ok in wmap:
                rows.append({"layer": li, "role": role, "q": qk, "k": kk, "v": vk, "o": ok})
        if rows:
            groups[gname] = sorted(rows, key=lambda r: r["layer"])
    return groups


def scan_remote_attention_kingdom(
    repo: str,
    *,
    subdir: str = "",
    group: str | None = None,
    sample_layers: int = 0,
    seed: int = 2026,
    revision: str = "main",
    anonymous: bool = False,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Zero-download HTTP-206 attention kingdom MRI streaming one layer at a time across any Transformer."""
    if sample_layers < 0:
        raise ValueError(f"sample_layers must be >= 0, got {sample_layers}")
    t0 = time.perf_counter()
    layer_rows: list[dict[str, Any]] = []
    all_heads: list[dict[str, float]] = []
    ov_sks, qk_sks = [], []
    n_heads_ref, head_dim_ref = 0, 0

    with RemoteSafetensors(repo, subdir=subdir, revision=revision, anonymous=anonymous, max_bytes=max_bytes) as f:
        all_groups = discover_attention_blocks(f.wmap)
        if not all_groups:
            raise ValueError(f"No recognized self-attention blocks found in {repo}/{subdir} (sample keys: {list(f.wmap)[:6]})")
        if group:
            if group not in all_groups:
                raise ValueError(f"Attention group {group!r} not found in {repo}; available: {sorted(all_groups)}")
            gname = group
        else:
            gname = next(iter(all_groups))
        blocks = all_groups[gname]
        n_total = len(blocks)
        if sample_layers == 1 and n_total > 1:
            blocks = [blocks[n_total // 2]]
        elif sample_layers > 1 and n_total > sample_layers:
            idxs = sorted(set(int(round(i * (n_total - 1) / (sample_layers - 1))) for i in range(sample_layers)))
            blocks = [blocks[i] for i in idxs]

        cfg = f.cfg
        # Stream strictly 1 layer at a time to keep RAM < 1.5 GB even on 70B/8192D models!
        for b in blocks:
            ws = f.fetch([b["q"], b["k"], b["v"], b["o"]])
            if not all(k in ws for k in (b["q"], b["k"], b["v"], b["o"])):
                del ws
                continue
            wq, wk, wv, wo = ws[b["q"]], ws[b["k"]], ws[b["v"]], ws[b["o"]]
            d_model = int(wo.shape[0])
            n_h, n_kv, hd = _extract_head_spec(cfg, b["role"], d_model, int(wq.shape[0]), int(wk.shape[0]))
            if n_h <= 0 or n_kv <= 0 or hd <= 0 or n_h % n_kv != 0:
                del ws
                continue
            if wq.shape[0] == 2 * n_h * hd:
                wq = wq.reshape(n_h, 2, hd, d_model)[:, 0, :, :].reshape(n_h * hd, d_model)
            if (
                wq.shape != (n_h * hd, d_model)
                or wk.shape != (n_kv * hd, d_model)
                or wv.shape != (n_kv * hd, d_model)
                or wo.shape != (d_model, n_h * hd)
            ):
                del ws
                continue
            n_heads_ref, head_dim_ref = n_h, hd
            wk_e = expand_gqa_kv(wk, n_h, n_kv, hd)
            wv_e = expand_gqa_kv(wv, n_h, n_kv, hd)
            summ, hrows, ov_s, qk_s = analyze_mha_symmetry_and_trace(wq, wk_e, wv_e, wo, n_h, hd, seed=seed)
            summ["layer"] = b["layer"]
            layer_rows.append(summ)
            all_heads.extend(hrows)
            ov_sks.append(ov_s)
            qk_sks.append(qk_s)
            del ws, wq, wk, wv, wo, wk_e, wv_e
            gc.collect()
        mb = round(f.bytes_fetched / (1024 * 1024), 2)

    if not all_heads:
        raise ValueError(f"No compatible square residual attention layers in {repo}/{gname}")

    trs = np.asarray([h["ov_tr_norm"] for h in all_heads], dtype=np.float64)
    syms = np.asarray([h["qk_sym_frac"] for h in all_heads], dtype=np.float64)
    eranks = np.asarray([h["qk_erank"] for h in all_heads], dtype=np.float64)
    n_tot_h = int(trs.size)
    n_copy = int(np.sum(trs > 0.05))
    n_anti = int(np.sum(trs < -0.05))
    reuse = depth_reuse_summary(ov_sks, qk_sks) if len(ov_sks) >= 2 else {}

    return {
        "repo": repo,
        "subdir": subdir,
        "group": gname,
        "available_groups": sorted(all_groups.keys()),
        "layers_scanned": len(layer_rows),
        "layers_total": n_total,
        "n_heads_per_layer": n_heads_ref,
        "head_dim": head_dim_ref,
        "total_heads": n_tot_h,
        "ov_tr_mean": round(float(np.mean(trs)), 5),
        "ov_tr_std": round(float(np.std(trs)), 5),
        "pct_copy_gt005": round(100.0 * n_copy / n_tot_h, 2),
        "pct_anti_lt_m005": round(100.0 * n_anti / n_tot_h, 2),
        "pct_neutral_trace": round(100.0 * (n_tot_h - n_copy - n_anti) / n_tot_h, 2),
        "qk_sym_mean": round(float(np.mean(syms)), 5),
        "qk_sym_p95": round(float(np.percentile(syms, 95)), 4),
        "qk_sym_max": round(float(np.max(syms)), 4),
        "qk_erank_frac": round(float(np.mean(eranks) / max(head_dim_ref, 1)), 4),
        "o_cross_head_lock": round(float(np.mean([r["o_cross_head_lock_over_rand"] for r in layer_rows])), 3),
        "depth_reuse": reuse,
        "mb_streamed": mb,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "per_layer": layer_rows,
    }
