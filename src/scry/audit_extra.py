# Depends on: __future__, gc, sys, time, typing, numpy, scry.{forensics_cli,kingdom_zoo,phylo_tree,remote_fetch,weight_mindread}.
# Provides: High-level remote runners & terminal formatters for `scry-audit decode` (Zero-Prompt Weight Mind-Reading), `scry-audit tree` (Phylogenetic DNA Tree), and `scry-audit kingdom` (Cross-Modality Attention MRI).
"""Remote runners and formatters for `scry-audit decode`, `tree`, and `kingdom`."""

from __future__ import annotations

import gc
import sys
import time
from typing import Any, Sequence

import numpy as np

from . import kingdom_zoo as KZ
from . import phylo_tree as PT
from . import weight_mindread as WM
from .remote_fetch import RemoteSafetensors


def _late_probe_keys(wmap: dict[str, str], lay: dict[str, Any]) -> tuple[list[str], str | None]:
    p, fa, asub = lay["prefix"], lay["fa_picks"], lay.get("attn_sub", "self_attn")
    picks = [fa[-1]] if fa else []
    n_l = max((int(k.split(p, 1)[1].split(".", 1)[0]) for k in wmap if k.startswith(p)), default=(picks[-1] if picks else 0))
    for extra in (n_l - 1, n_l):
        if extra >= 0 and extra not in picks:
            picks.append(extra)
    sufs = (
        f".{asub}.o_proj.weight",
        ".mlp.down_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
        ".mixer.shared_experts.down_proj.weight",
        ".mixer.out_proj.weight",
    )
    keys = [f"{p}{li}{suf}" for li in picks for suf in sufs if f"{p}{li}{suf}" in wmap]
    norm_k = next((k for k in ("model.language_model.norm.weight", "language_model.model.norm.weight", "backbone.norm_f.weight", "model.norm.weight") if k in wmap), None)
    return keys, norm_k


def run_decode(
    base_repo: str,
    target_repo: str,
    *,
    target_subdir: str = "",
    include_wu_shift: bool = True,
    include_triggers: bool = True,
    verbose: bool = False,
    anonymous: bool = False,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Memory-bounded phase-streamed Weight Mind-Reading: L0 triggers + late payloads + block-chunked dW_U."""
    from .forensics_cli import discover_probe_layout

    t0 = time.perf_counter()
    warnings: list[str] = []
    trigger_axes: dict[str, Any] = {}
    axes_map: dict[str, Any] = {}
    vshift: dict[str, Any] | None = None

    if verbose:
        print(f"[scry-audit] Phase-streaming probes from {base_repo} -> {target_repo} ...", file=sys.stderr, flush=True)
    with (
        RemoteSafetensors(base_repo, anonymous=anonymous, max_bytes=max_bytes) as fb,
        RemoteSafetensors(target_repo, subdir=target_subdir, anonymous=anonymous, max_bytes=max_bytes) as ft,
    ):
        lay = discover_probe_layout(fb.wmap, fb.cfg)
        p, wu_key = lay["prefix"], lay["wu_key"]
        if wu_key not in fb.wmap:
            raise ValueError(f"Output head/embedding key {wu_key!r} not found in base repo {base_repo!r}")
        probe_ks, norm_k = _late_probe_keys(fb.wmap, lay)
        probe_ks = [k for k in probe_ks if k in ft.wmap]
        trig_sufs = (".mlp.gate_proj.weight", ".mlp.shared_expert.gate_proj.weight", ".mlp.gate.weight", ".self_attn.q_proj.weight", ".linear_attn.in_proj_qkv.weight", ".mixer.in_proj.weight")
        trig_ks = [f"{p}0{suf}" for suf in trig_sufs if include_triggers and f"{p}0{suf}" in fb.wmap and f"{p}0{suf}" in ft.wmap][:2]
        trig_nks = [f"{p}0{suf}" for suf in (".post_attention_layernorm.weight", ".input_layernorm.weight", ".norm.weight") if trig_ks and f"{p}0{suf}" in fb.wmap]
        we_k = next((k for k in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight", "language_model.model.embed_tokens.weight", "backbone.embeddings.weight") if k in fb.wmap), None)
        tc = fb.cfg.get("text_config", fb.cfg) if isinstance(fb.cfg.get("text_config"), dict) else fb.cfg
        if we_k is None and bool(tc.get("tie_word_embeddings", False)):
            we_k = wu_key

        id_to_tok: dict[int, str] = {}
        for tok_path in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
            try:
                id_to_tok = WM.decode_vocab_from_tokenizer_json(fb._get(tok_path))
                break
            except Exception:
                continue
        if not id_to_tok:
            warnings.append("base tokenizer.json unavailable; showing raw token IDs")

        # Phase 1: Early L0 input-read triggers (stream W_E, compute, immediately free W_E!)
        if trig_ks and we_k is not None:
            wb0 = fb.fetch(trig_ks + trig_nks + [we_k])
            wt0 = ft.fetch(trig_ks)
            we_b = wb0.pop(we_k)
            for tk in trig_ks:
                if tk in wb0 and tk in wt0 and wb0[tk].shape == wt0[tk].shape:
                    dw0 = wt0[tk].astype(np.float64) - wb0[tk].astype(np.float64)
                    if float(np.linalg.norm(dw0)) > 1e-8 * max(float(np.linalg.norm(wb0[tk])), 1e-12):
                        _, s0, v0 = WM.top_svd_factors(dw0, rank=3)
                        nk = f"{p}0.post_attention_layernorm.weight" if "mlp." in tk else (f"{p}0.norm.weight" if "mixer." in tk else f"{p}0.input_layernorm.weight")
                        g0 = WM.effective_rms_gain(wb0.get(nk), we_b.shape[1], cfg=fb.cfg)
                        ax0 = WM.chunked_project_axes_vocab(v0, s0, we_b, id_to_tok, rms_gain=g0, top_k=8, n_axes=2)
                        if ax0:
                            trigger_axes[tk.replace(p, "L").replace(".weight", "")] = ax0
            del wb0, wt0, we_b
            gc.collect()
        elif include_triggers and trig_ks and we_k is None:
            warnings.append("embed_tokens missing and embeddings are untied; skipped L0 trigger decoding")

        # Phase 2: Late residual write payloads (stream base W_U + late probes; auto-fallback to mid-layer if late frozen!)
        wb = fb.fetch(probe_ks + ([norm_k] if norm_k else []) + [wu_key])
        wu_b = wb.pop(wu_key)
        rms_g = WM.effective_rms_gain(wb.pop(norm_k, None) if norm_k else None, wu_b.shape[1], cfg=fb.cfg)
        wt = ft.fetch(probe_ks)
        for k in probe_ks:
            if k in wb and k in wt and wb[k].shape == wt[k].shape:
                dw = wt[k].astype(np.float64) - wb[k].astype(np.float64)
                if float(np.linalg.norm(dw)) <= 1e-8 * max(float(np.linalg.norm(wb[k])), 1e-12):
                    continue
                u, sv = WM.top_left_svd(dw, rank=4)
                ax = WM.chunked_project_axes_vocab(u, sv, wu_b, id_to_tok, rms_gain=rms_g, top_k=8, n_axes=2)
                if ax:
                    axes_map[k.replace(p, "L").replace(".weight", "")] = ax
        del wb, wt
        if not axes_map:
            mid_picks = [li for li in reversed(lay["fa_picks"][:-1])] + [li for li in reversed(lay["lin_picks"])]
            mid_ks = [
                f"{p}{li}{suf}"
                for li in mid_picks[:2]
                for suf in (".self_attn.o_proj.weight", ".mlp.down_proj.weight", ".mlp.shared_expert.down_proj.weight", ".linear_attn.out_proj.weight")
                if f"{p}{li}{suf}" in fb.wmap and f"{p}{li}{suf}" in ft.wmap
            ]
            if mid_ks:
                wbm, wtm = fb.fetch(mid_ks), ft.fetch(mid_ks)
                for k in mid_ks:
                    if k in wbm and k in wtm and wbm[k].shape == wtm[k].shape:
                        dw = wtm[k].astype(np.float64) - wbm[k].astype(np.float64)
                        if float(np.linalg.norm(dw)) <= 1e-8 * max(float(np.linalg.norm(wbm[k])), 1e-12):
                            continue
                        u, sv = WM.top_left_svd(dw, rank=4)
                        ax = WM.chunked_project_axes_vocab(u, sv, wu_b, id_to_tok, rms_gain=rms_g, top_k=8, n_axes=2)
                        if ax:
                            axes_map[k.replace(p, "L").replace(".weight", "")] = ax
                del wbm, wtm
        gc.collect()

        # Phase 3: Optional block-chunked full-vocab dW_U shift (no full diff copy!)
        if include_wu_shift and wu_key in ft.wmap:
            wu_t = ft.fetch([wu_key]).get(wu_key)
            if wu_t is not None and wu_t.ndim == 2 and wu_t.shape[1] == wu_b.shape[1]:
                if wu_t.shape[0] != wu_b.shape[0]:
                    warnings.append(f"vocab size mismatch ({wu_b.shape[0]} vs {wu_t.shape[0]}); audited shared prefix")
                vshift = WM.analyze_vocab_shift_full(wu_b, wu_t, id_to_tok, top_k=12)
            del wu_t
        del wu_b
        gc.collect()
        mb_tot = (fb.bytes_fetched + ft.bytes_fetched) / (1024 * 1024)

    has_delta = bool(trigger_axes or axes_map or (isinstance(vshift, dict) and not vshift.get("frozen")))
    return {
        "base": base_repo, "target": target_repo, "subdir": target_subdir,
        "status": "ok" if has_delta else "no_detectable_delta",
        "warnings": warnings,
        "elapsed_s": round(time.perf_counter() - t0, 1), "mb_streamed": round(mb_tot, 1),
        "trigger_axes": trigger_axes, "axes": axes_map, "vocab_shift": vshift,
    }


def format_decode_summary(res: dict[str, Any]) -> str:
    """Format a compact terminal report for `scry-audit decode`."""
    lines = [
        f"scry-audit decode | {res['base']} -> {res['target']}",
        f"  Streamed {res['mb_streamed']:.1f} MB over HTTP-206 (0 prompts, 0 GPU) in {res['elapsed_s']:.1f}s",
    ]
    if res.get("status") == "no_detectable_delta":
        lines.append("  Status   : NO DETECTABLE DELTA (weights are identical within numerical tolerance)")
    for w in res.get("warnings") or ():
        lines.append(f"  Warning  : {w}")
    t_axes = res.get("trigger_axes") or {}
    if isinstance(t_axes, dict):
        for tk, axes in t_axes.items():
            if not axes:
                continue
            ax = axes[0]
            ps = ", ".join(repr(t["tok"]) for t in ax["pos_top"][:6])
            ns = ", ".join(repr(t["tok"]) for t in ax["neg_top"][:6])
            lines.append(f"  {tk} READ TRIGGER V#1 (+z={ax['pos_max_z']} / -z={ax['neg_max_z']}):")
            lines.append(f"    +trig: {ps}")
            lines.append(f"    -trig: {ns}")
    for k, axes in res.get("axes", {}).items():
        if not axes:
            continue
        ax = axes[0]
        ps = ", ".join(repr(t["tok"]) for t in ax["pos_top"][:6])
        ns = ", ".join(repr(t["tok"]) for t in ax["neg_top"][:6])
        lines.append(f"  {k} Ax#1 (+z={ax['pos_max_z']} / -z={ax['neg_max_z']}):")
        lines.append(f"    +pole: {ps}")
        lines.append(f"    -pole: {ns}")
    vs = res.get("vocab_shift")
    if isinstance(vs, dict):
        if vs.get("frozen"):
            lines.append("  dW_U     : FROZEN (0.000% shift — concepts decoded purely from residual write axes above)")
        elif vs.get("status") == "all_zero_base":
            lines.append("  dW_U     : BASE HEAD ALL-ZERO (relative shift undefined)")
        else:
            sh = ", ".join(repr(x["tok"]) for x in vs["top_shifted"][:8])
            su = ", ".join(repr(x["tok"]) for x in vs["top_suppressed"][:8])
            lines.append(f"  dW_U     : rel_frob={vs['rel_frob_pct']}%  median_row={vs['median_row_shift_pct']}%")
            lines.append(f"    shifted : {sh}")
            lines.append(f"    norm-min: {su}")
    return "\n".join(lines)


def run_tree(
    repos: Sequence[str],
    *,
    verbose: bool = False,
    anonymous: bool = False,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Extract gauge-invariant fingerprints across 2+ repos and build a phylogenetic DNA tree."""
    from .forensics_cli import extract_lineage_fingerprint

    t0 = time.perf_counter()
    basenames = [r.split("/")[-1] for r in repos]
    has_dup = len(set(basenames)) < len(basenames)
    fps: list[dict[str, Any]] = []
    tot_mb = 0.0
    for r in repos:
        fp = extract_lineage_fingerprint(r, verbose=verbose, anonymous=anonymous, max_bytes=max_bytes)
        fp["label"] = r if has_dup else r.split("/")[-1]
        tot_mb += float(fp.get("mb_streamed", 0.0))
        fps.append(fp)
    tree = PT.build_lineage_tree(fps)
    tree["repos"] = list(repos)
    tree["mb_streamed"] = round(tot_mb, 1)
    tree["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return tree


def format_kingdom_summary(res: dict[str, Any]) -> str:
    """Format a compact terminal report for `scry-audit kingdom`."""
    return "\n".join([
        f"scry-audit kingdom | {res['repo']} [{res['group']}] (groups: {', '.join(res['available_groups'])})",
        f"  Streamed {res['mb_streamed']:.1f} MB over HTTP-206 ({res['layers_scanned']}/{res['layers_total']} layers, {res['total_heads']} heads) in {res['elapsed_s']:.1f}s",
        f"  OV trace : mean={res['ov_tr_mean']:+.4f} (std={res['ov_tr_std']:.4f})  copy={res['pct_copy_gt005']:.1f}%  anti={res['pct_anti_lt_m005']:.1f}%  neutral={res['pct_neutral_trace']:.1f}%",
        f"  QK geom  : sym_mean={res['qk_sym_mean']:.4f}  sym_p95={res['qk_sym_p95']:.4f}  sym_max={res['qk_sym_max']:.4f}  erank/hd={res['qk_erank_frac']:.3f}  O_lock={res['o_cross_head_lock']:.3f}",
    ])
