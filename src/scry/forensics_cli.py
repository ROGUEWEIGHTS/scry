# Depends on: __future__, argparse, gc, json, pathlib, sys, time, typing, numpy, scry.{forensics_math,remote_fetch}.
# Provides: Zero-download HTTP-206 Model Forensics & Gauge-Invariant Lineage CLI (`scry-audit`: `diff`, `lineage`, `discover_probe_layout`, `run_diff`, `extract_lineage_fingerprint`, `format_diff_summary`, `format_lineage_summary`).
"""Zero-data Hugging Face Model Forensics, Post-Training Anatomy, and Lineage CLI (`scry-audit`)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

from . import forensics_math as F
from .remote_fetch import RemoteSafetensors


def _stratified_row_starts(vocab_size: int, rows_per_band: int = 256, *, fixed_lineage: bool = False) -> list[int]:
    """Choose non-overlapping stratified row start offsets without duplicate tail bands."""
    if vocab_size <= 0:
        return []
    max_start = max(0, vocab_size - min(rows_per_band, vocab_size))
    if max_start == 0:
        return [0]
    if fixed_lineage:
        cand = [r for r in (0, 4096, 16384, 24576) if r <= max_start]
        return cand or [0]
    raw = [0, max_start // 12, max_start // 3, (2 * max_start) // 3]
    out: list[int] = []
    for r in raw:
        if not out or r >= out[-1] + rows_per_band:
            out.append(r)
    return out


def discover_probe_layout(wmap: dict[str, str], cfg: dict[str, Any]) -> dict[str, Any]:
    """Auto-discover layer prefix, full-attention layer indices, linear layers, and lm_head/embed keys."""
    tc = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
    if any(k.startswith("model.language_model.layers.") for k in wmap):
        prefix = "model.language_model.layers."
    elif any(k.startswith("language_model.model.layers.") for k in wmap):
        prefix = "language_model.model.layers."
    else:
        prefix = "model.layers."
    fa_layers, lin_layers = [], []
    n_layers = int(tc.get("num_hidden_layers", 32))
    for i in range(n_layers):
        if f"{prefix}{i}.self_attn.o_proj.weight" in wmap:
            fa_layers.append(i)
        if f"{prefix}{i}.linear_attn.out_proj.weight" in wmap:
            lin_layers.append(i)
    picks = [fa_layers[int(len(fa_layers) * f)] for f in (0.28, 0.56, 0.90)] if len(fa_layers) >= 3 else fa_layers
    picks = sorted(set(picks))
    lin_picks = [lin_layers[len(lin_layers) // 2], lin_layers[-2]] if len(lin_layers) >= 4 else lin_layers[:2]
    wu_candidates = (
        "lm_head.weight",
        "model.language_model.lm_head.weight",
        "language_model.lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
    )
    wu_k = next((k for k in wu_candidates if k in wmap), "model.embed_tokens.weight")
    return {
        "prefix": prefix, "fa_picks": picks, "lin_picks": sorted(set(lin_picks)), "wu_key": wu_k,
        "n_heads": int(tc.get("num_attention_heads", 0)),
        "n_kv": int(tc.get("num_key_value_heads", tc.get("num_attention_heads", 0))),
        "head_dim": int(tc.get("head_dim", int(tc.get("hidden_size", 0)) // max(int(tc.get("num_attention_heads", 1)), 1))),
    }


def _diff_keys(layout: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    p = layout["prefix"]
    return (
        [f"{p}{i}.self_attn.o_proj.weight" for i in layout["fa_picks"]],
        [f"{p}{i}.mlp.down_proj.weight" for i in layout["fa_picks"]],
        [f"{p}{i}.linear_attn.out_proj.weight" for i in layout["lin_picks"]],
    )


def run_diff(
    base_repo: str,
    target_repo: str,
    target_subdir: str = "",
    cached_base: dict[str, Any] | None = None,
    *,
    verbose: bool = False,
    anonymous: bool = False,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Run zero-download differential forensic scan between `base_repo` and `target_repo`."""
    t0 = time.perf_counter()
    bytes_streamed = 0
    if cached_base is None:
        if verbose:
            print(f"[scry-audit] Streaming probe tensors from base {base_repo} ...", file=sys.stderr, flush=True)
        with RemoteSafetensors(base_repo, anonymous=anonymous, max_bytes=max_bytes) as fb:
            layout = discover_probe_layout(fb.wmap, fb.cfg)
            attn_ks, mlp_ks, lin_ks = _diff_keys(layout)
            wb = fb.fetch(attn_ks + mlp_ks + lin_ks)
            if layout["wu_key"] in fb.wmap:
                vocab_v = fb.tensor_shape(layout["wu_key"])[0]
                bands = _stratified_row_starts(vocab_v, 256, fixed_lineage=False)
                wu_b = fb.fetch_rows(layout["wu_key"], bands, 256)
            else:
                vocab_v, bands, wu_b = 0, [], None
            bytes_streamed += fb.bytes_fetched
    else:
        layout, attn_ks, mlp_ks, lin_ks = cached_base["layout"], cached_base["attn_ks"], cached_base["mlp_ks"], cached_base["lin_ks"]
        wb, wu_b, bands = cached_base["wb"], cached_base["wu_b"], cached_base["bands"]
        vocab_v = int(cached_base.get("vocab_v", (bands[-1] + 256) if bands else 0))

    if verbose:
        print(f"[scry-audit] Streaming probe tensors from target {target_repo} ...", file=sys.stderr, flush=True)
    with RemoteSafetensors(target_repo, subdir=target_subdir, anonymous=anonymous, max_bytes=max_bytes) as ft:
        wt = ft.fetch(attn_ks + mlp_ks + lin_ks)
        wu_t = None
        if bands and layout["wu_key"] in ft.wmap:
            tgt_v = ft.tensor_shape(layout["wu_key"])[0]
            if tgt_v >= bands[-1] + min(256, vocab_v):
                wu_t = ft.fetch_rows(layout["wu_key"], bands, 256)
        bytes_streamed += ft.bytes_fetched

    if verbose:
        print("[scry-audit] Computing Marchenko-Pastur spectral anatomy on CPU ...", file=sys.stderr, flush=True)

    per_t: dict[str, Any] = {}
    for k in attn_ks + mlp_ks + lin_ks:
        if k in wb and k in wt and wb[k].shape == wt[k].shape:
            per_t[k.replace(layout["prefix"], "L").replace(".weight", "")] = F.analyze_delta_matrix(wb[k], wt[k], rank=128)
    vals = list(per_t.values())
    if not vals:
        raise ValueError(
            f"No matching projection tensors found between {base_repo!r} and {target_repo!r} "
            f"(probed {len(attn_ks + mlp_ks + lin_ks)} keys with prefix {layout['prefix']!r})."
        )
    attn_rels = [per_t[k.replace(layout["prefix"], "L").replace(".weight", "")]["rel_frob_pct"] for k in attn_ks + lin_ks if k.replace(layout["prefix"], "L").replace(".weight", "") in per_t]
    mlp_rels = [per_t[k.replace(layout["prefix"], "L").replace(".weight", "")]["rel_frob_pct"] for k in mlp_ks if k.replace(layout["prefix"], "L").replace(".weight", "") in per_t]
    agg = {
        "mean_rel_frob_pct": round(float(np.mean([v["rel_frob_pct"] for v in vals])), 4),
        "mean_top1_e": round(float(np.mean([v["top1_e"] for v in vals])), 4),
        "mean_top4_e": round(float(np.mean([v["top4_e"] for v in vals])), 4),
        "mean_top16_e": round(float(np.mean([v["top16_e"] for v in vals])), 4),
        "mean_top64_e": round(float(np.mean([v["top64_e"] for v in vals])), 4),
        "mean_erank": round(float(np.mean([v["erank"] for v in vals])), 2),
        "mean_mp_snr": round(float(np.mean([v["mp_snr"] for v in vals])), 3),
        "mean_mp_spikes": round(float(np.mean([v["mp_spikes_gt13"] for v in vals])), 1),
        "attn_mean_rel_pct": round(float(np.mean(attn_rels)), 4) if attn_rels else 0.0,
        "mlp_mean_rel_pct": round(float(np.mean(mlp_rels)), 4) if mlp_rels else 0.0,
        "attn_to_mlp_rel_ratio": round(float(np.mean(attn_rels)) / max(float(np.mean(mlp_rels)), 1e-6), 3) if (attn_rels and mlp_rels) else 1.0,
    }
    verdict = F.classify_posttrain_signature(agg)
    lm_rep = F.analyze_lm_head_common_mode(wu_b, wu_t) if (wu_b is not None and wu_t is not None and wu_b.shape == wu_t.shape) else None
    del wt
    gc.collect()
    return {
        "base": base_repo, "target": target_repo, "subdir": target_subdir,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "mb_streamed": round(bytes_streamed / (1024 * 1024), 2),
        "verdict": verdict, "summary": agg, "lm_head_shift": lm_rep, "per_tensor": per_t,
    }


def build_lineage_fingerprint_from_tensors(
    ws: dict[str, np.ndarray],
    lay: dict[str, Any],
    picks: Sequence[int],
    wu_rows: np.ndarray,
    *,
    repo: str = "",
    mb_streamed: float = 0.0,
) -> dict[str, Any]:
    """Compute strictly O(D) x GL(d_h) x P x monomial-invariant lineage fingerprint from raw layer tensors."""
    p = lay["prefix"]
    spectra, ov_signs, swiglu = {}, {}, {}
    for idx, i in enumerate(picks):
        tag = f"probe_{idx}"
        o_key, v_key = f"{p}{i}.self_attn.o_proj.weight", f"{p}{i}.self_attn.v_proj.weight"
        if o_key in ws and v_key in ws and lay["n_heads"] > 0 and lay["n_kv"] > 0 and lay["head_dim"] > 0:
            # Exact compact-QR OV composite spectrum: strictly invariant under O(D), GL(d_h), and head perm!
            spectra[f"{tag}_ov"] = F.compute_ov_composite_spectrum(ws[v_key], ws[o_key], lay["n_heads"], lay["n_kv"], lay["head_dim"], 64)
            ov_signs[tag] = F.compute_ov_sign_profile(ws[v_key], ws[o_key], lay["n_heads"], lay["n_kv"], lay["head_dim"])
        down_key = f"{p}{i}.mlp.down_proj.weight"
        if down_key in ws and all(f"{p}{i}.mlp.{x}_proj.weight" in ws for x in ("gate", "up")):
            # Trilinear SwiGLU profile is strictly O(D) x P x monomial invariant (no raw down_proj spectrum leak!)
            swiglu[tag] = F.compute_swiglu_invariant_profile(
                ws[f"{p}{i}.mlp.gate_proj.weight"], ws[f"{p}{i}.mlp.up_proj.weight"], ws[down_key]
            )
    return {
        "repo": repo, "layout": lay, "spectra": spectra, "ov_signs": ov_signs,
        "swiglu": swiglu, "wu_rows": wu_rows, "mb_streamed": round(float(mb_streamed), 2),
    }


def extract_lineage_fingerprint(repo: str, subdir: str = "", *, verbose: bool = False, anonymous: bool = False, max_bytes: int = 0) -> dict[str, Any]:
    """Extract strictly gauge-invariant lineage fingerprint (O(D), GL(d_h), P, and SwiGLU monomial invariant)."""
    if verbose:
        print(f"[scry-audit] Streaming lineage fingerprint from {repo} ...", file=sys.stderr, flush=True)
    with RemoteSafetensors(repo, subdir=subdir, anonymous=anonymous, max_bytes=max_bytes) as f:
        lay = discover_probe_layout(f.wmap, f.cfg)
        p = lay["prefix"]
        picks = lay["fa_picks"][-2:] if len(lay["fa_picks"]) >= 2 else lay["fa_picks"]
        keys = []
        for i in picks:
            keys += [
                f"{p}{i}.self_attn.v_proj.weight", f"{p}{i}.self_attn.o_proj.weight",
                f"{p}{i}.mlp.gate_proj.weight", f"{p}{i}.mlp.up_proj.weight", f"{p}{i}.mlp.down_proj.weight",
            ]
        ws = f.fetch(keys)
        if lay["wu_key"] in f.wmap:
            vocab_v = f.tensor_shape(lay["wu_key"])[0]
            wu = f.fetch_rows(lay["wu_key"], _stratified_row_starts(vocab_v, 256, fixed_lineage=True), 256)
        else:
            wu = np.zeros((0, 0), dtype=np.float32)
        bytes_streamed = f.bytes_fetched
    return build_lineage_fingerprint_from_tensors(ws, lay, picks, wu, repo=repo, mb_streamed=bytes_streamed / (1024 * 1024))


def format_diff_summary(res: dict[str, Any]) -> str:
    """Format a compact, human-readable terminal report for `scry-audit diff`."""
    s, v, lm = res["summary"], res["verdict"], res.get("lm_head_shift")
    flags = f"  flags={', '.join(v['flags'])}" if v.get("flags") else ""
    lines = [
        f"scry-audit diff | {res['base']} -> {res['target']}",
        f"  Streamed {res.get('mb_streamed', 0.0):.1f} MB over HTTP-206 (0 GB full download) in {res['elapsed_s']:.1f}s",
        f"  Verdict  : {v['regime']}{flags}",
        f"  Delta    : rel_frob={s['mean_rel_frob_pct']:.4f}%  (attn={s['attn_mean_rel_pct']:.4f}%, mlp={s['mlp_mean_rel_pct']:.4f}%, attn/mlp={s['attn_to_mlp_rel_ratio']:.2f}x)",
        f"  Spectrum : erank={s['mean_erank']:.1f}  top1/4/16/64={s['mean_top1_e']*100:.1f}/{s['mean_top4_e']*100:.1f}/{s['mean_top16_e']*100:.1f}/{s['mean_top64_e']*100:.1f}%  MP_SNR={s['mean_mp_snr']:.2f}  spikes={s['mean_mp_spikes']:.1f}",
    ]
    if lm is not None:
        lines.append(f"  lm_head  : rel_frob={lm['rel_frob_pct']:.4f}%  median_row={lm['row_rel_median_pct']:.4f}%  gini={lm['row_shift_gini']:.4f}")
    return "\n".join(lines)


def format_lineage_summary(model_a: str, model_b: str, res: dict[str, Any], mb_streamed: float, elapsed_s: float) -> str:
    """Format a compact, human-readable terminal report for `scry-audit lineage`."""
    tier_labels = {
        "direct_derivative": "SAME BASE LINEAGE (DIRECT DERIVATIVE)",
        "shared_ancestor": "SAME BASE LINEAGE (SHARED ANCESTOR / DISTANT)",
        "different_base": "DIFFERENT BASE LINEAGE",
    }
    call = tier_labels.get(str(res.get("lineage_tier", "")), "SAME BASE LINEAGE" if res["same_base_lineage_call"] else "DIFFERENT BASE LINEAGE")
    wu = res.get("wu_gram_alignment")
    cka_s = f"{wu['linear_cka']:.5f}" if isinstance(wu, dict) else "n/a"
    ov_s = f"{res['ov_sign_profile_l1']:.5f}" if res.get("ov_sign_profile_l1") is not None else "n/a (diff head count)"
    sw_s = f"{res['swiglu_energy_l1']:.6f}" if res.get("swiglu_energy_l1") is not None else "n/a"
    return "\n".join([
        f"scry-audit lineage | {model_a} <-> {model_b}",
        f"  Streamed {mb_streamed:.1f} MB over HTTP-206 (0 GB full download) in {elapsed_s:.1f}s",
        f"  Call     : {call}  (invariant to O(D), GL(d_h), permutation P, and SwiGLU monomial scaling)",
        f"  Metrics  : spec_log_L1={res.get('bilateral_spec_log_l1')}  ov_sign_L1={ov_s}  swiglu_L1={sw_s}  W_U_CKA={cka_s}  dist={res.get('lineage_distance')}",
    ])


def _add_common_io(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON report to stdout.")
    p.add_argument("--quiet", action="store_true", help="Suppress stderr progress messages.")
    p.add_argument("--out", type=Path, default=None, help="Write full JSON report to path.")


def main(argv: Sequence[str] | None = None) -> int:
    from . import __version__, audit_extra as AE, base_registry as BR, kingdom_zoo as KZ, merge_oracle as MO, phylo_tree as PT

    ap = argparse.ArgumentParser(description="Zero-data Hugging Face Model Forensics, Weight Mind-Reading & Lineage CLI (`scry-audit`).")
    ap.add_argument("--version", action="version", version=f"scry-audit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("diff", help="Differential post-training forensic scan against a base checkpoint.")
    p_d.add_argument("pos_base", nargs="?", default=None); p_d.add_argument("pos_target", nargs="?", default=None)
    p_d.add_argument("--base", default=None); p_d.add_argument("--target", default=None); p_d.add_argument("--target-subdir", default="")
    _add_common_io(p_d)

    p_l = sub.add_parser("lineage", help="Gauge-invariant lineage test between two checkpoints.")
    p_l.add_argument("pos_a", nargs="?", default=None); p_l.add_argument("pos_b", nargs="?", default=None)
    p_l.add_argument("--model-a", default=None); p_l.add_argument("--model-b", default=None)
    _add_common_io(p_l)

    p_dec = sub.add_parser("decode", help="Zero-prompt Weight Mind-Reading (early trigger V->W_E + late payload U->W_U + dW_U).")
    p_dec.add_argument("pos_base", nargs="?", default=None); p_dec.add_argument("pos_target", nargs="?", default=None)
    p_dec.add_argument("--base", default=None); p_dec.add_argument("--target", default=None); p_dec.add_argument("--target-subdir", default="")
    p_dec.add_argument("--skip-wu-shift", action="store_true", help="Skip target lm_head fetch (faster for frozen-head LoRA/abliteration).")
    _add_common_io(p_dec)

    p_t = sub.add_parser("tree", help="Blind gauge-invariant phylogenetic DNA tree across 2+ HF checkpoints.")
    p_t.add_argument("repos", nargs="+", help="Hugging Face repo IDs to cluster phylogenetically.")
    _add_common_io(p_t)

    p_k = sub.add_parser("kingdom", help="Cross-modality attention kingdom MRI (LLM, Vision, Speech, TimeSeries, Biology, Diffusion, VLA).")
    p_k.add_argument("repo", help="Hugging Face repo ID.")
    p_k.add_argument("--subdir", default=""); p_k.add_argument("--group", default=None)
    p_k.add_argument("--revision", default="main"); p_k.add_argument("--sample-layers", type=int, default=12)
    _add_common_io(p_k)

    p_id = sub.add_parser("identify", help="Zero-base Mystery Model ID against the packaged open base-model fingerprint index.")
    p_id.add_argument("repo", help="Mystery Hugging Face repo ID.")
    p_id.add_argument("--subdir", default=""); p_id.add_argument("--index", type=Path, default=None)
    p_id.add_argument("--auto-diff", action="store_true", help="Automatically run forensic diff against the identified base model.")
    _add_common_io(p_id)

    p_mp = sub.add_parser("merge-plan", help="Pre-download Merge Compatibility Oracle across 2+ donors of a shared base.")
    p_mp.add_argument("base", help="Base Hugging Face repo ID.")
    p_mp.add_argument("donors", nargs="+", help="2+ donor Hugging Face repo IDs to audit before merging.")
    _add_common_io(p_mp)

    args = ap.parse_args(argv)
    verbose = not args.quiet
    try:
        if args.cmd == "diff":
            base_r, tgt_r = args.base or args.pos_base, args.target or args.pos_target
            if not base_r or not tgt_r:
                ap.error("diff requires BASE TARGET (positional or --base/--target)")
            res = run_diff(base_r, tgt_r, target_subdir=args.target_subdir, verbose=verbose)
            summary_txt = format_diff_summary(res)
        elif args.cmd == "lineage":
            ma, mb = args.model_a or args.pos_a, args.model_b or args.pos_b
            if not ma or not mb:
                ap.error("lineage requires MODEL_A MODEL_B (positional or --model-a/--model-b)")
            t0 = time.perf_counter()
            fp_a = extract_lineage_fingerprint(ma, verbose=verbose)
            fp_b = extract_lineage_fingerprint(mb, verbose=verbose)
            elapsed_s = round(time.perf_counter() - t0, 1)
            mb_tot = round(fp_a.get("mb_streamed", 0.0) + fp_b.get("mb_streamed", 0.0), 2)
            res = F.compare_lineage_fingerprints(fp_a, fp_b)
            res["model_a"], res["model_b"], res["elapsed_s"], res["mb_streamed"] = ma, mb, elapsed_s, mb_tot
            summary_txt = format_lineage_summary(ma, mb, res, mb_tot, elapsed_s)
        elif args.cmd == "decode":
            base_r, tgt_r = args.base or args.pos_base, args.target or args.pos_target
            if not base_r or not tgt_r:
                ap.error("decode requires BASE TARGET (positional or --base/--target)")
            res = AE.run_decode(base_r, tgt_r, target_subdir=args.target_subdir, include_wu_shift=(not args.skip_wu_shift), verbose=verbose)
            summary_txt = AE.format_decode_summary(res)
        elif args.cmd == "tree":
            if len(args.repos) < 2:
                ap.error("tree requires at least 2 Hugging Face repo IDs")
            res = AE.run_tree(args.repos, verbose=verbose)
            summary_txt = PT.format_lineage_tree(res)
        elif args.cmd == "identify":
            res = BR.run_identify(args.repo, subdir=args.subdir, index_path=args.index, auto_diff=args.auto_diff, verbose=verbose)
            summary_txt = BR.format_identify_summary(res)
        elif args.cmd == "merge-plan":
            if len(args.donors) < 2:
                ap.error("merge-plan requires BASE and at least 2 DONOR repo IDs")
            res = MO.run_merge_plan(args.base, args.donors, verbose=verbose)
            summary_txt = MO.format_merge_plan(res)
        else:
            res = KZ.scan_remote_attention_kingdom(args.repo, subdir=args.subdir, group=args.group, sample_layers=int(args.sample_layers), revision=args.revision)
            summary_txt = AE.format_kingdom_summary(res)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"scry-audit error: {exc}", file=sys.stderr)
        return 1

    try:
        txt = json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt, encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"scry-audit output error: {exc}", file=sys.stderr)
        return 1
    if args.as_json:
        print(txt, end="")
    else:
        print(summary_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
