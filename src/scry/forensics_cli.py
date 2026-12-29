# Depends on: __future__, argparse, gc, json, pathlib, time, typing, numpy, scry.{forensics_math,remote_fetch}.
# Provides: Zero-download HTTP-206 Model Forensics & Gauge-Invariant Lineage CLI (`scry-audit`: `diff`, `lineage`, `discover_probe_layout`, `run_diff`, `extract_lineage_fingerprint`).
"""Zero-data Hugging Face Model Forensics, Post-Training Anatomy, and Lineage CLI (`scry-audit`)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from . import forensics_math as F
from .remote_fetch import RemoteSafetensors


def discover_probe_layout(wmap: dict[str, str], cfg: dict[str, Any]) -> dict[str, Any]:
    """Auto-discover layer prefix, full-attention layer indices, linear layers, and lm_head/embed keys."""
    tc = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
    prefix = "model.language_model.layers." if any(k.startswith("model.language_model.layers.") for k in wmap) else "model.layers."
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
    wu_k = "lm_head.weight" if "lm_head.weight" in wmap else (
        "model.language_model.embed_tokens.weight" if "model.language_model.embed_tokens.weight" in wmap else "model.embed_tokens.weight"
    )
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
) -> dict[str, Any]:
    """Run zero-download differential forensic scan between `base_repo` and `target_repo`."""
    t0 = time.perf_counter()
    if cached_base is None:
        fb = RemoteSafetensors(base_repo)
        layout = discover_probe_layout(fb.wmap, fb.cfg)
        attn_ks, mlp_ks, lin_ks = _diff_keys(layout)
        wb = fb.fetch(attn_ks + mlp_ks + lin_ks)
        bands = [0, 8192, 49152, 147456] if layout["wu_key"] in fb.wmap else []
        wu_b = fb.fetch_rows(layout["wu_key"], bands, 256) if bands else None
        fb.close()
    else:
        layout, attn_ks, mlp_ks, lin_ks = cached_base["layout"], cached_base["attn_ks"], cached_base["mlp_ks"], cached_base["lin_ks"]
        wb, wu_b, bands = cached_base["wb"], cached_base["wu_b"], cached_base["bands"]

    ft = RemoteSafetensors(target_repo, subdir=target_subdir)
    wt = ft.fetch(attn_ks + mlp_ks + lin_ks)
    wu_t = ft.fetch_rows(layout["wu_key"], bands, 256) if (bands and layout["wu_key"] in ft.wmap) else None
    ft.close()

    per_t: dict[str, Any] = {}
    for k in attn_ks + mlp_ks + lin_ks:
        if k in wb and k in wt:
            per_t[k.replace(layout["prefix"], "L").replace(".weight", "")] = F.analyze_delta_matrix(wb[k], wt[k], rank=128)
    vals = list(per_t.values())
    attn_rels = [per_t[k.replace(layout["prefix"], "L").replace(".weight", "")]["rel_frob_pct"] for k in attn_ks + lin_ks if k in wt]
    mlp_rels = [per_t[k.replace(layout["prefix"], "L").replace(".weight", "")]["rel_frob_pct"] for k in mlp_ks if k in wt]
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
        "verdict": verdict, "summary": agg, "lm_head_shift": lm_rep, "per_tensor": per_t,
    }


def extract_lineage_fingerprint(repo: str, subdir: str = "") -> dict[str, Any]:
    """Extract gauge-invariant lineage fingerprint (O(D), GL(d_h), permutation & monomial invariant)."""
    f = RemoteSafetensors(repo, subdir=subdir)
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
    wu = f.fetch_rows(lay["wu_key"], [0, 4096, 16384, 24576], 256)
    f.close()
    spectra, ov_signs, swiglu = {}, {}, {}
    for idx, i in enumerate(picks):
        tag = f"probe_{idx}"
        if f"{p}{i}.self_attn.o_proj.weight" in ws and f"{p}{i}.self_attn.v_proj.weight" in ws:
            spectra[f"{tag}_o"] = F.compute_bilateral_spectrum(ws[f"{p}{i}.self_attn.o_proj.weight"], 64)
            ov_signs[tag] = F.compute_ov_sign_profile(
                ws[f"{p}{i}.self_attn.v_proj.weight"], ws[f"{p}{i}.self_attn.o_proj.weight"],
                lay["n_heads"], lay["n_kv"], lay["head_dim"],
            )
        if all(f"{p}{i}.mlp.{x}_proj.weight" in ws for x in ("gate", "up", "down")):
            spectra[f"{tag}_down"] = F.compute_bilateral_spectrum(ws[f"{p}{i}.mlp.down_proj.weight"], 64)
            swiglu[tag] = F.compute_swiglu_invariant_profile(
                ws[f"{p}{i}.mlp.gate_proj.weight"], ws[f"{p}{i}.mlp.up_proj.weight"], ws[f"{p}{i}.mlp.down_proj.weight"]
            )
    return {"repo": repo, "layout": lay, "spectra": spectra, "ov_signs": ov_signs, "swiglu": swiglu, "wu_rows": wu}


def main(argv: Sequence[str] | None = None) -> int:
    from . import __version__

    ap = argparse.ArgumentParser(description="Zero-data Hugging Face Model Forensics & Lineage CLI (`scry-audit`).")
    ap.add_argument("--version", action="version", version=f"scry-audit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("diff", help="Differential post-training forensic scan against a base checkpoint.")
    p_d.add_argument("--base", required=True)
    p_d.add_argument("--target", required=True)
    p_d.add_argument("--target-subdir", default="")
    p_d.add_argument("--out", type=Path, default=None)

    p_l = sub.add_parser("lineage", help="Gauge-invariant lineage test between two checkpoints.")
    p_l.add_argument("--model-a", required=True)
    p_l.add_argument("--model-b", required=True)
    p_l.add_argument("--out", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "diff":
        res = run_diff(args.base, args.target, target_subdir=args.target_subdir)
    else:
        res = F.compare_lineage_fingerprints(extract_lineage_fingerprint(args.model_a), extract_lineage_fingerprint(args.model_b))
    txt = json.dumps(res, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
