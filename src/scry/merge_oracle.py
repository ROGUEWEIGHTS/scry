# Depends on: __future__, gc, math, sys, time, typing, numpy, scry.{forensics_cli,forensics_math,remote_fetch}.
# Provides: Zero-download Pre-Download Merge Oracle (`analyze_merge_compatibility`, `run_merge_plan`, `format_merge_plan`) predicting multi-donor orthogonality, conflict energy, `lm_head` common-mode drift, and hidden rank-1/LoRA hazards before downloading full checkpoints.
"""Pre-Download Merge Compatibility Oracle (`scry-audit merge-plan`)."""

from __future__ import annotations

import gc
import math
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from . import forensics_math as F
from .remote_fetch import RemoteSafetensors


def analyze_merge_compatibility(
    deltas_by_donor: Mapping[str, Mapping[str, np.ndarray]],
    wu_base: np.ndarray | None = None,
    wu_by_donor: Mapping[str, np.ndarray] | None = None,
    anatomy_by_donor: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pure-CPU pairwise Frobenius cosine, PSD joint stackability, lm_head common-mode, and candidate alerts."""
    names = list(deltas_by_donor.keys())
    n = len(names)
    warnings: list[str] = []
    if n < 2:
        return {
            "status": "insufficient_evidence", "donors": names, "common_tensors": 0,
            "stackability": None, "max_abs_cos": None, "cos_matrix": [], "pairs": [], "warnings": ["need >= 2 donors"],
        }

    # Build ONE common compatible tensor intersection across ALL donors so the Gram matrix is strictly PSD.
    first_map = deltas_by_donor[names[0]]
    common_keys = [
        k for k in first_map
        if all(k in deltas_by_donor[nm] and deltas_by_donor[nm][k].shape == first_map[k].shape for nm in names[1:])
    ]
    energies = {
        nm: sum(float(np.sum(np.asarray(deltas_by_donor[nm][k], dtype=np.float64) ** 2)) for k in common_keys)
        for nm in names
    }
    zero_donors = [nm for nm in names if energies[nm] <= 1e-18]
    if not common_keys or zero_donors:
        msg = "no common compatible probe tensors across all donors" if not common_keys else f"zero delta energy on common probes for: {', '.join(zero_donors)}"
        return {
            "status": "insufficient_evidence", "donors": names, "common_tensors": len(common_keys),
            "stackability": None, "max_abs_cos": None, "cos_matrix": [], "pairs": [], "warnings": [msg],
        }

    cos_mat = np.eye(n, dtype=np.float64)
    pair_reports: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            na, nb = names[i], names[j]
            da_map, db_map = deltas_by_donor[na], deltas_by_donor[nb]
            num = sum(float(np.sum(np.asarray(da_map[k], dtype=np.float64) * np.asarray(db_map[k], dtype=np.float64))) for k in common_keys)
            cos = float(np.clip(num / math.sqrt(energies[na] * energies[nb]), -1.0, 1.0))
            cos_mat[i, j] = cos_mat[j, i] = cos
            cm = None
            if wu_base is not None and wu_by_donor and na in wu_by_donor and nb in wu_by_donor:
                cm = F.analyze_lm_head_common_mode(wu_base, wu_by_donor[na], wu_by_donor[nb])
            if abs(cos) < 0.05:
                verdict = "orthogonal_safe_1to1"
            elif cos >= 0.20:
                verdict = "high_positive_redundancy"
            elif cos <= -0.20:
                verdict = "high_negative_conflict"
            elif cos > 0.0:
                verdict = "mild_positive_overlap"
            else:
                verdict = "mild_opposing_overlap"
            pair_reports.append({
                "pair": f"{na} <-> {nb}",
                "frob_cos": round(cos, 5),
                "verdict": verdict,
                "lm_head_common_mode_cos": (cm.get("common_mode_mean_cos") if isinstance(cm, dict) else None),
            })
            if isinstance(cm, dict) and abs(float(cm.get("common_mode_mean_cos") or 0.0)) > 0.15:
                warnings.append(f"candidate lm_head common-mode drift ({cm['common_mode_mean_cos']:+.3f}) between {na} & {nb}; evaluate keeping anchor lm_head")

    if anatomy_by_donor:
        for nm in names:
            an = anatomy_by_donor.get(nm) or {}
            reg = (an.get("verdict") or {}).get("regime", "")
            flags = (an.get("verdict") or {}).get("flags") or []
            if reg == "rank1_abliteration_or_steering" or "strong_rank1_spike_possible_abliteration" in flags:
                warnings.append(f"{nm}: candidate rank-1 spike/abliteration signature (SNR={an.get('summary', {}).get('mean_mp_snr')}); inspect before merging")
            if reg == "low_rank_lora_or_distill_collapse":
                warnings.append(f"{nm}: candidate low-rank LoRA/distill signature (erank={an.get('summary', {}).get('mean_erank')}); consider scaling alpha")

    sign, logdet = np.linalg.slogdet(cos_mat)
    stackability = round(float(math.exp(logdet / max(n, 1))) if sign > 0 else 0.0, 5)
    off = cos_mat[~np.eye(n, dtype=bool)]
    return {
        "status": "ok",
        "donors": names,
        "common_tensors": len(common_keys),
        "stackability": stackability,
        "max_abs_cos": round(float(np.max(np.abs(off))), 5) if off.size else 0.0,
        "cos_matrix": [[round(float(x), 5) for x in row] for row in cos_mat],
        "pairs": pair_reports,
        "warnings": warnings,
    }


def run_merge_plan(
    base_repo: str,
    donor_repos: Sequence[str],
    *,
    verbose: bool = False,
    anonymous: bool = False,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Stream probe tensors once from `base_repo` and each donor to compute a pre-download merge plan."""
    from .forensics_cli import _diff_keys, _stratified_row_starts, discover_probe_layout

    t0 = time.perf_counter()
    basenames = [r.split("/")[-1] for r in donor_repos]
    has_dup = len(set(basenames)) < len(basenames)
    if verbose:
        print(f"[scry-audit] Streaming base anchor {base_repo} ...", file=sys.stderr, flush=True)
    with RemoteSafetensors(base_repo, anonymous=anonymous, max_bytes=max_bytes) as fb:
        layout = discover_probe_layout(fb.wmap, fb.cfg)
        attn_ks, mlp_ks, lin_ks = _diff_keys(layout)
        all_ks = attn_ks + mlp_ks + lin_ks
        wb = fb.fetch(all_ks)
        if layout["wu_key"] in fb.wmap:
            vocab_v = fb.tensor_shape(layout["wu_key"])[0]
            bands = _stratified_row_starts(vocab_v, 256, fixed_lineage=False)
            wu_b = fb.fetch_rows(layout["wu_key"], bands, 256)
        else:
            bands, wu_b = [], None
        tot_mb = fb.bytes_fetched / (1024 * 1024)

    deltas: dict[str, dict[str, np.ndarray]] = {}
    wu_donors: dict[str, np.ndarray] = {}
    anatomy: dict[str, dict[str, Any]] = {}

    for repo in donor_repos:
        label = repo if has_dup else repo.split("/")[-1]
        if verbose:
            print(f"[scry-audit] Auditing donor {repo} ...", file=sys.stderr, flush=True)
        with RemoteSafetensors(repo, anonymous=anonymous, max_bytes=max_bytes) as ft:
            wt = ft.fetch(all_ks)
            wu_t = None
            if bands and layout["wu_key"] in ft.wmap:
                tgt_v = ft.tensor_shape(layout["wu_key"])[0]
                if tgt_v >= bands[-1] + min(256, vocab_v):
                    wu_t = ft.fetch_rows(layout["wu_key"], bands, 256)
            tot_mb += ft.bytes_fetched / (1024 * 1024)
        deltas[label] = {k: (wt[k].astype(np.float32) - wb[k].astype(np.float32)) for k in all_ks if k in wb and k in wt and wb[k].shape == wt[k].shape}
        if wu_t is not None and wu_b is not None and wu_t.shape == wu_b.shape:
            wu_donors[label] = wu_t
        per_t = {k.replace(layout["prefix"], "L").replace(".weight", ""): F.analyze_delta_matrix(wb[k], wt[k], rank=128) for k in all_ks if k in wb and k in wt and wb[k].shape == wt[k].shape}
        vals = list(per_t.values())
        attn_rels = [per_t[k.replace(layout["prefix"], "L").replace(".weight", "")]["rel_frob_pct"] for k in attn_ks + lin_ks if k.replace(layout["prefix"], "L").replace(".weight", "") in per_t]
        mlp_rels = [per_t[k.replace(layout["prefix"], "L").replace(".weight", "")]["rel_frob_pct"] for k in mlp_ks if k.replace(layout["prefix"], "L").replace(".weight", "") in per_t]
        agg = {
            "mean_rel_frob_pct": round(float(np.mean([v["rel_frob_pct"] for v in vals])), 4) if vals else 0.0,
            "mean_top1_e": round(float(np.mean([v["top1_e"] for v in vals])), 4) if vals else 0.0,
            "mean_top4_e": round(float(np.mean([v["top4_e"] for v in vals])), 4) if vals else 0.0,
            "mean_top16_e": round(float(np.mean([v["top16_e"] for v in vals])), 4) if vals else 0.0,
            "mean_top64_e": round(float(np.mean([v["top64_e"] for v in vals])), 4) if vals else 0.0,
            "mean_erank": round(float(np.mean([v["erank"] for v in vals])), 2) if vals else 0.0,
            "mean_mp_snr": round(float(np.mean([v["mp_snr"] for v in vals])), 3) if vals else 0.0,
            "mean_mp_spikes": round(float(np.mean([v["mp_spikes_gt13"] for v in vals])), 1) if vals else 0.0,
            "attn_to_mlp_rel_ratio": round(float(np.mean(attn_rels)) / max(float(np.mean(mlp_rels)), 1e-6), 3) if (attn_rels and mlp_rels) else 1.0,
        }
        anatomy[label] = {"verdict": F.classify_posttrain_signature(agg), "summary": agg}
        del wt
        gc.collect()

    plan = analyze_merge_compatibility(deltas, wu_base=wu_b, wu_by_donor=wu_donors, anatomy_by_donor=anatomy)
    plan["base"] = base_repo
    plan["donor_repos"] = list(donor_repos)
    plan["anatomy"] = {k: {"regime": v["verdict"]["regime"], "rel_frob_pct": v["summary"]["mean_rel_frob_pct"], "erank": v["summary"]["mean_erank"], "mp_snr": v["summary"]["mean_mp_snr"]} for k, v in anatomy.items()}
    plan["mb_streamed"] = round(tot_mb, 1)
    plan["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return plan


def format_merge_plan(plan: dict[str, Any]) -> str:
    """Render compact terminal Merge Compatibility Oracle report."""
    stk = f"{plan['stackability']:.5f}" if plan.get("stackability") is not None else "n/a (insufficient evidence)"
    mcos = f"{plan['max_abs_cos']:.5f}" if plan.get("max_abs_cos") is not None else "n/a"
    lines = [
        f"scry-audit merge-plan | Base: {plan['base']} ({len(plan['donors'])} donors)",
        f"  Streamed {plan['mb_streamed']:.1f} MB over HTTP-206 (0 GB full download) in {plan['elapsed_s']:.1f}s",
        f"  Joint Stackability: {stk}  (max |cos| = {mcos})",
        "",
        "Donors:",
    ]
    for d, an in plan.get("anatomy", {}).items():
        lines.append(f"  - {d:34s} | {an['regime']:32s} | rel={an['rel_frob_pct']:.3f}% | erank={an['erank']:.1f} | SNR={an['mp_snr']:.1f}")
    lines.append("")
    lines.append("Pairwise Orthogonality:")
    for pr in plan.get("pairs", []):
        cm = f" | lm_head_cm={pr['lm_head_common_mode_cos']:+.3f}" if pr.get("lm_head_common_mode_cos") is not None else ""
        lines.append(f"  - {pr['pair']:50s} | cos={pr['frob_cos']:+.5f} -> {pr['verdict']}{cm}")
    if plan.get("warnings"):
        lines.append("")
        lines.append("Warnings:")
        for w in plan["warnings"]:
            lines.append(f"  ! {w}")
    return "\n".join(lines)
