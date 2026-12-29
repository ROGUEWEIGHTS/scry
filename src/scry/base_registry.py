# Depends on: __future__, json, pathlib, sys, time, typing, numpy, scry.{forensics_cli,forensics_math}.
# Provides: Zero-base Mystery Model Identifier (`serialize_fingerprint`, `deserialize_fingerprint`, `load_base_index`, `identify_fingerprint`, `run_identify`, `format_identify_summary`) matching any remote HF checkpoint against a compact packaged index of gauge-invariant base-model fingerprints (`O(D) x GL(d_h) x P x monomial` invariant).
"""Zero-base Mystery Model Identification (`scry-audit identify`)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from . import forensics_math as F

DEFAULT_INDEX_PATH = Path(__file__).resolve().parent / "data" / "base_fingerprints.json.gz"


def extract_wu_gram_offdiag(wu: np.ndarray, n_landmarks: int = 128) -> np.ndarray:
    """Strictly O(D)-invariant upper-triangular cosine Gram vector over deterministic landmark rows (immune to degenerate SVs)."""
    w = np.asarray(wu, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] < 3 or w.shape[1] == 0:
        return np.zeros((0,), dtype=np.float32)
    l_n = min(int(n_landmarks), w.shape[0])
    idx = np.linspace(0, w.shape[0] - 1, l_n, dtype=int)
    wl = w[idx]
    wl = wl / np.maximum(np.linalg.norm(wl, axis=1, keepdims=True), 1e-12)
    g = wl @ wl.T
    return g[np.triu_indices(l_n, k=1)].astype(np.float32)


def serialize_fingerprint(fp: Mapping[str, Any]) -> dict[str, Any]:
    """Convert an extracted lineage fingerprint into a compact JSON-serializable record (~15-30 KB gzipped)."""
    if "wu_gram_off" in fp and len(fp["wu_gram_off"]) >= 3:
        off = np.asarray(fp["wu_gram_off"], dtype=np.float32)
    else:
        wu = np.asarray(fp.get("wu_rows", np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
        off = extract_wu_gram_offdiag(wu, n_landmarks=128)
    wu_gram_off = [round(float(x), 4) for x in off.tolist()] if off.size else []
    return {
        "repo": str(fp.get("repo", "")),
        "family": str(fp.get("family", "")),
        "layout": {
            "n_heads": int((fp.get("layout") or {}).get("n_heads", 0)),
            "n_kv": int((fp.get("layout") or {}).get("n_kv", 0)),
            "head_dim": int((fp.get("layout") or {}).get("head_dim", 0)),
        },
        "spectra": {k: [round(float(x), 6) for x in np.asarray(v).tolist()] for k, v in (fp.get("spectra") or {}).items()},
        "ov_signs": {k: [round(float(x), 5) for x in np.asarray(v).tolist()] for k, v in (fp.get("ov_signs") or {}).items()},
        "swiglu": {k: [round(float(x), 6) for x in np.asarray(v).tolist()] for k, v in (fp.get("swiglu") or {}).items()},
        "wu_gram_off": wu_gram_off,
    }


def deserialize_fingerprint(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Restore a serialized base-index record into a compare-ready fingerprint dict."""
    wu_off = np.asarray(rec.get("wu_gram_off") or [], dtype=np.float32)
    wu_sk = np.asarray(rec.get("wu_sketch") or [], dtype=np.float32)
    out: dict[str, Any] = {
        "repo": str(rec.get("repo", "")),
        "family": str(rec.get("family", "")),
        "layout": dict(rec.get("layout") or {}),
        "spectra": {k: np.asarray(v, dtype=np.float64) for k, v in (rec.get("spectra") or {}).items()},
        "ov_signs": {k: np.asarray(v, dtype=np.float64) for k, v in (rec.get("ov_signs") or {}).items()},
        "swiglu": {k: np.asarray(v, dtype=np.float64) for k, v in (rec.get("swiglu") or {}).items()},
        "wu_rows": wu_sk if wu_sk.ndim == 2 else np.zeros((0, 0), dtype=np.float32),
    }
    if wu_off.ndim == 1 and wu_off.size >= 3:
        out["wu_gram_off"] = wu_off
    return out


def load_base_index(index_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load packaged or custom JSON/JSON.GZ index of base-model gauge-invariant fingerprints."""
    p = DEFAULT_INDEX_PATH if index_path is None else Path(index_path)
    if not p.is_file() and p.suffix == ".gz":
        alt = p.with_suffix("")
        if alt.is_file():
            p = alt
    if not p.is_file():
        return []
    txt = gzip.decompress(p.read_bytes()).decode("utf-8") if p.suffix == ".gz" else p.read_text(encoding="utf-8")
    raw = json.loads(txt)
    items = raw.get("bases", raw) if isinstance(raw, dict) else raw
    return [deserialize_fingerprint(item) for item in items if isinstance(item, dict)]


def identify_fingerprint(
    query_fp: Mapping[str, Any],
    base_index: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Rank all indexed base models against `query_fp` by O(D)xGL(d_h)xP-invariant distance."""
    q_comp = dict(query_fp)
    if "wu_gram_off" not in q_comp and "wu_rows" in q_comp:
        wu_arr = np.asarray(q_comp["wu_rows"])
        if wu_arr.ndim == 2 and wu_arr.shape[0] >= 3:
            q_comp["wu_gram_off"] = extract_wu_gram_offdiag(wu_arr, n_landmarks=128)
    has_query_sig = bool(
        q_comp.get("spectra") or q_comp.get("ov_signs") or q_comp.get("swiglu")
        or (len(q_comp.get("wu_gram_off", ())) >= 3)
    )
    if not has_query_sig:
        return {
            "query_repo": str(query_fp.get("repo", "")),
            "status": "insufficient_evidence",
            "best_match": None,
            "top_matches": [],
            "n_indexed_bases": len(base_index),
        }

    scored: list[dict[str, Any]] = []
    for base_fp in base_index:
        cmp = F.compare_lineage_fingerprints(q_comp, dict(base_fp))
        if cmp["lineage_tier"] == "insufficient_evidence":
            continue
        scored.append({
            "base_repo": base_fp["repo"],
            "family": base_fp.get("family", ""),
            "lineage_tier": cmp["lineage_tier"],
            "same_base": cmp["same_base_lineage_call"],
            "distance": cmp["lineage_distance"],
            "spec_log_l1": cmp["bilateral_spec_log_l1"],
            "ov_sign_l1": cmp["ov_sign_profile_l1"],
            "wu_cka": (cmp["wu_gram_alignment"] or {}).get("linear_cka"),
            "wu_pearson": (cmp["wu_gram_alignment"] or {}).get("gram_pearson"),
        })
    scored.sort(key=lambda r: float(r["distance"]))
    best = scored[0] if scored else None
    return {
        "query_repo": str(query_fp.get("repo", "")),
        "status": "ok" if best is not None else "insufficient_evidence",
        "best_match": best,
        "top_matches": scored[:top_k],
        "n_indexed_bases": len(base_index),
    }


def run_identify(
    repo: str,
    *,
    subdir: str = "",
    index_path: Path | str | None = None,
    auto_diff: bool = False,
    verbose: bool = False,
    anonymous: bool = False,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Stream one fingerprint from `repo` and match against the local base-model index (optional auto-diff)."""
    from .forensics_cli import extract_lineage_fingerprint, run_diff

    t0 = time.perf_counter()
    bases = load_base_index(index_path)
    if not bases:
        raise RuntimeError(f"Base fingerprint index not found or empty at {index_path or DEFAULT_INDEX_PATH}")
    q_fp = extract_lineage_fingerprint(repo, subdir=subdir, verbose=verbose, anonymous=anonymous, max_bytes=max_bytes)
    res = identify_fingerprint(q_fp, bases, top_k=5)
    tot_mb = float(q_fp.get("mb_streamed", 0.0))
    res["mb_streamed"] = round(tot_mb, 2)
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)

    best = res.get("best_match")
    if auto_diff and best and best.get("same_base") and best["base_repo"] != repo:
        if verbose:
            print(f"[scry-audit] Auto-running forensic diff against identified base {best['base_repo']} ...", file=sys.stderr, flush=True)
        diff_res = run_diff(best["base_repo"], repo, target_subdir=subdir, verbose=verbose, anonymous=anonymous, max_bytes=max_bytes)
        res["auto_diff"] = diff_res
        res["mb_streamed"] = round(tot_mb + float(diff_res.get("mb_streamed", 0.0)), 2)
        res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return res


def format_identify_summary(res: dict[str, Any]) -> str:
    """Format a compact terminal report for `scry-audit identify`."""
    best = res.get("best_match") or {}
    lines = [
        f"scry-audit identify | Query: {res['query_repo']} (against {res['n_indexed_bases']} indexed open bases)",
        f"  Streamed {res.get('mb_streamed', 0.0):.1f} MB over HTTP-206 in {res.get('elapsed_s', 0.0):.1f}s",
        f"  Best Match : {best.get('base_repo', 'none')}  [{best.get('lineage_tier', 'unknown')}]  (dist={best.get('distance')}, spec_L1={best.get('spec_log_l1')}, W_U_CKA={best.get('wu_cka')})",
        "",
        "Top Candidates:",
    ]
    for m in res.get("top_matches", [])[:5]:
        lines.append(
            f"  - {m['base_repo']:42s} | {m['lineage_tier']:18s} | dist={m['distance']:.5f} | spec_L1={m['spec_log_l1']} | CKA={m['wu_cka']}"
        )
    if isinstance(res.get("auto_diff"), dict):
        from .forensics_cli import format_diff_summary
        lines.append("")
        lines.append(format_diff_summary(res["auto_diff"]))
    return "\n".join(lines)
