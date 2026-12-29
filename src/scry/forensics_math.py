# Depends on: __future__, math, typing, numpy.
# Provides: Pure-FP64 zero-data model forensics & gauge-invariant lineage math (`analyze_delta_matrix`, `classify_posttrain_signature`, `compute_bilateral_spectrum`, `compute_swiglu_invariant_profile`, `compute_ov_sign_profile`, `compute_token_gram_cka`, `compare_lineage_fingerprints`, `analyze_lm_head_common_mode`).
"""Pure-FP64 zero-data model forensics, post-training anatomy, and gauge-invariant lineage math."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _gini(vals: np.ndarray) -> float:
    v = np.sort(np.abs(np.asarray(vals, dtype=np.float64).reshape(-1)))
    tot = float(np.sum(v))
    if v.size == 0 or tot <= 1e-30:
        return 0.0
    idx = np.arange(1, v.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v)) / (v.size * tot) - (v.size + 1.0) / v.size)


def randomized_sv(mat: np.ndarray, rank: int = 128, n_iter: int = 2, seed: int = 7) -> np.ndarray:
    """Fast deterministic FP64 top-`rank` singular values of `mat` (strictly O(m)xO(n) invariant)."""
    a = np.asarray(mat, dtype=np.float64)
    m, n = a.shape
    r = min(rank, m, n)
    if r == 0:
        return np.zeros((0,), dtype=np.float64)
    if min(m, n) <= r + 16:
        return np.linalg.svd(a, compute_uv=False)[:r]
    rng = np.random.default_rng(seed)
    k = min(min(m, n), r + 16)
    if m <= n:
        om = rng.standard_normal((n, k))
        y = a @ om
        for _ in range(n_iter):
            q, _ = np.linalg.qr(y)
            y = a @ (a.T @ q)
        q, _ = np.linalg.qr(y)
        return np.linalg.svd(q.T @ a, compute_uv=False)[:r]
    om = rng.standard_normal((m, k))
    y = a.T @ om
    for _ in range(n_iter):
        q, _ = np.linalg.qr(y)
        y = a.T @ (a @ q)
    q, _ = np.linalg.qr(y)
    return np.linalg.svd(a @ q, compute_uv=False)[:r]


def analyze_delta_matrix(w_base: np.ndarray, w_target: np.ndarray, rank: int = 128, seed: int = 7) -> dict[str, Any]:
    """Forensic spectral + Marchenko-Pastur + rank-concentration scan of `dW = W_target - W_base`."""
    wb = np.asarray(w_base, dtype=np.float64)
    wt = np.asarray(w_target, dtype=np.float64)
    dw = wt - wb
    m, n = dw.shape
    nb = float(np.linalg.norm(wb))
    e_tot = float(np.sum(dw * dw))
    nd = math.sqrt(max(e_tot, 0.0))
    rel = nd / max(nb, 1e-12)
    if e_tot <= 1e-24:
        return {
            "shape": [int(m), int(n)], "rel_frob_pct": 0.0, "smax": 0.0,
            "top1_e": 0.0, "top4_e": 0.0, "top16_e": 0.0, "top64_e": 0.0,
            "erank": 0.0, "mp_edge": 0.0, "mp_snr": 0.0, "mp_spikes_gt13": 0,
            "col_norm_gini": 0.0,
        }
    s = randomized_sv(dw, rank=rank, n_iter=2, seed=seed)
    s2 = s ** 2
    s2_sum = max(float(np.sum(s2)), 1e-30)
    p = s2 / s2_sum
    erank = math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30)))))
    rem = max(1, min(m, n) - len(s))
    if rem > 4 and e_tot > s2_sum:
        sigma2 = (e_tot - s2_sum) / (rem * max(m, n))
    else:
        sigma2 = float(np.median(s2)) / max(m, n) if s2.size else 0.0
    mp_edge = math.sqrt(max(sigma2, 0.0)) * (math.sqrt(m) + math.sqrt(n))
    mp_snr = float(s[0] / max(mp_edge, 1e-12)) if mp_edge > 0 else 0.0
    spikes = int(np.sum(s > 1.3 * mp_edge)) if mp_edge > 0 else 0
    return {
        "shape": [int(m), int(n)],
        "rel_frob_pct": round(rel * 100.0, 5),
        "smax": round(float(s[0]), 5),
        "top1_e": round(float(s2[0] / e_tot), 5),
        "top4_e": round(float(np.sum(s2[:4]) / e_tot), 5),
        "top16_e": round(float(np.sum(s2[:16]) / e_tot), 5),
        "top64_e": round(float(np.sum(s2[:64]) / e_tot), 5),
        "erank": round(erank, 2),
        "mp_edge": round(mp_edge, 5),
        "mp_snr": round(mp_snr, 3),
        "mp_spikes_gt13": spikes,
        "col_norm_gini": round(_gini(np.linalg.norm(dw, axis=0)), 5),
    }


def classify_posttrain_signature(agg: dict[str, Any]) -> dict[str, Any]:
    """Zero-data rule-based post-training anatomy classifier from aggregated delta scan metrics."""
    rel = float(agg.get("mean_rel_frob_pct", 0.0))
    top1 = float(agg.get("mean_top1_e", 0.0))
    top4 = float(agg.get("mean_top4_e", 0.0))
    top16 = float(agg.get("mean_top16_e", 0.0))
    top64 = float(agg.get("mean_top64_e", 0.0))
    snr = float(agg.get("mean_mp_snr", 0.0))
    spikes = float(agg.get("mean_mp_spikes", 0.0))
    erank = float(agg.get("mean_erank", 0.0))
    attn_over_mlp = float(agg.get("attn_to_mlp_rel_ratio", 1.0))

    flags: list[str] = []
    if rel < 1e-4:
        label = "verbatim_copy"
    elif snr < 1.35 and spikes < 1.0:
        label = "quant_or_isotropic_noise_floor"
    elif top1 >= 0.45 and erank <= 4.0:
        label = "rank1_abliteration_or_steering"
    elif top16 >= 0.70 or (top4 >= 0.55 and erank <= 16.0):
        label = "low_rank_lora_or_distill_collapse"
    elif rel < 0.15 and spikes >= 10.0:
        label = "surgical_grpo_or_micro_rl"
    elif attn_over_mlp >= 1.5 and top64 >= 0.45:
        label = "attn_dominant_verification_or_routing_rl"
    elif rel >= 0.45 and top64 < 0.35 and spikes >= 50.0:
        label = "deep_full_rank_sft_or_rl_rewrite"
    else:
        label = "mid_scale_full_param_posttrain"

    if top1 >= 0.20 and label != "rank1_abliteration_or_steering":
        flags.append("strong_rank1_spike_possible_abliteration")
    if top16 >= 0.50 and label not in ("low_rank_lora_or_distill_collapse", "rank1_abliteration_or_steering"):
        flags.append("lora_like_rank16_concentration")
    if snr >= 8.0:
        flags.append("high_mp_signal_to_noise")
    if rel > 0.0 and spikes < 2.0:
        flags.append("low_structured_signal_check_quant_noise")

    return {"regime": label, "flags": flags}


def analyze_lm_head_common_mode(
    wu_base: np.ndarray, wu_a: np.ndarray, wu_b: np.ndarray | None = None
) -> dict[str, Any]:
    """Row-wise `lm_head` shift profile and optional two-donor common-mode correlation check."""
    wb = np.asarray(wu_base, dtype=np.float64)
    da = np.asarray(wu_a, dtype=np.float64) - wb
    rn_b = np.linalg.norm(wb, axis=1)
    rn_a = np.linalg.norm(da, axis=1)
    rel_rows = rn_a / np.maximum(rn_b, 1e-12)
    out: dict[str, Any] = {
        "n_rows": int(wb.shape[0]),
        "rel_frob_pct": round(float(np.linalg.norm(da) / max(float(np.linalg.norm(wb)), 1e-12)) * 100.0, 4),
        "row_rel_median_pct": round(float(np.median(rel_rows)) * 100.0, 4),
        "row_rel_p95_pct": round(float(np.percentile(rel_rows, 95)) * 100.0, 4),
        "row_shift_gini": round(_gini(rn_a), 5),
    }
    if wu_b is not None:
        db = np.asarray(wu_b, dtype=np.float64) - wb
        rn_b2 = np.linalg.norm(db, axis=1)
        valid = (rn_a > 1e-12) & (rn_b2 > 1e-12)
        if np.any(valid):
            cos = np.sum(da[valid] * db[valid], axis=1) / (rn_a[valid] * rn_b2[valid])
            out["common_mode_mean_cos"] = round(float(np.mean(cos)), 5)
            out["common_mode_frac_gt025"] = round(float(np.mean(cos > 0.25)), 5)
        else:
            out["common_mode_mean_cos"] = 0.0
            out["common_mode_frac_gt025"] = 0.0
    return out


def compute_bilateral_spectrum(mat: np.ndarray, rank: int = 64, seed: int = 7) -> np.ndarray:
    """Unit-normalized top-`rank` singular spectrum (invariant under O(m), O(n), and permutations)."""
    s = randomized_sv(mat, rank=rank, n_iter=2, seed=seed)
    nrm = float(np.linalg.norm(s))
    return (s / nrm) if nrm > 1e-12 else s


def compute_swiglu_invariant_profile(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    """Sorted unit-normalized trilinear SwiGLU neuron energies `||g_i||*||u_i||*||d_i||` (P and monomial invariant)."""
    ng = np.linalg.norm(np.asarray(w_gate, dtype=np.float64), axis=1)
    nu = np.linalg.norm(np.asarray(w_up, dtype=np.float64), axis=1)
    nd = np.linalg.norm(np.asarray(w_down, dtype=np.float64), axis=0)
    e = np.sort(ng * nu * nd)
    nrm = float(np.linalg.norm(e))
    return (e / nrm) if nrm > 1e-12 else e


def compute_ov_sign_profile(wv: np.ndarray, wo: np.ndarray, n_heads: int, n_kv: int, head_dim: int) -> np.ndarray:
    """Sorted per-head `tr(OV)/||OV||_*` profile (strictly invariant under O(D), GL(d_h), and head perm)."""
    wv64 = np.asarray(wv, dtype=np.float64).reshape(n_kv, head_dim, -1)
    wo64 = np.asarray(wo, dtype=np.float64).reshape(-1, n_heads, head_dim)
    rep = n_heads // n_kv
    vals = []
    for h in range(n_heads):
        vh = wv64[h // rep]
        oh = wo64[:, h, :]
        tr = float(np.trace(vh @ oh))
        _, ro = np.linalg.qr(oh, mode="reduced")
        _, rv = np.linalg.qr(vh.T, mode="reduced")
        nuc = float(np.sum(np.linalg.svd(ro @ rv.T, compute_uv=False)))
        vals.append(tr / max(nuc, 1e-12))
    return np.sort(np.asarray(vals, dtype=np.float64))


def compute_token_gram_cka(u_a: np.ndarray, u_b: np.ndarray) -> dict[str, float]:
    """Dimension- and O(D)-invariant token-to-token Gram CKA across matched vocab rows."""
    a = np.asarray(u_a, dtype=np.float64)
    b = np.asarray(u_b, dtype=np.float64)
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    ga, gb = an @ an.T, bn @ bn.T
    iu = np.triu_indices(a.shape[0], k=1)
    va, vb = ga[iu], gb[iu]
    pear = float(np.corrcoef(va, vb)[0, 1]) if np.std(va) > 1e-12 and np.std(vb) > 1e-12 else 0.0
    ga_c = ga - ga.mean(axis=0, keepdims=True) - ga.mean(axis=1, keepdims=True) + ga.mean()
    gb_c = gb - gb.mean(axis=0, keepdims=True) - gb.mean(axis=1, keepdims=True) + gb.mean()
    cka = float(np.sum(ga_c * gb_c) / (np.linalg.norm(ga_c) * np.linalg.norm(gb_c) + 1e-30))
    return {"gram_pearson": round(pear, 5), "linear_cka": round(cka, 5)}


def compare_lineage_fingerprints(fp_a: dict[str, Any], fp_b: dict[str, Any]) -> dict[str, Any]:
    """Gauge-invariant lineage similarity combining bilateral spectra, SwiGLU energies, OV signs, and W_U CKA."""
    def _vec_cos(x: np.ndarray, y: np.ndarray) -> float:
        k = min(len(x), len(y))
        if k == 0:
            return 0.0
        xa, yb = x[:k], y[:k]
        return float(np.dot(xa, yb) / (np.linalg.norm(xa) * np.linalg.norm(yb) + 1e-12))

    spec_cos = [
        _vec_cos(np.asarray(fp_a["spectra"][k]), np.asarray(fp_b["spectra"][k]))
        for k in fp_a.get("spectra", {}) if k in fp_b.get("spectra", {})
    ]
    spec_l1 = [
        float(np.mean(np.abs(
            np.log(np.maximum(np.asarray(fp_a["spectra"][k])[:min(len(fp_a["spectra"][k]), len(fp_b["spectra"][k]))], 1e-9))
            - np.log(np.maximum(np.asarray(fp_b["spectra"][k])[:min(len(fp_a["spectra"][k]), len(fp_b["spectra"][k]))], 1e-9))
        )))
        for k in fp_a.get("spectra", {}) if k in fp_b.get("spectra", {})
    ]
    ov_l1 = [
        float(np.mean(np.abs(np.asarray(fp_a["ov_signs"][k]) - np.asarray(fp_b["ov_signs"][k]))))
        for k in fp_a.get("ov_signs", {}) if k in fp_b.get("ov_signs", {}) and len(fp_a["ov_signs"][k]) == len(fp_b["ov_signs"][k])
    ]
    sw_l1 = [
        float(np.mean(np.abs(np.asarray(fp_a["swiglu"][k]) - np.asarray(fp_b["swiglu"][k]))))
        for k in fp_a.get("swiglu", {}) if k in fp_b.get("swiglu", {}) and len(fp_a["swiglu"][k]) == len(fp_b["swiglu"][k])
    ]
    wu_cka = None
    if "wu_rows" in fp_a and "wu_rows" in fp_b and fp_a["wu_rows"].shape[0] == fp_b["wu_rows"].shape[0]:
        wu_cka = compute_token_gram_cka(fp_a["wu_rows"], fp_b["wu_rows"])

    mean_l1 = float(np.mean(spec_l1)) if spec_l1 else 1.0
    mean_ov = float(np.mean(ov_l1)) if ov_l1 else 1.0
    cka_val = wu_cka["linear_cka"] if wu_cka is not None else None
    same_lineage = (mean_l1 < 0.08 and mean_ov < 0.06) and (cka_val is None or cka_val > 0.85)
    return {
        "bilateral_spec_mean_cos": round(float(np.mean(spec_cos)), 6) if spec_cos else None,
        "bilateral_spec_log_l1": round(mean_l1, 5) if spec_l1 else None,
        "ov_sign_profile_l1": round(mean_ov, 5) if ov_l1 else None,
        "swiglu_energy_l1": round(float(np.mean(sw_l1)), 6) if sw_l1 else None,
        "wu_gram_alignment": wu_cka,
        "same_base_lineage_call": bool(same_lineage),
    }
