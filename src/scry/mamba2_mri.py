# Depends on: __future__, math, typing, numpy, scry.{relu2_gauge_orbit,vision_bus}.
# Provides: Pure-FP64 zero-data 3D weight geometry for Mamba-2 state-space layers (`analyze_mamba2_ssm_layer`) and ReLU^2 MoE layers (`analyze_relu2_moe_layer`), strictly invariant to O(D) residual rotations, GL(N) state-space transforms, head/neuron permutations, and cubic ReLU^2 gauge orbits.
"""Pure-FP64 zero-data scry MRI for Mamba-2 SSM layers and ReLU^2 MoE blocks."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .relu2_gauge_orbit import apply_relu2_gauge_np, relu2_gauge_scales
from .vision_bus import enrichment


def _softplus(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 30.0, x64, np.log1p(np.exp(np.clip(x64, -80.0, 30.0))))


def _shannon_erank(sv: np.ndarray) -> float:
    s2 = np.asarray(sv, dtype=np.float64) ** 2
    tot = float(np.sum(s2))
    if tot <= 1e-30:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-30]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _gini(vals: np.ndarray) -> float:
    v = np.sort(np.abs(np.asarray(vals, dtype=np.float64)).reshape(-1))
    n = v.size
    tot = float(np.sum(v))
    if n == 0 or tot <= 1e-30:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * v) / (n * tot))


def _bilinear_stats(left_rows: np.ndarray, right_rows: np.ndarray) -> dict[str, float]:
    """O(D) x GL(r)-invariant stats of M = left_rows^T @ right_rows (shape [D, D]) via compact QR."""
    a = np.asarray(left_rows, dtype=np.float64)   # [r, D]
    b = np.asarray(right_rows, dtype=np.float64)  # [r, D]
    aa = a @ a.T
    bb = b @ b.T
    ab = a @ b.T
    fro2 = float(np.sum(aa * bb))
    fro = math.sqrt(max(fro2, 0.0))
    tr_m = float(np.sum(a * b))
    tr_m2 = float(np.sum(ab * ab.T))
    sym_frac = float(np.clip(0.5 * (1.0 + tr_m2 / max(fro2, 1e-30)), 0.0, 1.0))
    _, ra = np.linalg.qr(a.T, mode="reduced")
    _, rb = np.linalg.qr(b.T, mode="reduced")
    sv = np.linalg.svd(ra @ rb.T, compute_uv=False)
    nuc = float(np.sum(sv))
    return {
        "fro": fro,
        "tr_norm": tr_m / max(nuc, 1e-30),
        "sym_frac": sym_frac,
        "erank": _shannon_erank(sv),
    }


def _head_ov_stats(w_out_h: np.ndarray, w_in_h: np.ndarray) -> tuple[float, float, float]:
    """O(D)-invariant (fro, tr_norm, erank) of M = w_out_h @ w_in_h where w_out_h is [D, d_h], w_in_h is [d_h, D]."""
    _, ro = np.linalg.qr(w_out_h, mode="reduced")
    _, ri = np.linalg.qr(w_in_h.T, mode="reduced")
    sv = np.linalg.svd(ro @ ri.T, compute_uv=False)
    fro = float(np.linalg.norm(sv))
    nuc = float(np.sum(sv))
    tr_m = float(np.sum(w_out_h.T * w_in_h))
    return fro, tr_m / max(nuc, 1e-30), _shannon_erank(sv)


def analyze_mamba2_ssm_layer(
    in_proj: np.ndarray,
    out_proj: np.ndarray,
    a_log: np.ndarray,
    d_skip: np.ndarray,
    dt_bias: np.ndarray,
    conv1d_weight: np.ndarray,
    *,
    mixer_norm: np.ndarray | None = None,
    pre_norm: np.ndarray | None = None,
    n_heads: int = 64,
    head_dim: int = 64,
    n_groups: int = 8,
    ssm_state_size: int = 128,
    bases: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Zero-data O(D) x GL(N) x P_head-invariant MRI of a Mamba-2 SSM layer."""
    w_in = np.asarray(in_proj, dtype=np.float64)
    w_out = np.asarray(out_proj, dtype=np.float64)
    a_l = np.asarray(a_log, dtype=np.float64).reshape(-1)
    d_sk = np.asarray(d_skip, dtype=np.float64).reshape(-1)
    dt_b = np.asarray(dt_bias, dtype=np.float64).reshape(-1)
    conv = np.asarray(conv1d_weight, dtype=np.float64)
    if conv.ndim == 3 and conv.shape[1] == 1:
        conv = conv[:, 0, :]

    d_inner = int(n_heads) * int(head_dim)
    g_dim = int(n_groups) * int(ssm_state_size)
    exp_in = 2 * d_inner + 2 * g_dim + int(n_heads)
    if w_in.ndim != 2 or w_in.shape[0] != exp_in:
        raise ValueError(f"Expected in_proj rows={exp_in}, got {w_in.shape}")
    d_model = int(w_in.shape[1])
    if w_out.shape != (d_model, d_inner):
        raise ValueError(f"Expected out_proj shape {(d_model, d_inner)}, got {w_out.shape}")
    if conv.shape[0] != d_inner + 2 * g_dim:
        raise ValueError(f"Expected conv1d rows={d_inner + 2 * g_dim}, got {conv.shape}")

    pn = np.ones((d_model,), dtype=np.float64) if pre_norm is None else np.asarray(pre_norm, dtype=np.float64).reshape(-1)
    mn = np.ones((d_inner,), dtype=np.float64) if mixer_norm is None else np.asarray(mixer_norm, dtype=np.float64).reshape(-1)
    w_in_f = w_in * pn[None, :]

    o0 = d_inner
    o1 = o0 + d_inner
    o2 = o1 + g_dim
    o3 = o2 + g_dim
    wz, wx, wb, wc, wdt = w_in_f[:o0], w_in_f[o0:o1], w_in_f[o1:o2], w_in_f[o2:o3], w_in_f[o3:]

    # 1. Exact resting SSM memory half-lives (tokens) and skip bypass D
    a_rate = np.exp(a_l)
    dt_rest = _softplus(dt_b)
    decay_rate = np.maximum(a_rate * dt_rest, 1e-12)
    alpha_rest = np.exp(-decay_rate)
    half_lives = math.log(2.0) / decay_rate
    hl_sorted = np.sort(half_lives)
    p10, p50, p90 = [float(np.percentile(hl_sorted, q)) for q in (10, 50, 90)]

    # 2. 5-lane in_proj energy split
    lane_e = {k: float(np.sum(m * m)) for k, m in (("z", wz), ("x", wx), ("B", wb), ("C", wc), ("dt", wdt))}
    tot_e = max(sum(lane_e.values()), 1e-30)
    lane_frac = {k: round(v / tot_e, 5) for k, v in lane_e.items()}

    # 3. 4-tap causal conv1d anatomy (last tap = current token t; earlier taps = delayed context)
    cx, cb, cc = conv[:d_inner], conv[d_inner : d_inner + g_dim], conv[d_inner + g_dim :]
    conv_profile: dict[str, Any] = {}
    for name, cm in (("x", cx), ("B", cb), ("C", cc)):
        tap_e = np.sum(cm * cm, axis=0)
        frac = tap_e / max(float(np.sum(tap_e)), 1e-30)
        conv_profile[name] = {
            "tap_energy_frac": [round(float(v), 5) for v in frac],
            "current_tap_frac": round(float(frac[-1]), 5),
            "delay_tap_frac": round(float(1.0 - frac[-1]), 5),
        }

    # 4. O(D) x GL(N)-invariant C^T B state-addressing bilinear operator (Mamba-2's Q^T K!)
    cb_raw, cb_dc = [], []
    cb_dc_b = np.sum(cb, axis=1)
    cb_dc_c = np.sum(cc, axis=1)
    for g in range(n_groups):
        s, e = g * ssm_state_size, (g + 1) * ssm_state_size
        cb_raw.append(_bilinear_stats(wc[s:e], wb[s:e]))
        cb_dc.append(_bilinear_stats(wc[s:e] * cb_dc_c[s:e, None], wb[s:e] * cb_dc_b[s:e, None]))

    # 5. O(D) x P_head-invariant out_proj * norm * x operator (Mamba-2's OV circuit!) + skip & z-x alignment
    ox_fros, ox_trs, ox_ers = [], [], []
    skip_trs, zx_cos = [], []
    cx_now = cx[:, -1]
    for h in range(n_heads):
        s, e = h * head_dim, (h + 1) * head_dim
        wo_h = w_out[:, s:e] * mn[None, s:e]
        wx_h = wx[s:e, :]
        wz_h = wz[s:e, :]
        fro, trn, er = _head_ov_stats(wo_h, wx_h)
        ox_fros.append(fro)
        ox_trs.append(trn)
        ox_ers.append(er)
        _, sk_trn, _ = _head_ov_stats(wo_h * (d_sk[h] * cx_now[None, s:e]), wx_h)
        skip_trs.append(sk_trn)
        den = max(float(np.linalg.norm(wz_h) * np.linalg.norm(wx_h)), 1e-30)
        zx_cos.append(float(np.sum(wz_h * wx_h) / den))

    fro_arr = np.asarray(ox_fros, dtype=np.float64)
    tr_arr = np.asarray(ox_trs, dtype=np.float64)
    sk_arr = np.asarray(skip_trs, dtype=np.float64)
    dead_thr = 0.05 * float(np.median(fro_arr)) if fro_arr.size else 0.0

    base_enr: dict[str, Any] = {}
    if bases:
        for bname, u in bases.items():
            base_enr[bname] = {
                "z": round(enrichment(wz, u, side="right"), 4),
                "x": round(enrichment(wx, u, side="right"), 4),
                "B": round(enrichment(wb, u, side="right"), 4),
                "C": round(enrichment(wc, u, side="right"), 4),
                "dt": round(enrichment(wdt, u, side="right"), 4),
                "out": round(enrichment(w_out * mn[None, :], u, side="left"), 4),
            }

    return {
        "n_heads": int(n_heads),
        "head_dim": int(head_dim),
        "n_groups": int(n_groups),
        "ssm_state_size": int(ssm_state_size),
        "timescales": {
            "half_life_min": round(float(hl_sorted[0]), 3),
            "half_life_p10": round(p10, 3),
            "half_life_median": round(p50, 3),
            "half_life_p90": round(p90, 3),
            "half_life_max": round(float(hl_sorted[-1]), 3),
            "span_max_min": round(float(hl_sorted[-1] / max(hl_sorted[0], 1e-12)), 2),
            "span_p90_p10": round(float(p90 / max(p10, 1e-12)), 2),
            "alpha_rest_median": round(float(np.median(alpha_rest)), 5),
            "n_fast_lt4": int(np.sum(half_lives < 4.0)),
            "n_long_gt100": int(np.sum(half_lives > 100.0)),
            "n_ultra_gt1000": int(np.sum(half_lives > 1000.0)),
            "half_lives_sorted_q": [round(float(np.percentile(hl_sorted, q)), 2) for q in (0, 25, 50, 75, 100)],
        },
        "skip_D": {
            "mean": round(float(np.mean(d_sk)), 4),
            "median": round(float(np.median(d_sk)), 4),
            "min": round(float(np.min(d_sk)), 4),
            "max": round(float(np.max(d_sk)), 4),
            "frac_neg": round(float(np.mean(d_sk < 0.0)), 4),
            "frac_gt1": round(float(np.mean(d_sk > 1.0)), 4),
        },
        "in_proj_lane_frac": lane_frac,
        "conv1d": conv_profile,
        "cb_operator": {
            "sym_mean": round(float(np.mean([r["sym_frac"] for r in cb_raw])), 5),
            "sym_max": round(float(np.max([r["sym_frac"] for r in cb_raw])), 5),
            "tr_norm_mean": round(float(np.mean([r["tr_norm"] for r in cb_raw])), 5),
            "erank_mean": round(float(np.mean([r["erank"] for r in cb_raw])), 2),
            "erank_frac": round(float(np.mean([r["erank"] for r in cb_raw]) / max(ssm_state_size, 1)), 4),
            "dc_tr_norm_mean": round(float(np.mean([r["tr_norm"] for r in cb_dc])), 5),
            "dc_sym_mean": round(float(np.mean([r["sym_frac"] for r in cb_dc])), 5),
        },
        "ox_operator": {
            "fro_mean": round(float(np.mean(fro_arr)), 4),
            "dead_heads": int(np.sum(fro_arr < dead_thr)),
            "tr_norm_mean": round(float(np.mean(tr_arr)), 5),
            "n_copy_gt005": int(np.sum(tr_arr > 0.05)),
            "n_anti_lt_m005": int(np.sum(tr_arr < -0.05)),
            "erank_mean": round(float(np.mean(ox_ers)), 2),
            "skip_tr_norm_mean": round(float(np.mean(sk_arr)), 5),
            "skip_n_copy_gt005": int(np.sum(sk_arr > 0.05)),
            "skip_n_anti_lt_m005": int(np.sum(sk_arr < -0.05)),
            "zx_cos_mean": round(float(np.mean(zx_cos)), 5),
            "zx_cos_abs_mean": round(float(np.mean(np.abs(zx_cos))), 5),
        },
        "base_enrichment": base_enr,
    }


def _relu2_ffn_stats(
    wu: np.ndarray,
    wd: np.ndarray,
    pre_norm: np.ndarray | None = None,
    bases: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Cubic ReLU^2 gauge coordinates plus strictly O(D) x P x cubic-gauge-invariant balanced stats."""
    wu64 = np.asarray(wu, dtype=np.float64)
    wd64 = np.asarray(wd, dtype=np.float64)
    if pre_norm is not None:
        pn = np.asarray(pre_norm, dtype=np.float64).reshape(-1)
        wu64 = wu64 * pn[None, :]
    nu = np.linalg.norm(wu64, axis=1)
    nd = np.linalg.norm(wd64, axis=0)
    ratio = nd / np.maximum(nu, 1e-12)
    # Cubic gauge invariant per-neuron magnitude: (||wu||^2 * ||wd||)^(1/3)
    inv_mag = np.cbrt((nu * nu) * nd)
    # Gauge-invariant balanced pair (min_energy: ||wd'|| / ||wu'|| = 1/sqrt(2))
    scales = relu2_gauge_scales(wu64, wd64, target="min_energy")
    bal = apply_relu2_gauge_np(wu64, wd64, scales)
    bu, bd = bal["wu"], bal["wd"]
    # Strictly O(D) x P x cubic-gauge-invariant cosine between each neuron's read & write vector
    dot = np.sum(bu * bd.T, axis=1)
    cos_ud = dot / np.maximum(np.linalg.norm(bu, axis=1) * np.linalg.norm(bd, axis=0), 1e-30)
    # Weighted by cubic-invariant energy
    w_inv = inv_mag ** 2
    w_tot = max(float(np.sum(w_inv)), 1e-30)
    weighted_cos = float(np.sum(w_inv * cos_ud) / w_tot)
    out: dict[str, Any] = {
        "d_ff": int(wu64.shape[0]),
        "wd_over_wu_median": round(float(np.median(ratio)), 5),
        "wd_over_wu_p10": round(float(np.percentile(ratio, 10)), 5),
        "wd_over_wu_p90": round(float(np.percentile(ratio, 90)), 5),
        "inv_energy_gini": round(_gini(inv_mag), 5),
        "inv_energy_mean": round(float(np.mean(inv_mag)), 5),
        "ud_cos_mean": round(float(np.mean(cos_ud)), 5),
        "ud_cos_weighted": round(weighted_cos, 5),
        "frac_inhibitory_ud": round(float(np.mean(cos_ud < 0.0)), 4),
    }
    if bases:
        out["base_enrichment"] = {
            name: {
                "up": round(enrichment(bu, u, side="right"), 4),
                "down": round(enrichment(bd, u, side="left"), 4),
            }
            for name, u in bases.items()
        }
    return out


def analyze_relu2_moe_layer(
    router_w: np.ndarray,
    *,
    router_bias: np.ndarray | None = None,
    shared_up: np.ndarray | None = None,
    shared_down: np.ndarray | None = None,
    sample_experts: list[tuple[np.ndarray, np.ndarray]] | None = None,
    pre_norm: np.ndarray | None = None,
    bases: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Zero-data O(D)-invariant MRI of a ReLU^2 MoE layer (router, shared expert, and sampled experts)."""
    rw = np.asarray(router_w, dtype=np.float64)
    if pre_norm is not None:
        rw_f = rw * np.asarray(pre_norm, dtype=np.float64).reshape(1, -1)
    else:
        rw_f = rw
    sv_r = np.linalg.svd(rw_f, compute_uv=False)
    rn = rw_f / np.maximum(np.linalg.norm(rw_f, axis=1, keepdims=True), 1e-12)
    gram = rn @ rn.T
    n_e = rw_f.shape[0]
    off = gram[~np.eye(n_e, dtype=bool)]
    r_rep: dict[str, Any] = {
        "n_experts": int(n_e),
        "erank": round(_shannon_erank(sv_r), 2),
        "pairwise_cos_mean": round(float(np.mean(off)), 5) if off.size else 0.0,
        "pairwise_abs_cos_mean": round(float(np.mean(np.abs(off))), 5) if off.size else 0.0,
    }
    if router_bias is not None:
        rb = np.asarray(router_bias, dtype=np.float64).reshape(-1)
        r_rep["bias_std"] = round(float(np.std(rb)), 5)
        r_rep["bias_min"] = round(float(np.min(rb)), 5)
        r_rep["bias_max"] = round(float(np.max(rb)), 5)
    if bases:
        r_rep["base_enrichment"] = {
            name: round(enrichment(rw_f, u, side="right"), 4) for name, u in bases.items()
        }

    rep: dict[str, Any] = {"router": r_rep}
    if shared_up is not None and shared_down is not None:
        rep["shared_expert"] = _relu2_ffn_stats(shared_up, shared_down, pre_norm=pre_norm, bases=bases)
    if sample_experts:
        ex_stats = [_relu2_ffn_stats(wu, wd, pre_norm=pre_norm, bases=bases) for wu, wd in sample_experts]
        rep["sampled_experts"] = {
            "n_sampled": len(ex_stats),
            "wd_over_wu_median": round(float(np.median([e["wd_over_wu_median"] for e in ex_stats])), 5),
            "inv_energy_gini_mean": round(float(np.mean([e["inv_energy_gini"] for e in ex_stats])), 5),
            "ud_cos_weighted_mean": round(float(np.mean([e["ud_cos_weighted"] for e in ex_stats])), 5),
            "frac_inhibitory_mean": round(float(np.mean([e["frac_inhibitory_ud"] for e in ex_stats])), 4),
        }
        if bases:
            rep["sampled_experts"]["base_enrichment"] = {
                name: {
                    "up": round(float(np.mean([e["base_enrichment"][name]["up"] for e in ex_stats])), 4),
                    "down": round(float(np.mean([e["base_enrichment"][name]["down"] for e in ex_stats])), 4),
                }
                for name in bases
            }
    return rep
