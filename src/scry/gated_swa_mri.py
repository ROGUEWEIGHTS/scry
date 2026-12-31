# Depends on: __future__, math, typing, numpy, scry.vision_bus.
# Provides: Pure-FP64 zero-data 3D weight geometry for Pre/Post-Norm output-gated SWA/NoPE attention (`analyze_gated_attn_layer`) and Pre/Post-Norm SwiGLU FFNs (`analyze_postnorm_swiglu_layer`), strictly O(D)- and head/neuron-permutation invariant.
"""Pure-FP64 zero-data scry MRI for Pre/Post-Norm output-gated SWA/NoPE Transformers."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .vision_bus import enrichment, principal_angles, randomized_svd, top_basis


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


def _norm_stats(w: np.ndarray | None) -> dict[str, float]:
    if w is None:
        return {"rms": 1.0, "mean": 1.0, "std": 0.0, "gini": 0.0, "max_over_med": 1.0}
    a = np.asarray(w, dtype=np.float64).reshape(-1)
    ab = np.abs(a)
    med = max(float(np.median(ab)), 1e-12)
    return {
        "rms": round(float(np.sqrt(np.mean(a * a))), 5),
        "mean": round(float(np.mean(a)), 5),
        "std": round(float(np.std(a)), 5),
        "gini": round(_gini(ab), 5),
        "max_over_med": round(float(np.max(ab) / med), 4),
    }


def _head_ov_stats(w_out_h: np.ndarray, w_in_h: np.ndarray) -> dict[str, float]:
    """O(D)-invariant stats of M = w_out_h @ w_in_h ([D, d_h] @ [d_h, D])."""
    _, ro = np.linalg.qr(w_out_h, mode="reduced")
    _, ri = np.linalg.qr(w_in_h.T, mode="reduced")
    sv = np.linalg.svd(ro @ ri.T, compute_uv=False)
    m_vo = w_in_h @ w_out_h
    re = np.real(np.linalg.eigvals(m_vo))
    pos = float(np.sum(np.maximum(re, 0.0)))
    neg = float(np.sum(np.maximum(-re, 0.0)))
    return {
        "fro": float(np.linalg.norm(sv)),
        "tr_norm": float(np.trace(m_vo)) / max(float(np.sum(sv)), 1e-30),
        "eig_bal": (pos - neg) / max(pos + neg, 1e-30),
        "erank": _shannon_erank(sv),
    }


def _head_qk_stats(q_h: np.ndarray, k_h: np.ndarray) -> dict[str, float]:
    """O(D)-invariant stats of M = q_h^T @ k_h ([D, d_h] @ [d_h, D])."""
    qq = q_h @ q_h.T
    kk = k_h @ k_h.T
    qk = q_h @ k_h.T
    fro2 = float(np.sum(qq * kk))
    tr_m = float(np.sum(q_h * k_h))
    tr_m2 = float(np.sum(qk * qk.T))
    sym_frac = float(np.clip(0.5 * (1.0 + tr_m2 / max(fro2, 1e-30)), 0.0, 1.0))
    _, rq = np.linalg.qr(q_h.T, mode="reduced")
    _, rk = np.linalg.qr(k_h.T, mode="reduced")
    sv = np.linalg.svd(rq @ rk.T, compute_uv=False)
    return {
        "fro": math.sqrt(max(fro2, 0.0)),
        "tr_norm": tr_m / max(float(np.sum(sv)), 1e-30),
        "sym_frac": sym_frac,
        "erank": _shannon_erank(sv),
    }


def _top_svdvals(mat: np.ndarray, rank: int, seed: int) -> np.ndarray:
    """Exact singular values up to min(shape)<=256; randomized SVD approximation for larger shapes."""
    r = min(int(rank), mat.shape[0], mat.shape[1])
    if min(mat.shape) <= 256:
        return np.linalg.svd(mat, compute_uv=False)[:r]
    _, s, _ = randomized_svd(mat, rank=r, n_iter=2, seed=seed)
    return s


def _row_subspace_cos(a: np.ndarray, b: np.ndarray, rank: int = 32) -> dict[str, float]:
    ua = top_basis(a, rank=min(rank, a.shape[0], a.shape[1]), side="right")
    ub = top_basis(b, rank=min(rank, b.shape[0], b.shape[1]), side="right")
    return principal_angles(ua, ub)


def analyze_gated_attn_layer(
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    *,
    w_gate: np.ndarray | None = None,
    pre_norm: np.ndarray | None = None,
    post_norm: np.ndarray | None = None,
    q_norm: np.ndarray | None = None,
    k_norm: np.ndarray | None = None,
    head_dim: int = 128,
    bases: Mapping[str, np.ndarray] | None = None,
    svd_rank: int = 64,
    seed: int = 7,
) -> dict[str, Any]:
    """Zero-data O(D) x P_head-invariant MRI of a Pre/Post-Norm output-gated GQA layer."""
    wq64 = np.asarray(wq, dtype=np.float64)
    wk64 = np.asarray(wk, dtype=np.float64)
    wv64 = np.asarray(wv, dtype=np.float64)
    wo64 = np.asarray(wo, dtype=np.float64)
    d_model, d_attn = wo64.shape
    if wq64.shape != (d_attn, d_model):
        raise ValueError(f"Expected wq shape {(d_attn, d_model)}, got {wq64.shape}")
    if wk64.shape[1] != d_model or wv64.shape != wk64.shape:
        raise ValueError(f"Incompatible wk/wv shapes {wk64.shape}, {wv64.shape} for d_model={d_model}")
    if int(head_dim) < 1 or d_attn < int(head_dim) or wk64.shape[0] < int(head_dim):
        raise ValueError(f"Invalid head_dim={head_dim} for d_attn={d_attn}, d_kv={wk64.shape[0]}")
    if d_attn % head_dim != 0 or wk64.shape[0] % head_dim != 0:
        raise ValueError(f"head_dim={head_dim} must divide d_attn={d_attn} and d_kv={wk64.shape[0]}")

    n_heads, n_kv = d_attn // head_dim, wk64.shape[0] // head_dim
    if n_kv < 1 or n_heads % n_kv != 0:
        raise ValueError(f"n_kv={n_kv} must evenly divide n_heads={n_heads}")
    rep = n_heads // n_kv
    g_pre = np.ones((d_model,), dtype=np.float64) if pre_norm is None else np.asarray(pre_norm, dtype=np.float64).reshape(-1)
    g_post = np.ones((d_model,), dtype=np.float64) if post_norm is None else np.asarray(post_norm, dtype=np.float64).reshape(-1)
    gq = np.ones((head_dim,), dtype=np.float64) if q_norm is None else np.asarray(q_norm, dtype=np.float64).reshape(-1)
    gk = np.ones((head_dim,), dtype=np.float64) if k_norm is None else np.asarray(k_norm, dtype=np.float64).reshape(-1)

    wq_f, wk_f, wv_f = wq64 * g_pre[None, :], wk64 * g_pre[None, :], wv64 * g_pre[None, :]
    wo_f = g_post[:, None] * wo64
    qh_all = wq_f.reshape(n_heads, head_dim, d_model) * gq[None, :, None]
    kh_all = wk_f.reshape(n_kv, head_dim, d_model) * gk[None, :, None]
    vh_all = wv_f.reshape(n_kv, head_dim, d_model)
    oh_all = wo_f.reshape(d_model, n_heads, head_dim)

    ov_fros, ov_trs, ov_bals, ov_eranks = [], [], [], []
    qk_fros, qk_trs, qk_syms, qk_eranks = [], [], [], []
    head_o_bases: list[np.ndarray] = []
    for h in range(n_heads):
        kv = h // rep
        ov = _head_ov_stats(oh_all[:, h, :], vh_all[kv])
        qk = _head_qk_stats(qh_all[h], kh_all[kv])
        ov_fros.append(ov["fro"])
        ov_trs.append(ov["tr_norm"])
        ov_bals.append(ov["eig_bal"])
        ov_eranks.append(ov["erank"])
        qk_fros.append(qk["fro"])
        qk_trs.append(qk["tr_norm"])
        qk_syms.append(qk["sym_frac"])
        qk_eranks.append(qk["erank"])
        o_h = oh_all[:, h, :]
        if float(np.linalg.norm(o_h)) > 0.0:
            q_o, _ = np.linalg.qr(o_h, mode="reduced")
            head_o_bases.append(q_o)
        else:
            head_o_bases.append(np.zeros((d_model, 0), dtype=np.float64))

    group_o_overlaps, group_sign_splits, group_tr_stds = [], [], []
    for g in range(n_kv):
        h0, h1 = g * rep, (g + 1) * rep
        gtr = ov_trs[h0:h1]
        group_tr_stds.append(float(np.std(gtr)))
        group_sign_splits.append(1 if (any(x > 0.05 for x in gtr) and any(x < -0.05 for x in gtr)) else 0)
        if rep > 1:
            overlaps = [
                float(np.sqrt(np.sum((head_o_bases[i].T @ head_o_bases[j]) ** 2) / head_dim))
                for i in range(h0, h1)
                for j in range(i + 1, h1)
                if head_o_bases[i].shape[1] > 0 and head_o_bases[j].shape[1] > 0
            ]
            if overlaps:
                group_o_overlaps.append(float(np.mean(overlaps)))

    gate_info: dict[str, Any] = {}
    wg_f = None
    if w_gate is not None:
        wg64 = np.asarray(w_gate, dtype=np.float64)
        if wg64.shape != (d_attn, d_model):
            raise ValueError(f"Expected w_gate shape {(d_attn, d_model)}, got {wg64.shape}")
        wg_f = wg64 * g_pre[None, :]
        s_g = _top_svdvals(wg_f, min(svd_rank, d_attn, d_model), seed)
        g_fro2 = float(np.sum(wg_f * wg_f))
        head_g_fros = [float(np.linalg.norm(wg_f[h * head_dim : (h + 1) * head_dim])) for h in range(n_heads)]
        ch_g_norm = np.linalg.norm(wg_f, axis=1)
        ch_o_norm = np.linalg.norm(wo_f, axis=0)
        ch_corr = float(np.corrcoef(ch_g_norm, ch_o_norm)[0, 1]) if (np.std(ch_g_norm) > 1e-12 and np.std(ch_o_norm) > 1e-12) else 0.0
        gate_q_row_cos = float(np.mean(np.sum(wg_f * wq_f, axis=1) / (ch_g_norm * np.linalg.norm(wq_f, axis=1) + 1e-12)))
        gate_info = {
            "fro": round(math.sqrt(max(g_fro2, 0.0)), 4),
            "erank_sub": round(_shannon_erank(s_g), 2),
            "top32_energy": round(float(np.sum(s_g[:32] ** 2) / max(g_fro2, 1e-30)), 5),
            "head_norm_gini": round(_gini(np.array(head_g_fros)), 5),
            "ch_norm_corr_with_wo": round(ch_corr, 5),
            "row_cos_with_q": round(gate_q_row_cos, 5),
            "subspace_vs_q": _row_subspace_cos(wg_f, wq_f, rank=32),
            "subspace_vs_k": _row_subspace_cos(wg_f, wk_f, rank=min(32, wk_f.shape[0])),
            "subspace_vs_v": _row_subspace_cos(wg_f, wv_f, rank=min(32, wv_f.shape[0])),
        }

    base_enr: dict[str, dict[str, float]] = {}
    if bases:
        for name, u in bases.items():
            row = {
                "Q": round(enrichment(wq_f, u, side="right"), 4),
                "K": round(enrichment(wk_f, u, side="right"), 4),
                "V": round(enrichment(wv_f, u, side="right"), 4),
                "O_out": round(enrichment(wo_f, u, side="left"), 4),
            }
            if wg_f is not None:
                row["Gate"] = round(enrichment(wg_f, u, side="right"), 4)
            base_enr[name] = row

    return {
        "n_heads": n_heads, "n_kv": n_kv, "head_dim": head_dim, "d_model": d_model,
        "attn_width_ratio": round(d_attn / d_model, 4),
        "pre_norm": _norm_stats(pre_norm), "post_norm": _norm_stats(post_norm),
        "dead_heads": int(sum(1 for f in ov_fros if f < 1e-3)),
        "ov_fro_mean": round(float(np.mean(ov_fros)), 4),
        "ov_tr_norm_mean": round(float(np.mean(ov_trs)), 5),
        "ov_tr_norm_min": round(float(np.min(ov_trs)), 5),
        "ov_tr_norm_max": round(float(np.max(ov_trs)), 5),
        "ov_eig_bal_mean": round(float(np.mean(ov_bals)), 5),
        "ov_erank_mean": round(float(np.mean(ov_eranks)), 2),
        "n_copy_heads_gt005": int(sum(1 for x in ov_trs if x > 0.05)),
        "n_anticopy_heads_lt_m005": int(sum(1 for x in ov_trs if x < -0.05)),
        "ov_tr_norm_per_head": [round(x, 4) for x in ov_trs],
        "qk_fro_mean": round(float(np.mean(qk_fros)), 4),
        "qk_tr_norm_mean": round(float(np.mean(qk_trs)), 5),
        "qk_sym_frac_mean": round(float(np.mean(qk_syms)), 5),
        "qk_erank_mean": round(float(np.mean(qk_eranks)), 2),
        "gqa_group_o_subspace_rms_cos": round(float(np.mean(group_o_overlaps)), 5) if group_o_overlaps else 0.0,
        "gqa_groups_with_sign_split": int(sum(group_sign_splits)),
        "gqa_group_tr_std_mean": round(float(np.mean(group_tr_stds)), 5),
        "gate": gate_info, "base_enrichment": base_enr,
    }


def analyze_postnorm_swiglu_layer(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    pre_norm: np.ndarray | None = None,
    post_norm: np.ndarray | None = None,
    bases: Mapping[str, np.ndarray] | None = None,
    svd_rank: int = 64,
    seed: int = 7,
) -> dict[str, Any]:
    """Zero-data O(D) x P_neuron-invariant MRI of a Pre/Post-Norm SwiGLU FFN layer."""
    wg, wu, wd = np.asarray(w_gate, dtype=np.float64), np.asarray(w_up, dtype=np.float64), np.asarray(w_down, dtype=np.float64)
    d_ff, d_model = wg.shape
    if wu.shape != (d_ff, d_model) or wd.shape != (d_model, d_ff):
        raise ValueError(f"Expected SwiGLU shapes ({d_ff},{d_model}) and ({d_model},{d_ff}), got {wu.shape}, {wd.shape}")

    g_pre = np.ones((d_model,), dtype=np.float64) if pre_norm is None else np.asarray(pre_norm, dtype=np.float64).reshape(-1)
    g_post = np.ones((d_model,), dtype=np.float64) if post_norm is None else np.asarray(post_norm, dtype=np.float64).reshape(-1)
    wg_f, wu_f, wd_f = wg * g_pre[None, :], wu * g_pre[None, :], g_post[:, None] * wd

    ng, nu, nd = np.linalg.norm(wg_f, axis=1), np.linalg.norm(wu_f, axis=1), np.linalg.norm(wd_f, axis=0)
    gu_cos = np.sum(wg_f * wu_f, axis=1) / (ng * nu + 1e-12)
    du_cos = np.sum(wd_f.T * wu_f, axis=1) / (nd * nu + 1e-12)
    dg_cos = np.sum(wd_f.T * wg_f, axis=1) / (nd * ng + 1e-12)
    ratio_du, ratio_gu = nd / np.maximum(nu, 1e-12), ng / np.maximum(nu, 1e-12)

    sd = _top_svdvals(wd_f, min(svd_rank, d_model, d_ff), seed)
    wd_fro2 = float(np.sum(wd_f * wd_f))
    base_enr = (
        {
            name: {
                "gate_in": round(enrichment(wg_f, u, side="right"), 4),
                "up_in": round(enrichment(wu_f, u, side="right"), 4),
                "down_out": round(enrichment(wd_f, u, side="left"), 4),
            }
            for name, u in bases.items()
        }
        if bases
        else {}
    )
    return {
        "d_model": d_model, "d_ff": d_ff,
        "pre_norm": _norm_stats(pre_norm), "post_norm": _norm_stats(post_norm),
        "fro_gate": round(float(np.linalg.norm(wg_f)), 4),
        "fro_up": round(float(np.linalg.norm(wu_f)), 4),
        "fro_down": round(math.sqrt(max(wd_fro2, 0.0)), 4),
        "wd_erank_sub": round(_shannon_erank(sd), 2),
        "wd_top32_energy": round(float(np.sum(sd[:32] ** 2) / max(wd_fro2, 1e-30)), 5),
        "wd_wu_ratio_median": round(float(np.median(ratio_du)), 4),
        "wd_wu_ratio_p10_p90": [round(float(np.percentile(ratio_du, 10)), 4), round(float(np.percentile(ratio_du, 90)), 4)],
        "wg_wu_ratio_median": round(float(np.median(ratio_gu)), 4),
        "gate_up_cos_mean": round(float(np.mean(gu_cos)), 5),
        "gate_up_cos_pos_frac": round(float(np.mean(gu_cos > 0.0)), 5),
        "down_up_cos_mean": round(float(np.mean(du_cos)), 5),
        "down_gate_cos_mean": round(float(np.mean(dg_cos)), 5),
        "neuron_energy_gini": round(_gini(ng * nu * nd), 5),
        "base_enrichment": base_enr,
    }
