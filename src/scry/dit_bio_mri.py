# Depends on: __future__, math, typing, numpy.
# Provides: Pure-FP64 cross-modality attention geometry (`analyze_mha_symmetry_and_trace`, `qk_symmetry_fraction`, `depth_reuse_summary`, `analyze_cross_attn_coupling`, `audit_head_score_alignment`) for Diffusion Transformers, Protein/DNA foundation models, and LLMs.
"""Pure-FP64 cross-modality attention geometry (Diffusion Transformers, Protein/DNA, and LLMs)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def qk_symmetry_fraction(qh: np.ndarray, kh: np.ndarray) -> tuple[float, float, float]:
    """Exact O(hd^2 * d) `Q^T K` Frobenius norm, effective rank, and symmetry fraction `||(M+M^T)/2||_F^2 / ||M||_F^2`."""
    q64 = np.asarray(qh, dtype=np.float64)
    k64 = np.asarray(kh, dtype=np.float64)
    _, rq = np.linalg.qr(q64.T, mode="reduced")
    _, rk = np.linalg.qr(k64.T, mode="reduced")
    sv_qk = np.linalg.svd(rq @ rk.T, compute_uv=False)
    qk_e = max(float(np.sum(sv_qk ** 2)), 1e-30)
    qk_fro = math.sqrt(qk_e)
    p_qk = (sv_qk ** 2) / qk_e
    qk_erank = math.exp(-float(np.sum(p_qk * np.log(np.maximum(p_qk, 1e-30)))))
    qkt = q64 @ k64.T
    tr_m2 = float(np.sum(qkt * qkt.T))
    sym_frac = 0.5 * (1.0 + tr_m2 / qk_e)
    return qk_fro, qk_erank, float(np.clip(sym_frac, 0.0, 1.0))


def analyze_mha_symmetry_and_trace(
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    n_heads: int,
    head_dim: int,
    seed: int = 2026,
) -> tuple[dict[str, Any], list[dict[str, float]], np.ndarray, np.ndarray]:
    """Exact compact-QR OV copy/anti-copy trace, Q^T K symmetry & erank, 3D head locking, and lag-0 sketches."""
    d = wo.shape[0]
    q_h = np.asarray(wq, dtype=np.float64).reshape(n_heads, head_dim, d)
    k_h = np.asarray(wk, dtype=np.float64).reshape(n_heads, head_dim, d)
    v_h = np.asarray(wv, dtype=np.float64).reshape(n_heads, head_dim, d)
    o_h = np.asarray(wo, dtype=np.float64).reshape(d, n_heads, head_dim)
    rng = np.random.default_rng(seed)
    ga = rng.standard_normal((d, 24)) / math.sqrt(d)
    gb = rng.standard_normal((d, 24)) / math.sqrt(d)

    head_rows: list[dict[str, float]] = []
    ov_sk, qk_sk, o_head_mats = [], [], []
    for h in range(n_heads):
        qh, kh, vh, oh = q_h[h], k_h[h], v_h[h], o_h[:, h, :]
        _, ro = np.linalg.qr(oh, mode="reduced")
        _, rv = np.linalg.qr(vh.T, mode="reduced")
        sv_ov = np.linalg.svd(ro @ rv.T, compute_uv=False)
        ov_fro = float(math.sqrt(max(float(np.sum(sv_ov ** 2)), 0.0)))
        ov_nuc = max(float(np.sum(sv_ov)), 1e-12)
        ov_tr_norm = float(np.trace(vh @ oh) / ov_nuc)
        qk_fro, qk_erank, qk_sym = qk_symmetry_fraction(qh, kh)
        head_rows.append({
            "ov_fro": ov_fro, "ov_tr_norm": ov_tr_norm,
            "qk_fro": qk_fro, "qk_erank": qk_erank, "qk_sym_frac": qk_sym,
        })
        s_ov = ((ga.T @ oh) @ (vh @ gb)).reshape(-1)
        s_qk = ((qh @ ga).T @ (kh @ gb)).reshape(-1)
        ov_sk.append(s_ov / max(float(np.linalg.norm(s_ov)), 1e-12))
        qk_sk.append(s_qk / max(float(np.linalg.norm(s_qk)), 1e-12))
        o_head_mats.append(oh / max(float(np.linalg.norm(oh)), 1e-12))

    g_o = np.zeros((n_heads, n_heads), dtype=np.float64)
    for a in range(n_heads):
        for b in range(a, n_heads):
            v = float(np.sum((o_head_mats[a].T @ o_head_mats[b]) ** 2))
            g_o[a, b] = g_o[b, a] = v
    off = g_o[~np.eye(n_heads, dtype=bool)]
    # E[||O_a^T O_b||_F^2] = 1/d for independent Frobenius-normalized isotropic head matrices
    o_lock = float(np.mean(off) * max(d, 1)) if off.size else 0.0
    trs = [r["ov_tr_norm"] for r in head_rows]
    syms = [r["qk_sym_frac"] for r in head_rows]
    summary = {
        "ov_fro_mean": round(float(np.mean([r["ov_fro"] for r in head_rows])), 4),
        "ov_tr_norm_mean": round(float(np.mean(trs)), 5),
        "ov_tr_norm_min": round(float(np.min(trs)), 4),
        "ov_tr_norm_max": round(float(np.max(trs)), 4),
        "n_copy_gt005": sum(1 for x in trs if x > 0.05),
        "n_anti_lt_m005": sum(1 for x in trs if x < -0.05),
        "qk_sym_mean": round(float(np.mean(syms)), 5),
        "qk_sym_max": round(float(np.max(syms)), 4),
        "qk_erank_mean": round(float(np.mean([r["qk_erank"] for r in head_rows])), 2),
        "o_cross_head_lock_over_rand": round(o_lock, 3),
    }
    return summary, head_rows, np.stack(ov_sk, axis=0), np.stack(qk_sk, axis=0)


def analyze_cross_attn_coupling(
    wo_cross: np.ndarray, wq_self: np.ndarray, wk_self: np.ndarray, wv_self: np.ndarray, wo_self: np.ndarray, rank: int = 32
) -> dict[str, Any]:
    """Measure DiT text cross-attention (`attn2`) strength and write enrichment into self-attention `Q/K/V`."""
    wo2 = np.asarray(wo_cross, dtype=np.float64)
    wo1 = np.asarray(wo_self, dtype=np.float64)
    d = wo2.shape[0]
    u2, _, _ = np.linalg.svd(wo2, full_matrices=False)
    r = min(rank, u2.shape[1])
    u2_r = u2[:, :r]
    def _enr(w: np.ndarray) -> float:
        w64 = np.asarray(w, dtype=np.float64)
        return float((d / max(r, 1)) * (np.sum((w64 @ u2_r) ** 2) / max(np.sum(w64 * w64), 1e-30)))
    return {
        "attn2_over_attn1_fro": round(float(np.linalg.norm(wo2) / max(float(np.linalg.norm(wo1)), 1e-12)), 4),
        "attn2_to_attn1_QKV_enr": [round(_enr(wq_self), 3), round(_enr(wk_self), 3), round(_enr(wv_self), 3)],
    }


def depth_reuse_summary(ov_sks: list[np.ndarray], qk_sks: list[np.ndarray]) -> dict[str, Any]:
    """Cross-layer lag-0 OV and QK cosine reuse across all layer pairs."""
    n = len(ov_sks)
    max_ov, max_qk, best_pair, adj_ov = 0.0, 0.0, [-1, -1], []
    for i in range(n):
        for j in range(i + 1, n):
            mo = float(np.mean(np.max(np.abs(ov_sks[i] @ ov_sks[j].T), axis=1)))
            mq = float(np.mean(np.max(np.abs(qk_sks[i] @ qk_sks[j].T), axis=1)))
            if j == i + 1:
                adj_ov.append(mo)
            if mo > max_ov:
                max_ov, best_pair = mo, [i, j]
            if mq > max_qk:
                max_qk = mq
    return {
        "max_layer_pair_ov_cos": round(max_ov, 4),
        "best_ov_pair": best_pair,
        "max_layer_pair_qk_cos": round(max_qk, 4),
        "mean_adjacent_ov_cos": round(float(np.mean(adj_ov)), 4) if adj_ov else 0.0,
    }


def audit_head_score_alignment(head_rows: list[dict[str, float]], target_weights: np.ndarray) -> dict[str, Any]:
    """Spearman rho and AUROC correlating static per-head geometry against external head weights (e.g. ESM-2 contacts)."""
    cw = np.asarray(target_weights, dtype=np.float64).reshape(-1)
    if cw.size != len(head_rows) or float(np.std(cw)) <= 1e-12:
        return {}
    def _spear(x: np.ndarray, y: np.ndarray) -> float:
        rx, ry = np.argsort(np.argsort(x)).astype(np.float64), np.argsort(np.argsort(y)).astype(np.float64)
        return float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 1e-12 and np.std(ry) > 1e-12 else 0.0
    def _auroc(y_bin: np.ndarray, sc: np.ndarray) -> float:
        pos, neg = sc[y_bin > 0], sc[y_bin <= 0]
        if pos.size == 0 or neg.size == 0:
            return 0.5
        diff = pos[:, None] - neg[None, :]
        return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))
    is_top10 = (cw >= float(np.percentile(cw, 90))).astype(np.int32)
    is_strong = (cw >= 0.25 * float(np.max(cw))).astype(np.int32)
    out: dict[str, Any] = {}
    for feat in ("qk_sym_frac", "qk_fro", "qk_erank", "ov_fro", "ov_tr_norm"):
        if feat in head_rows[0]:
            vals = np.asarray([h[feat] for h in head_rows], dtype=np.float64)
            out[feat] = {
                "spearman_vs_target": round(_spear(vals, cw), 4),
                "auroc_top10pct": round(_auroc(is_top10, vals), 4),
                "auroc_strong": round(_auroc(is_strong, vals), 4),
            }
    return out
