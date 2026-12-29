# Depends on: __future__, math, typing, numpy, scry.{forensics_math,vision_bus}.
# Provides: Pure-FP64 zero-data MTP head geometry (`analyze_fc_dual_bus`, `analyze_gated_attn_block`, `compare_attn_blocks_lag0`, `analyze_swiglu_mlp`, `analyze_transplant_drift`, `sinkhorn_4x4`, `analyze_mhc_base_24`, `analyze_s4_mhc_equivariance`, `analyze_vocab_gram_alignment`).
"""Pure-FP64 zero-data scry geometric invariants for Multi-Token Prediction (MTP) heads."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .forensics_math import compute_token_gram_cka as analyze_vocab_gram_alignment
from .vision_bus import enrichment, principal_angles, randomized_svd, top_basis


def _norm_gain(w: np.ndarray, zero_centered: bool | None = None) -> tuple[np.ndarray, str]:
    w64 = np.asarray(w, dtype=np.float64).reshape(-1)
    if zero_centered is True or (zero_centered is None and abs(float(np.mean(w64))) < 0.45):
        return 1.0 + w64, "zero_centered_1+w"
    return w64, "unit_centered_w"


def _gini(vals: np.ndarray) -> float:
    v = np.sort(np.abs(np.asarray(vals, dtype=np.float64).reshape(-1)))
    tot = float(np.sum(v))
    if v.size == 0 or tot <= 1e-30:
        return 0.0
    idx = np.arange(1, v.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v)) / (v.size * tot) - (v.size + 1.0) / v.size)


def spectrum_summary(mat: np.ndarray, rank: int = 128, seed: int = 7) -> dict[str, Any]:
    """Frobenius norm, effective rank, top-64 energy, and Marchenko-Pastur spike count."""
    a = np.asarray(mat, dtype=np.float64)
    m, n = a.shape
    e_tot = float(np.sum(a * a))
    _, s, _ = randomized_svd(a, rank=rank, n_iter=2, seed=seed)
    s2 = s ** 2
    s2_sum = max(float(np.sum(s2)), 1e-30)
    p = s2 / s2_sum
    erank = math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30)))))
    rem_rank = max(1, min(m, n) - len(s))
    sigma2 = ((e_tot - s2_sum) / (rem_rank * max(m, n))) if (rem_rank > 4 and e_tot > s2_sum) else (float(np.median(s2)) / max(m, n) if s2.size else 0.0)
    mp_edge = math.sqrt(max(sigma2, 0.0)) * (math.sqrt(m) + math.sqrt(n))
    spikes = int(np.sum(s > 1.3 * mp_edge)) if mp_edge > 0 else 0
    return {
        "shape": [int(m), int(n)], "fro": round(math.sqrt(max(e_tot, 0.0)), 4),
        "smax": round(float(s[0]), 4) if s.size else 0.0,
        "top64_energy": round(float(np.sum(s2[:64]) / max(e_tot, 1e-30)), 5),
        "erank_128": round(erank, 2), "mp_edge": round(mp_edge, 4), "mp_spikes_gt13": spikes,
    }


def analyze_fc_dual_bus(
    w_fc: np.ndarray, norm_emb: np.ndarray, norm_hid: np.ndarray, bases: dict[str, np.ndarray], zero_centered: bool = True
) -> dict[str, Any]:
    """Dissect MTP `fc = [W_emb | W_hid]` (`[D, 2D]`) with exact pre-FC norms folded in."""
    w = np.asarray(w_fc, dtype=np.float64)
    d = w.shape[0]
    if w.shape != (d, 2 * d):
        raise ValueError(f"Expected (D, 2D), got {w.shape}")
    g_emb, emb_mode = _norm_gain(norm_emb, zero_centered=zero_centered)
    g_hid, hid_mode = _norm_gain(norm_hid, zero_centered=zero_centered)
    w_left_raw, w_right_raw = w[:, :d], w[:, d:]
    w_emb_f, w_hid_f = w_left_raw * g_emb[None, :], w_right_raw * g_hid[None, :]
    e_emb, e_hid = float(np.sum(w_emb_f * w_emb_f)), float(np.sum(w_hid_f * w_hid_f))
    e_raw_l, e_raw_r = float(np.sum(w_left_raw * w_left_raw)), float(np.sum(w_right_raw * w_right_raw))

    u_emb_out, u_hid_out = top_basis(w_emb_f, 64, "left"), top_basis(w_hid_f, 64, "left")
    u_emb_in, u_hid_in = top_basis(w_emb_f, 64, "right"), top_basis(w_hid_f, 64, "right")
    n_cos = float(np.dot(g_emb, g_hid) / (np.linalg.norm(g_emb) * np.linalg.norm(g_hid) + 1e-12))
    n_corr = float(np.corrcoef(g_emb, g_hid)[0, 1]) if np.std(g_emb) > 1e-12 and np.std(g_hid) > 1e-12 else 0.0
    return {
        "d_model": int(d), "norm_modes": {"emb": emb_mode, "hid": hid_mode},
        "norm_stats": {
            "emb_gain_mean": round(float(np.mean(g_emb)), 4), "emb_gain_std": round(float(np.std(g_emb)), 4),
            "hid_gain_mean": round(float(np.mean(g_hid)), 4), "hid_gain_std": round(float(np.std(g_hid)), 4),
            "emb_hid_gain_cos": round(n_cos, 5), "emb_hid_gain_pearson": round(n_corr, 5),
        },
        "raw_energy_split": {"left_frac": round(e_raw_l / max(e_raw_l + e_raw_r, 1e-30), 5), "right_frac": round(e_raw_r / max(e_raw_l + e_raw_r, 1e-30), 5)},
        "folded_energy_split": {
            "emb_frac": round(e_emb / max(e_emb + e_hid, 1e-30), 5),
            "hid_frac": round(e_hid / max(e_emb + e_hid, 1e-30), 5),
            "hid_to_emb_ratio": round(e_hid / max(e_emb, 1e-30), 4),
        },
        "W_emb_folded_spec": spectrum_summary(w_emb_f), "W_hid_folded_spec": spectrum_summary(w_hid_f),
        "out_subspace_emb_vs_hid": principal_angles(u_emb_out, u_hid_out),
        "in_subspace_emb_vs_hid": principal_angles(u_emb_in, u_hid_in),
        "W_emb_in_enrichment": {k: round(enrichment(w_emb_f, u, "right"), 4) for k, u in bases.items()},
        "W_hid_in_enrichment": {k: round(enrichment(w_hid_f, u, "right"), 4) for k, u in bases.items()},
        "output_on_WU": ({"W_emb_out_on_WU": round(enrichment(w_emb_f, bases["W_U"], "left"), 4), "W_hid_out_on_WU": round(enrichment(w_hid_f, bases["W_U"], "left"), 4)} if "W_U" in bases else {}),
        "_bases": {"u_emb_out": u_emb_out, "u_hid_out": u_hid_out, "u_hid_in": u_hid_in},
    }


def analyze_gated_attn_block(
    wq: np.ndarray, wk: np.ndarray, wv: np.ndarray, wo: np.ndarray,
    q_norm: np.ndarray | None, k_norm: np.ndarray | None, input_norm: np.ndarray | None,
    head_dim: int, bases: dict[str, np.ndarray], zero_centered: bool = True,
) -> dict[str, Any]:
    """Compact-QR 3D gated attention anatomy (`OV` copy/anti-copy signs, `W_U`, and `fc` bus coupling)."""
    wo64, wk64, wv64 = np.asarray(wo, dtype=np.float64), np.asarray(wk, dtype=np.float64), np.asarray(wv, dtype=np.float64)
    d_model, o_in = wo64.shape
    n_heads, n_kv = o_in // head_dim, wk64.shape[0] // head_dim
    rep = n_heads // n_kv
    g_in = _norm_gain(input_norm, zero_centered)[0] if input_norm is not None else np.ones(d_model)
    gq = _norm_gain(q_norm, zero_centered)[0] if q_norm is not None else np.ones(head_dim)
    gk = _norm_gain(k_norm, zero_centered)[0] if k_norm is not None else np.ones(head_dim)

    wq64 = np.asarray(wq, dtype=np.float64)
    if wq64.shape[0] == 2 * n_heads * head_dim:
        rs = wq64.reshape(n_heads, 2, head_dim, d_model)
        q_query, q_gate = rs[:, 0], rs[:, 1]
    else:
        q_query, q_gate = wq64.reshape(n_heads, head_dim, d_model), None
    k_heads, v_heads, o_heads = wk64.reshape(n_kv, head_dim, d_model), wv64.reshape(n_kv, head_dim, d_model), wo64.reshape(d_model, n_heads, head_dim)

    ov_fros, ov_trs, ov_bals, ovs_cache, qks_cache = [], [], [], [], []
    for h in range(n_heads):
        kv = h // rep
        qh, kh, vh, oh = (gq[:, None] * q_query[h]) * g_in[None, :], (gk[:, None] * k_heads[kv]) * g_in[None, :], v_heads[kv] * g_in[None, :], o_heads[:, h, :]
        m_vo = vh @ oh
        _, ro = np.linalg.qr(oh, mode="reduced")
        _, rv = np.linalg.qr(vh.T, mode="reduced")
        sv_ov = np.linalg.svd(ro @ rv.T, compute_uv=False)
        ov_fros.append(float(math.sqrt(max(float(np.sum(sv_ov ** 2)), 0.0))))
        ov_trs.append(float(np.trace(m_vo) / max(float(np.sum(sv_ov)), 1e-12)))
        re = np.real(np.linalg.eigvals(m_vo))
        pm, nm = float(np.sum(np.maximum(re, 0.0))), float(np.sum(np.maximum(-re, 0.0)))
        ov_bals.append((pm - nm) / max(pm + nm, 1e-12))
        ovs_cache.append((oh, vh))
        qks_cache.append((qh, kh))

    q_all, k_all, v_all = q_query.reshape(n_heads * head_dim, d_model) * g_in[None, :], wk64 * g_in[None, :], wv64 * g_in[None, :]
    bus_enr = {
        b: {"Q": round(enrichment(q_all, u, "right"), 4), "K": round(enrichment(k_all, u, "right"), 4),
            "V": round(enrichment(v_all, u, "right"), 4), "O_out": round(enrichment(wo64, u, "left"), 4)}
        for b, u in bases.items()
    }
    return {
        "n_heads": n_heads, "n_kv": n_kv, "head_dim": head_dim, "gated_q": q_gate is not None,
        "dead_heads": sum(1 for f in ov_fros if f < 1e-3),
        "ov_fro_mean": round(float(np.mean(ov_fros)), 4),
        "ov_tr_norm_mean": round(float(np.mean(ov_trs)), 5),
        "ov_tr_norm_per_head": [round(x, 4) for x in ov_trs],
        "ov_eig_bal_mean": round(float(np.mean(ov_bals)), 5),
        "n_copy_heads_gt005": sum(1 for x in ov_trs if x > 0.05),
        "n_anticopy_heads_lt_m005": sum(1 for x in ov_trs if x < -0.05),
        "bus_enrichment": bus_enr, "_cache": {"ovs": ovs_cache, "qks": qks_cache},
    }


def analyze_transplant_drift(
    w_hid_folded: np.ndarray, base_mats: dict[str, np.ndarray], donor_mats: dict[str, np.ndarray],
    base_norm: np.ndarray, donor_norm: np.ndarray, zero_centered: bool = True,
) -> dict[str, Any]:
    """Measure donor drift projected inside stock MTP `W_hid` top-64 & top-256 reading subspaces."""
    _, _, vt = randomized_svd(w_hid_folded, rank=256, n_iter=2, seed=7)
    u64, u256 = vt[: min(64, vt.shape[0]), :].T, vt[: min(256, vt.shape[0]), :].T
    d = u64.shape[0]
    per_mat: dict[str, Any] = {}
    for k, wb in base_mats.items():
        if k not in donor_mats:
            continue
        wb64, dw = np.asarray(wb, dtype=np.float64), np.asarray(donor_mats[k], dtype=np.float64) - np.asarray(wb, dtype=np.float64)
        per_mat[k] = {
            "rel_bulk_pct": round(float(np.linalg.norm(dw) / max(float(np.linalg.norm(wb64)), 1e-12)) * 100.0, 4),
            "rel_in_mtp64_pct": round(float(np.linalg.norm(u64.T @ dw) / max(float(np.linalg.norm(u64.T @ wb64)), 1e-12)) * 100.0, 4),
            "drift_enrichment_mtp64": round(float((d / max(u64.shape[1], 1)) * (float(np.sum((u64.T @ dw) ** 2)) / max(float(np.sum(dw * dw)), 1e-30))), 4),
            "rel_in_mtp256_pct": round(float(np.linalg.norm(u256.T @ dw) / max(float(np.linalg.norm(u256.T @ wb64)), 1e-12)) * 100.0, 4),
        }
    gb, gd = _norm_gain(base_norm, zero_centered)[0], _norm_gain(donor_norm, zero_centered)[0]
    return {
        "final_norm_rel_pct": round(float(np.linalg.norm(gd - gb) / max(float(np.linalg.norm(gb)), 1e-12)) * 100.0, 4),
        "final_norm_cos": round(float(np.dot(gb, gd) / (np.linalg.norm(gb) * np.linalg.norm(gd) + 1e-12)), 6),
        "per_matrix": per_mat,
    }


def sinkhorn_4x4(logits: np.ndarray, n_iters: int = 20) -> np.ndarray:
    """Doubly-stochastic Sinkhorn-Knopp projection of 4x4 mHC logits."""
    z = np.asarray(logits, dtype=np.float64).reshape(4, 4)
    m = np.exp(z - np.max(z))
    for _ in range(n_iters):
        m /= np.maximum(np.sum(m, axis=1, keepdims=True), 1e-30)
        m /= np.maximum(np.sum(m, axis=0, keepdims=True), 1e-30)
    return m


def analyze_s4_mhc_equivariance(h_mat: np.ndarray) -> dict[str, float]:
    """Exact S_4 equivariance and trivial/rotating irrep decomposition of a 4x4 mHC bus matrix."""
    h = np.asarray(h_mat, dtype=np.float64).reshape(4, 4)
    diag_mean, off_mean = float(np.mean(np.diag(h))), float(np.mean(h[~np.eye(4, dtype=bool)]))
    h_eq = np.full((4, 4), off_mean, dtype=np.float64)
    np.fill_diagonal(h_eq, diag_mean)
    tot = max(float(np.sum(h * h)), 1e-30)
    v0 = np.full((4, 1), 0.5, dtype=np.float64)
    p_triv = v0 @ v0.T
    p_rot = np.eye(4) - p_triv
    e_triv = float(np.sum((p_triv @ h @ p_triv) ** 2) / tot)
    e_rot = float(np.sum((p_rot @ h @ p_rot) ** 2) / tot)
    return {
        "s4_equivariance_frac": round(float(np.sum(h_eq * h_eq) / tot), 6),
        "trivial_irrep_frac": round(e_triv, 6), "rotating_irrep_frac": round(e_rot, 6),
        "cross_irrep_leak_frac": round(max(1.0 - e_triv - e_rot, 0.0), 6),
        "diag_mean": round(diag_mean, 5), "off_diag_mean": round(off_mean, 5),
    }


def analyze_mhc_base_24(vec24: np.ndarray) -> dict[str, Any]:
    """Decode 24-element mHC base (`pre[4], post[4], H_res[16]`) and run Sinkhorn + S_4 equivariance."""
    v = np.asarray(vec24, dtype=np.float64).reshape(-1)
    if v.size != 24:
        raise ValueError(f"Expected 24 elements, got {v.size}")
    c_tail, c_head = v[8:24].reshape(4, 4), v[:16].reshape(4, 4)
    def _gap(a: np.ndarray) -> float:
        return float(np.mean(np.diag(a)) - np.mean(a[~np.eye(4, dtype=bool)]))
    if _gap(c_tail) >= _gap(c_head):
        h_raw, layout, pre, post = c_tail, "pre4_post4_h16", v[:4], v[4:8]
    else:
        h_raw, layout, pre, post = c_head, "h16_pre4_post4", v[16:20], v[20:24]
    h_ds = sinkhorn_4x4(h_raw)
    rep = analyze_s4_mhc_equivariance(h_ds)
    rep.update({"layout": layout, "pre4": [round(float(x), 4) for x in pre], "post4": [round(float(x), 4) for x in post], "h_res_sinkhorn_diag": [round(float(x), 4) for x in np.diag(h_ds)]})
    return rep
