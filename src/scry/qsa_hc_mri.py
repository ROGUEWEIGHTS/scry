# Depends on: __future__, math, typing, numpy, scry.vision_bus.
# Provides: Pure-FP64 zero-data geometry for QSA sparse block indexers, 4-bus GatedResidual hyper-connections, L01 PLE N-gram bus tables, and embedding hypersphere audits (`analyze_qsa_sparse_indexer`, `analyze_gated_hc_bus`, `analyze_ple_static_bus`, `analyze_embedding_sphere`).
"""Pure-FP64 zero-data scry MRI for QSA sparse indexers, GatedResidual multi-bus HC, and PLE tables."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .vision_bus import enrichment, principal_angles, randomized_svd, top_basis


def _norm_gain(w: np.ndarray | None, dim: int, zero_centered: bool = True) -> np.ndarray:
    if w is None:
        return np.ones((dim,), dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64).reshape(-1)
    return (1.0 + w64) if zero_centered else w64


def _shannon_erank(sv: np.ndarray) -> float:
    s2 = np.asarray(sv, dtype=np.float64) ** 2
    tot = float(np.sum(s2))
    if tot <= 1e-30:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-30]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _bilinear_sym_and_erank(q_mat: np.ndarray, k_mat: np.ndarray) -> tuple[float, float, float]:
    """Compact-QR symmetry fraction, effective rank, and Frobenius norm of M = Q^T K."""
    q64 = np.asarray(q_mat, dtype=np.float64)  # [r_h, D]
    k64 = np.asarray(k_mat, dtype=np.float64)  # [r_h, D]
    # Exact Frobenius & symmetry of M = Q^T K without forming D x D!
    qq = q64 @ q64.T
    kk = k64 @ k64.T
    qk = q64 @ k64.T
    fro2 = float(np.sum(qq * kk))
    tr_mt_m_t = float(np.sum(qk * qk.T))  # tr(M^2) = tr(Q^T K Q^T K) = tr((K Q^T)(K Q^T))
    sym_frac = 0.5 * (1.0 + tr_mt_m_t / max(fro2, 1e-30))
    sym_frac = float(np.clip(sym_frac, 0.0, 1.0))
    _, rq = np.linalg.qr(q64.T, mode="reduced")
    _, rk = np.linalg.qr(k64.T, mode="reduced")
    sv = np.linalg.svd(rq @ rk.T, compute_uv=False)
    return sym_frac, _shannon_erank(sv), float(math.sqrt(max(fro2, 0.0)))


def analyze_qsa_sparse_indexer(
    index_qk_proj: np.ndarray,
    q_ln: np.ndarray | None,
    k_ln: np.ndarray | None,
    wq_full: np.ndarray | None,
    wk_full: np.ndarray | None,
    wv_full: np.ndarray | None,
    head_dim_full: int,
    bases: Mapping[str, np.ndarray],
    *,
    n_idx_heads: int = 4,
    n_idx_kv: int = 1,
    idx_head_dim: int = 128,
    zero_centered: bool = True,
) -> dict[str, Any]:
    """Zero-data MRI of a QSA compressed-block sparse indexer vs full attention Q/K/V and residual bases."""
    w = np.asarray(index_qk_proj, dtype=np.float64)
    expected_rows = (n_idx_heads + n_idx_kv) * idx_head_dim
    if w.ndim != 2 or w.shape[0] != expected_rows:
        raise ValueError(f"Expected index_qk_proj rows={expected_rows}, got {w.shape}")
    d_model = int(w.shape[1])
    gq = _norm_gain(q_ln, idx_head_dim, zero_centered=zero_centered)
    gk = _norm_gain(k_ln, idx_head_dim, zero_centered=zero_centered)
    q_raw = w[: n_idx_heads * idx_head_dim].reshape(n_idx_heads, idx_head_dim, d_model)
    k_raw = w[n_idx_heads * idx_head_dim :].reshape(n_idx_kv, idx_head_dim, d_model)
    q_fold = q_raw * gq[None, :, None]
    k_fold = k_raw * gk[None, :, None]

    syms, eranks, fros = [], [], []
    for h in range(n_idx_heads):
        kv = h % n_idx_kv
        sf, er, fr = _bilinear_sym_and_erank(q_fold[h], k_fold[kv])
        syms.append(round(sf, 5))
        eranks.append(round(er, 2))
        fros.append(round(fr, 4))

    q_flat = q_fold.reshape(n_idx_heads * idx_head_dim, d_model)
    k_flat = k_fold.reshape(n_idx_kv * idx_head_dim, d_model)
    rank_cmp = min(64, idx_head_dim, d_model)
    u_q_idx = top_basis(q_flat, rank=rank_cmp, side="right")
    u_k_idx = top_basis(k_flat, rank=rank_cmp, side="right")

    full_align: dict[str, Any] = {}
    if wq_full is not None and wk_full is not None and wv_full is not None and head_dim_full > 0:
        wqf = np.asarray(wq_full, dtype=np.float64)
        wkf = np.asarray(wk_full, dtype=np.float64)
        wvf = np.asarray(wv_full, dtype=np.float64)
        # De-interleave Q+gate if 2x rows
        if wqf.shape[0] >= 2 * head_dim_full and wqf.shape[0] % (2 * head_dim_full) == 0:
            nh_est = wqf.shape[0] // (2 * head_dim_full)
            q_only = wqf.reshape(nh_est, 2, head_dim_full, d_model)[:, 0].reshape(nh_est * head_dim_full, d_model)
            g_only = wqf.reshape(nh_est, 2, head_dim_full, d_model)[:, 1].reshape(nh_est * head_dim_full, d_model)
        else:
            q_only, g_only = wqf, None
        r_full = min(64, wkf.shape[0], d_model)
        u_qf = top_basis(q_only, rank=r_full, side="right")
        u_kf = top_basis(wkf, rank=r_full, side="right")
        u_vf = top_basis(wvf, rank=r_full, side="right")
        full_align = {
            "idxQ_vs_fullQ": principal_angles(u_q_idx, u_qf),
            "idxK_vs_fullK": principal_angles(u_k_idx, u_kf),
            "idxK_vs_fullV": principal_angles(u_k_idx, u_vf),
            "idxQ_vs_idxK": principal_angles(u_q_idx, u_k_idx),
            "idxQ_on_fullQ_enr": round(enrichment(q_flat, u_qf, side="right"), 4),
            "idxK_on_fullK_enr": round(enrichment(k_flat, u_kf, side="right"), 4),
            "idxK_on_fullV_enr": round(enrichment(k_flat, u_vf, side="right"), 4),
        }
        if g_only is not None:
            u_gf = top_basis(g_only, rank=r_full, side="right")
            full_align["idxQ_on_fullGate_enr"] = round(enrichment(q_flat, u_gf, side="right"), 4)

    base_enr = {
        name: {
            "idxQ": round(enrichment(q_flat, u, side="right"), 4),
            "idxK": round(enrichment(k_flat, u, side="right"), 4),
        }
        for name, u in bases.items()
    }
    return {
        "n_idx_heads": int(n_idx_heads),
        "n_idx_kv": int(n_idx_kv),
        "idx_head_dim": int(idx_head_dim),
        "q_ln_mean": round(float(np.mean(gq)), 4),
        "k_ln_mean": round(float(np.mean(gk)), 4),
        "head_qk_sym_frac": syms,
        "mean_qk_sym_frac": round(float(np.mean(syms)), 5),
        "head_qk_erank": eranks,
        "mean_qk_erank": round(float(np.mean(eranks)), 2),
        "head_qk_fro": fros,
        "q_fro": round(float(np.linalg.norm(q_flat)), 4),
        "k_fro": round(float(np.linalg.norm(k_flat)), 4),
        "full_attn_alignment": full_align,
        "base_enrichment": base_enr,
    }


def analyze_gated_hc_bus(
    hc_norm: np.ndarray,
    mix_down: np.ndarray,
    mix_up: np.ndarray,
    block_inject: np.ndarray | None,
    bases: Mapping[str, np.ndarray],
    *,
    hc_count: int = 4,
    zero_centered: bool = True,
) -> dict[str, Any]:
    """Zero-data static bus-coupling & per-bus enrichment audit of a GatedResidual hyper-connection."""
    g_all = _norm_gain(hc_norm, int(np.asarray(hc_norm).size), zero_centered=zero_centered)
    if g_all.size % hc_count != 0:
        raise ValueError(f"hc_norm size {g_all.size} not divisible by hc_count={hc_count}")
    d = g_all.size // hc_count
    g = g_all.reshape(hc_count, d)

    wd = np.asarray(mix_down, dtype=np.float64).reshape(-1, hc_count, d)  # [r, B, D]
    wu = np.asarray(mix_up, dtype=np.float64).reshape(hc_count, d, -1)    # [B, D, r]
    wd_f = wd * g[None, :, :]

    g_rms = [float(math.sqrt(float(np.mean(g[b] ** 2)))) for b in range(hc_count)]
    g_mean = [float(np.mean(g[b])) for b in range(hc_count)]
    down_e = [float(np.sum(wd_f[:, b, :] ** 2)) for b in range(hc_count)]
    up_e = [float(np.sum(wu[b] ** 2)) for b in range(hc_count)]
    down_tot = max(sum(down_e), 1e-30)
    up_tot = max(sum(up_e), 1e-30)

    # Folded 4x4 mix-gate coupling: M[k_out, j_in] = ||W_up[k_out] @ (W_down[:, j_in] * g[j_in])||_F
    mix_4x4 = np.zeros((hc_count, hc_count), dtype=np.float64)
    for k_out in range(hc_count):
        gram_u = wu[k_out].T @ wu[k_out]  # [r, r]
        for j_in in range(hc_count):
            gram_d = wd_f[:, j_in, :] @ wd_f[:, j_in, :].T  # [r, r]
            mix_4x4[k_out, j_in] = math.sqrt(max(float(np.sum(gram_u * gram_d)), 0.0))

    inj_report: dict[str, Any] | None = None
    if block_inject is not None:
        bi = np.asarray(block_inject, dtype=np.float64).reshape(hc_count, hc_count, d)
        bi_f = bi * g[None, :, :]
        inj_4x4 = np.sqrt(np.sum(bi_f * bi_f, axis=-1))  # [out_bus, in_bus]
        row_e = np.sum(inj_4x4 ** 2, axis=1)
        col_e = np.sum(inj_4x4 ** 2, axis=0)
        inj_tot = max(float(np.sum(row_e)), 1e-30)
        inj_report = {
            "out_bus_energy_frac": [round(float(x / inj_tot), 5) for x in row_e],
            "in_bus_energy_frac": [round(float(x / inj_tot), 5) for x in col_e],
            "fro_4x4": [[round(float(v), 4) for v in row] for row in inj_4x4],
        }

    base_by_bus: dict[str, list[float]] = {}
    for name, u in bases.items():
        base_by_bus[name] = [round(enrichment(wd_f[:, b, :], u, side="right"), 4) for b in range(hc_count)]

    return {
        "hc_count": int(hc_count),
        "d_model": int(d),
        "hc_norm_rms": [round(x, 4) for x in g_rms],
        "hc_norm_mean": [round(x, 4) for x in g_mean],
        "mix_down_energy_frac": [round(x / down_tot, 5) for x in down_e],
        "mix_up_energy_frac": [round(x / up_tot, 5) for x in up_e],
        "mix_gate_fro_4x4": [[round(float(v), 4) for v in row] for row in mix_4x4],
        "block_inject": inj_report,
        "mix_down_base_enr_by_bus": base_by_bus,
    }


def analyze_ple_static_bus(
    key_proj: np.ndarray,
    value_proj: np.ndarray,
    norm_query: np.ndarray | None,
    norm_key: np.ndarray | None,
    conv1d: np.ndarray | None,
    norm_conv: np.ndarray | None,
    bases: Mapping[str, np.ndarray],
    *,
    hc_count: int = 4,
    zero_centered: bool = True,
) -> dict[str, Any]:
    """Zero-data static bus-dominance & spectral MRI of a Qwen4 L01 PLE N-gram projection block."""
    wk = np.asarray(key_proj, dtype=np.float64)
    wv = np.asarray(value_proj, dtype=np.float64)
    d = int(wv.shape[0])
    if wk.shape != (hc_count * d, d):
        raise ValueError(f"Expected key_proj shape {(hc_count * d, d)}, got {wk.shape}")

    gq = _norm_gain(norm_query, hc_count * d, zero_centered=zero_centered).reshape(hc_count, d)
    gk = _norm_gain(norm_key, hc_count * d, zero_centered=zero_centered).reshape(hc_count, d)
    gc = _norm_gain(norm_conv, hc_count * d, zero_centered=zero_centered).reshape(hc_count, d)
    wk_b = wk.reshape(hc_count, d, d)
    wk_bf = wk_b * gk[:, :, None]

    key_e = [float(np.sum(wk_b[b] ** 2)) for b in range(hc_count)]
    key_fe = [float(np.sum(wk_bf[b] ** 2)) for b in range(hc_count)]
    gq_e = [float(np.sum(gq[b] ** 2)) for b in range(hc_count)]
    gk_e = [float(np.sum(gk[b] ** 2)) for b in range(hc_count)]
    gc_e = [float(np.sum(gc[b] ** 2)) for b in range(hc_count)]

    conv_rep: dict[str, Any] | None = None
    if conv1d is not None:
        c64 = np.asarray(conv1d, dtype=np.float64).reshape(hc_count, d, -1)
        ce = [float(np.sum(c64[b] ** 2)) for b in range(hc_count)]
        tap_e = np.sum(c64 * c64, axis=(0, 1))
        conv_rep = {
            "bus_energy_frac": [round(x / max(sum(ce), 1e-30), 5) for x in ce],
            "bus_fro": [round(math.sqrt(x), 4) for x in ce],
            "tap_energy_frac": [round(float(x / max(float(np.sum(tap_e)), 1e-30)), 5) for x in tap_e],
        }

    _, sv_v, _ = randomized_svd(wv, rank=min(128, d), n_iter=2)
    v_tot = max(float(np.sum(wv * wv)), 1e-30)
    per_bus_bases = {
        name: [round(enrichment(wk_bf[b], u, side="right"), 4) for b in range(hc_count)]
        for name, u in bases.items()
    }
    return {
        "hc_count": int(hc_count),
        "d_model": int(d),
        "key_proj_raw_bus_frac": [round(x / max(sum(key_e), 1e-30), 5) for x in key_e],
        "key_proj_folded_bus_frac": [round(x / max(sum(key_fe), 1e-30), 5) for x in key_fe],
        "norm_query_bus_frac": [round(x / max(sum(gq_e), 1e-30), 5) for x in gq_e],
        "norm_key_bus_frac": [round(x / max(sum(gk_e), 1e-30), 5) for x in gk_e],
        "norm_conv_bus_frac": [round(x / max(sum(gc_e), 1e-30), 5) for x in gc_e],
        "norm_query_rms": [round(math.sqrt(x / d), 4) for x in gq_e],
        "norm_key_rms": [round(math.sqrt(x / d), 4) for x in gk_e],
        "norm_conv_rms": [round(math.sqrt(x / d), 4) for x in gc_e],
        "conv1d": conv_rep,
        "value_proj": {
            "fro": round(math.sqrt(v_tot), 4),
            "erank_128": round(_shannon_erank(sv_v), 2),
            "top64_energy": round(float(np.sum(sv_v[:64] ** 2) / v_tot), 5),
            "out_base_enr": {name: round(enrichment(wv, u, side="left"), 4) for name, u in bases.items()},
            "in_base_enr": {name: round(enrichment(wv, u, side="right"), 4) for name, u in bases.items()},
        },
        "key_proj_in_base_enr_by_bus": per_bus_bases,
    }


def analyze_embedding_sphere(
    mat: np.ndarray,
    *,
    sample_rows: int = 16384,
    seed: int = 7,
) -> dict[str, Any]:
    """Audit hypersphere geometry (radius, radial variance, anisotropy, effective rank) of W_E / W_U."""
    w = np.asarray(mat, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0:
        raise ValueError(f"Expected 2D embedding matrix, got {w.shape}")
    v, d = w.shape
    norms = np.linalg.norm(w, axis=1)
    r_mean = float(np.mean(norms))
    r_std = float(np.std(norms))
    r_cv = r_std / max(r_mean, 1e-12)
    radial_var_frac = (r_std ** 2) / max(float(np.mean(norms ** 2)), 1e-30)
    mean_vec = np.mean(w, axis=0)
    anisotropy = float(np.linalg.norm(mean_vec)) / max(r_mean, 1e-12)

    if v > sample_rows:
        idx = np.linspace(0, v - 1, sample_rows, dtype=int)
        ws = w[idx]
    else:
        ws = w
    _, sv, _ = randomized_svd(ws, rank=min(128, ws.shape[0], d), n_iter=2, seed=seed)
    return {
        "shape": [int(v), int(d)],
        "radius_mean": round(r_mean, 4),
        "radius_over_sqrt_d": round(r_mean / math.sqrt(max(d, 1)), 5),
        "radius_std": round(r_std, 4),
        "radius_cv": round(r_cv, 6),
        "radial_var_frac": round(radial_var_frac, 6),
        "mean_vec_norm_ratio": round(anisotropy, 5),
        "erank_128": round(_shannon_erank(sv), 2),
        "smax_over_s16": round(float(sv[0] / max(sv[min(15, sv.size - 1)], 1e-12)), 4) if sv.size else 0.0,
    }
