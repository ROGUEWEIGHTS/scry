# Depends on: __future__, math, typing, numpy, scry.cartridge_mri.
# Provides: Pure-CPU FP64 O(D)-invariant zero-data router geometry scanner (`analyze_router_bank`, `analyze_hermit_router_coupling`, `extract_swiglu_read_signature`, `analyze_cartridge_router_geometry`, `open_set_separability_audit`) for MoE routers, Hermit Crab two-stage routers, and arbitrary-M native cartridge banks.
"""Zero-data O(D)-invariant router geometry MRI for MoE backbones, Hermit Crabs, and cartridge banks."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .cartridge_mri import canonical_balance_cartridge


def _erank_from_s(s: np.ndarray) -> float:
    s2 = np.asarray(s, dtype=np.float64) ** 2
    tot = float(np.sum(s2))
    if tot <= 1e-30:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-18]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _gram_regulator(u_rows: np.ndarray, *, centered: bool = False) -> float:
    """Normalized Gram pseudo-determinant in [0, 1] for row-unit matrix U (m, D).

    When `centered=True`, `rank(U) <= m - 1` so one eigenvalue is structurally zero; we take the
    geometric mean over the top `m - 1` eigenvalues normalized by the centered regular simplex
    eigenvalue `m / (m - 1)`, preventing `(1e-15)^(1/m)` size-dependent distortion.
    """
    m = int(u_rows.shape[0])
    if m <= 1:
        return 1.0
    g = u_rows @ u_rows.T
    ev = np.linalg.eigvalsh(0.5 * (g + g.T))
    if centered:
        nz = np.maximum(ev[1:], 1e-15)
        ref = float(m) / float(m - 1)
        return float(min(1.0, math.exp(float(np.mean(np.log(nz / ref))))))
    ev_pos = np.maximum(ev, 1e-15)
    return float(min(1.0, math.exp(float(np.mean(np.log(ev_pos))))))


def _as_experts_by_d(w: np.ndarray, *, num_experts: int | None = None) -> np.ndarray:
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D router matrix, got shape {arr.shape}")
    if num_experts is not None:
        if arr.shape[1] == int(num_experts) and arr.shape[0] != int(num_experts):
            return arr.T
        if arr.shape[0] != int(num_experts):
            raise ValueError(f"Shape {arr.shape} does not match num_experts={num_experts}")
    return arr


def analyze_router_bank(
    router_w: np.ndarray,
    router_bias: np.ndarray | None = None,
    *,
    num_experts: int | None = None,
    channel_masks: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """O(D)-invariant zero-data MRI of an `[E, D]` router bank (MoE gate_kernel or M stacked cartridge routers)."""
    w = _as_experts_by_d(router_w, num_experts=num_experts)
    e, d = w.shape
    norms = np.linalg.norm(w, axis=1)
    mean_norm = float(np.mean(norms))
    norm_cv = float(np.std(norms) / max(mean_norm, 1e-12))

    # Common-mode (DC) energy fraction: ||mean_e w_e||^2 / mean_e ||w_e||^2
    w_mean = np.mean(w, axis=0, keepdims=True)
    dc_energy_frac = float(np.sum(w_mean * w_mean) / max(float(np.mean(norms * norms)), 1e-30))
    w_dc = w - w_mean
    dc_norms = np.linalg.norm(w_dc, axis=1)

    u_raw = w / np.maximum(norms[:, None], 1e-12)
    u_dc = w_dc / np.maximum(dc_norms[:, None], 1e-12)
    g_raw = u_raw @ u_raw.T
    g_dc = u_dc @ u_dc.T
    off_mask = ~np.eye(e, dtype=bool)
    raw_off = g_raw[off_mask] if e > 1 else np.zeros(1, dtype=np.float64)
    dc_off = g_dc[off_mask] if e > 1 else np.zeros(1, dtype=np.float64)

    s_raw = np.linalg.svd(w, compute_uv=False)
    s_dc = np.linalg.svd(w_dc, compute_uv=False)

    # Worst-case pairwise collision per expert (critical for open-set M -> infinity scaling)
    g_dc_masked = np.where(off_mask, g_dc, -2.0)
    max_per_exp = np.max(g_dc_masked, axis=1) if e > 1 else np.zeros(1, dtype=np.float64)
    abs_max_per_exp = np.max(np.where(off_mask, np.abs(g_dc), 0.0), axis=1) if e > 1 else np.zeros(1, dtype=np.float64)

    out: dict[str, Any] = {
        "n_experts": e,
        "d_model": d,
        "dc_energy_frac": round(dc_energy_frac, 6),
        "norm_mean": round(mean_norm, 6),
        "norm_cv": round(norm_cv, 6),
        "norm_ratio_max_min": round(float(np.max(norms) / max(float(np.min(norms)), 1e-12)), 4),
        "raw_erank": round(_erank_from_s(s_raw), 3),
        "dc_erank": round(_erank_from_s(s_dc), 3),
        "raw_off_cos_mean": round(float(np.mean(raw_off)), 6),
        "raw_off_cos_abs_mean": round(float(np.mean(np.abs(raw_off))), 6),
        "dc_off_cos_mean": round(float(np.mean(dc_off)), 6),
        "dc_off_cos_abs_mean": round(float(np.mean(np.abs(dc_off))), 6),
        "dc_off_cos_max": round(float(np.max(dc_off)), 6),
        "dc_nearest_neighbor_cos_mean": round(float(np.mean(max_per_exp)), 6),
        "dc_nearest_neighbor_abs_max": round(float(np.max(abs_max_per_exp)), 6),
        "dc_regulator": round(_gram_regulator(u_dc, centered=True), 6),
        "welch_bound": round(math.sqrt(max(e - d, 0) / max(d * (e - 1), 1)), 6) if e > 1 else 0.0,
    }
    if router_bias is not None:
        b = np.asarray(router_bias, dtype=np.float64).reshape(-1)
        out["bias"] = {
            "mean": round(float(np.mean(b)), 6),
            "std": round(float(np.std(b)), 6),
            "min": round(float(np.min(b)), 6),
            "max": round(float(np.max(b)), 6),
            "span": round(float(np.max(b) - np.min(b)), 6),
        }
    if channel_masks:
        ch_e = np.mean(w_dc * w_dc, axis=0)
        tot_m = float(np.mean(ch_e)) + 1e-30
        out["channel_enrichment"] = {
            str(k): round(float(np.mean(ch_e[np.asarray(m, dtype=bool)]) / tot_m), 4)
            for k, m in channel_masks.items()
        }
    return out


def analyze_hermit_router_coupling(
    gate_kernel: np.ndarray,
    mr: np.ndarray,
    *,
    br: np.ndarray | None = None,
    router_bias: np.ndarray | None = None,
    num_core_experts: int | None = None,
) -> dict[str, Any]:
    """Audit two-stage Hermit Crab routing (`r = sigmoid(h @ R)`, `logits = r @ M + b`) in O(D)-invariant coordinates."""
    r = _as_experts_by_d(gate_kernel, num_experts=num_core_experts)  # [E_core, D]
    m = np.asarray(mr, dtype=np.float64)  # [E_core, E_graft]
    e_core, d = r.shape
    if m.shape[0] != e_core:
        raise ValueError(f"mr shape {m.shape} incompatible with gate_kernel {r.shape}")
    e_graft = int(m.shape[1])

    col_sums = np.sum(m, axis=0)
    col_norms = np.linalg.norm(m, axis=0)
    m_cc = m - np.mean(m, axis=0, keepdims=True)
    m_dc = m_cc - np.mean(m_cc, axis=1, keepdims=True)

    # Exact linear DC-vs-signal SNR under sigmoid(z) ~ 0.5 + delta (std(delta) ~ 0.15)
    dc_term = 0.5 * col_sums
    sig_scale = 0.15 * np.linalg.norm(m_cc, axis=0)
    dc_to_sig = float(np.std(dc_term) / max(float(np.mean(sig_scale)), 1e-12))

    # Pull back effective graft router directions into D-space: W_eff = R_dc^T @ M_cc  -> [E_graft, D]
    r_dc = r - np.mean(r, axis=0, keepdims=True)
    w_eff = m_cc.T @ r_dc  # [E_graft, D]
    eff_bank = analyze_router_bank(w_eff)

    # How much of W_eff lives in R_dc's top subspace vs raw R?
    s_m_raw = np.linalg.svd(m, compute_uv=False)
    s_m_cc = np.linalg.svd(m_cc, compute_uv=False)
    s_m_dc = np.linalg.svd(m_dc, compute_uv=False)

    out: dict[str, Any] = {
        "e_core": e_core,
        "e_graft": e_graft,
        "d_model": d,
        "mr_col_sum_min": round(float(np.min(col_sums)), 4),
        "mr_col_sum_max": round(float(np.max(col_sums)), 4),
        "mr_col_sum_std": round(float(np.std(col_sums)), 4),
        "mr_col_norm_cv": round(float(np.std(col_norms) / max(float(np.mean(col_norms)), 1e-12)), 4),
        "dc_to_signal_ratio_est": round(dc_to_sig, 4),
        "mr_erank_raw": round(_erank_from_s(s_m_raw), 3),
        "mr_erank_col_centered": round(_erank_from_s(s_m_cc), 3),
        "mr_erank_double_centered": round(_erank_from_s(s_m_dc), 3),
        "effective_d_space_bank": {
            "dc_energy_frac": eff_bank["dc_energy_frac"],
            "dc_off_cos_abs_mean": eff_bank["dc_off_cos_abs_mean"],
            "dc_regulator": eff_bank["dc_regulator"],
            "dc_erank": eff_bank["dc_erank"],
        },
    }
    if br is not None:
        b = np.asarray(br, dtype=np.float64).reshape(-1)
        out["br_max_abs"] = round(float(np.max(np.abs(b))), 6)
        out["br_vs_dc_ratio"] = round(float(np.std(b) / max(float(np.std(dc_term)), 1e-12)), 6)
    if router_bias is not None:
        rb = np.asarray(router_bias, dtype=np.float64).reshape(-1)
        if rb.size == e_core:
            rb_c = rb - np.mean(rb)
            rb_n = float(np.linalg.norm(rb_c))
            col_n = np.linalg.norm(m_cc, axis=0)
            valid_c = (col_n > 1e-12) & (rb_n > 1e-12)
            proj = np.where(valid_c, (rb_c @ m_cc) / np.maximum(rb_n * col_n, 1e-30), 0.0)
            out["core_router_bias_align_max_abs"] = round(float(np.clip(np.max(np.abs(proj)), 0.0, 1.0)), 4)
    return out


def extract_swiglu_read_signature(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    rank: int = 16,
) -> dict[str, Any]:
    """Extract canonical O(D)-equivariant zero-data read & write subspaces directly from SwiGLU weights."""
    bal = canonical_balance_cartridge(w_gate, w_up, w_down, sort_by_energy=True)
    wg, wu, wd = bal["w_gate"], bal["w_up"], bal["w_down"]
    # Energy per neuron in balanced gauge: ||g_j|| * ||u_j|| * ||d_j|| = ||d_j||^3
    en = np.linalg.norm(wg, axis=1) * np.linalg.norm(wu, axis=1) * np.linalg.norm(wd, axis=0)
    w_n = en / max(float(np.sum(en)), 1e-30)
    sw = np.sqrt(w_n)[:, None]

    # Stack energy-weighted gate+up rows for exact read covariance C_read = sum w_j (g_j g_j^T + u_j u_j^T)
    r_mat = np.vstack([wg * sw, wu * sw])  # [2*d_ff, D]
    _, s_r, vt_r = np.linalg.svd(r_mat, full_matrices=False)
    nr_r = int(np.sum(s_r > 1e-10 * float(s_r[0]))) if (s_r.size and s_r[0] > 1e-15) else 0
    k_r = min(int(rank), nr_r, vt_r.shape[0])
    u_read = vt_r[:k_r].T if k_r > 0 else np.zeros((wg.shape[1], 0), dtype=np.float64)
    s_read = s_r[:k_r]

    # Weighted write covariance C_write = sum w_j d_j d_j^T
    w_mat = wd * np.sqrt(w_n)[None, :]  # [D, d_ff]
    u_w, s_w, _ = np.linalg.svd(w_mat, full_matrices=False)
    nr_w = int(np.sum(s_w > 1e-10 * float(s_w[0]))) if (s_w.size and s_w[0] > 1e-15) else 0
    k_w = min(int(rank), nr_w, u_w.shape[1])
    u_write = u_w[:, :k_w] if k_w > 0 else np.zeros((wd.shape[0], 0), dtype=np.float64)
    s_write = s_w[:k_w]

    # Energy-weighted mean read direction (only meaningful if sign-coherent; track signed norm fraction)
    g_mean = np.sum(wg * w_n[:, None], axis=0)
    g_mean_frac = float(np.linalg.norm(g_mean) / max(float(np.sum(np.linalg.norm(wg, axis=1) * w_n)), 1e-30))

    return {
        "u_read": u_read,
        "s_read": s_read,
        "u_write": u_write,
        "s_write": s_write,
        "read_erank": round(_erank_from_s(s_r), 3),
        "write_erank": round(_erank_from_s(s_w), 3),
        "read_top_k_capture": round(float(np.sum(s_read**2) / max(float(np.sum(s_r**2)), 1e-30)), 6),
        "write_top_k_capture": round(float(np.sum(s_write**2) / max(float(np.sum(s_w**2)), 1e-30)), 6),
        "gate_mean_coherence": round(g_mean_frac, 6),
    }


def analyze_cartridge_router_geometry(
    cartridges: Mapping[str, Mapping[str, np.ndarray]],
    *,
    sig_rank: int = 16,
    channel_masks: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compare explicit scalar `router.weight` vs intrinsic zero-data SwiGLU read subspaces across M cartridges."""
    names = sorted(cartridges.keys())
    m = len(names)
    r_vecs, r_biases, sigs = [], [], {}
    per_cart: dict[str, Any] = {}

    for nm in names:
        c = cartridges[nm]
        sig = extract_swiglu_read_signature(c["gate_proj.weight"], c["up_proj.weight"], c["down_proj.weight"], rank=sig_rank)
        sigs[nm] = sig
        rw = np.asarray(c["router.weight"], dtype=np.float64).reshape(-1)
        rb = float(np.asarray(c["router.bias"], dtype=np.float64).reshape(-1)[0])
        r_vecs.append(rw)
        r_biases.append(rb)
        rw_u = rw / max(float(np.linalg.norm(rw)), 1e-12)
        p_r1 = float(abs(rw_u @ sig["u_read"][:, 0])) if sig["u_read"].shape[1] > 0 else 0.0
        p_rk = float(np.linalg.norm(sig["u_read"].T @ rw_u)) if sig["u_read"].shape[1] > 0 else 0.0
        p_wk = float(np.linalg.norm(sig["u_write"].T @ rw_u)) if sig["u_write"].shape[1] > 0 else 0.0
        per_cart[nm] = {
            "router_norm": round(float(np.linalg.norm(rw)), 6),
            "router_bias": round(rb, 6),
            "router_in_read_r1": round(p_r1, 4),
            "router_in_read_rk": round(p_rk, 4),
            "router_in_write_rk": round(p_wk, 4),
            "read_erank": sig["read_erank"],
            "write_erank": sig["write_erank"],
            "read_top_k_capture": sig["read_top_k_capture"],
        }

    r_mat = np.stack(r_vecs, axis=0)
    b_arr = np.asarray(r_biases, dtype=np.float64)
    bank_mri = analyze_router_bank(r_mat, b_arr, channel_masks=channel_masks)

    # Pairwise intrinsic read-subspace chordal similarity: ||U_i^T U_j||_F / sqrt(k)
    sub_sim = np.eye(m, dtype=np.float64)
    w_sub_sim = np.eye(m, dtype=np.float64)
    for i in range(m):
        ui_r, ui_w = sigs[names[i]]["u_read"], sigs[names[i]]["u_write"]
        for j in range(i + 1, m):
            uj_r, uj_w = sigs[names[j]]["u_read"], sigs[names[j]]["u_write"]
            kr = min(ui_r.shape[1], uj_r.shape[1])
            kw = min(ui_w.shape[1], uj_w.shape[1])
            sr = float(np.linalg.norm(ui_r.T @ uj_r, ord="fro") / math.sqrt(max(kr, 1)))
            sw = float(np.linalg.norm(ui_w.T @ uj_w, ord="fro") / math.sqrt(max(kw, 1)))
            sub_sim[i, j] = sub_sim[j, i] = sr
            w_sub_sim[i, j] = w_sub_sim[j, i] = sw

    # Also compute DC-peeled intrinsic read subspace similarity (rank-revealing so zero residuals return empty!)
    all_r = np.hstack([sigs[nm]["u_read"] * sigs[nm]["s_read"][None, :] for nm in names if sigs[nm]["u_read"].shape[1] > 0]) if any(sigs[nm]["u_read"].shape[1] > 0 for nm in names) else np.zeros((r_mat.shape[1], 0), dtype=np.float64)
    if all_r.shape[1] > 0:
        u_glob, s_glob, _ = np.linalg.svd(all_r, full_matrices=False)
        nr_g = int(np.sum(s_glob > 1e-10 * float(s_glob[0]))) if (s_glob.size and s_glob[0] > 1e-15) else 0
        q0 = u_glob[:, : min(sig_rank, nr_g)]
    else:
        q0 = np.zeros((r_mat.shape[1], 0), dtype=np.float64)
    priv_sim = np.zeros((m, m), dtype=np.float64)
    priv_basis: list[np.ndarray] = []
    for idx_i, nm in enumerate(names):
        ur = sigs[nm]["u_read"]
        u_rem = (ur - q0 @ (q0.T @ ur)) if (q0.shape[1] > 0 and ur.shape[1] > 0) else ur
        if u_rem.shape[1] > 0:
            qp, sp_sv, _ = np.linalg.svd(u_rem, full_matrices=False)
            nr_p = int(np.sum(sp_sv > 1e-10))
            pb = qp[:, : min(max(1, sig_rank // 2), nr_p)] if nr_p > 0 else np.zeros((r_mat.shape[1], 0), dtype=np.float64)
        else:
            pb = np.zeros((r_mat.shape[1], 0), dtype=np.float64)
        priv_basis.append(pb)
        if pb.shape[1] > 0:
            priv_sim[idx_i, idx_i] = 1.0
    for i in range(m):
        for j in range(i + 1, m):
            k_p = min(priv_basis[i].shape[1], priv_basis[j].shape[1])
            sp = float(np.linalg.norm(priv_basis[i].T @ priv_basis[j], ord="fro") / math.sqrt(k_p)) if k_p > 0 else 0.0
            priv_sim[i, j] = priv_sim[j, i] = sp

    off = ~np.eye(m, dtype=bool)
    return {
        "names": names,
        "sig_rank": int(sig_rank),
        "router_bank_mri": bank_mri,
        "per_cartridge": per_cart,
        "intrinsic_read_off_mean": round(float(np.mean(sub_sim[off])) if m > 1 else 0.0, 4),
        "intrinsic_read_off_max": round(float(np.max(sub_sim[off])) if m > 1 else 0.0, 4),
        "private_read_off_mean": round(float(np.mean(priv_sim[off])) if m > 1 else 0.0, 4),
        "private_read_off_max": round(float(np.max(priv_sim[off])) if m > 1 else 0.0, 4),
        "intrinsic_write_off_mean": round(float(np.mean(w_sub_sim[off])) if m > 1 else 0.0, 4),
        "intrinsic_read_matrix": np.round(sub_sim, 4).tolist(),
        "private_read_matrix": np.round(priv_sim, 4).tolist(),
        "router_dc_cos_matrix": np.round(
            (lambda u: u @ u.T)((r_mat - r_mat.mean(0, keepdims=True)) / np.maximum(np.linalg.norm(r_mat - r_mat.mean(0, keepdims=True), axis=1, keepdims=True), 1e-12)),
            4,
        ).tolist(),
    }


def open_set_separability_audit(
    scores_matrix: np.ndarray,
    true_indices: np.ndarray,
    null_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact open-set routing audit: top-1/top-2 accuracy, per-query margin, and AUROC vs null prompts."""
    s = np.asarray(scores_matrix, dtype=np.float64)  # [N_q, M]
    y = np.asarray(true_indices, dtype=np.int64).reshape(-1)
    if s.ndim != 2 or s.shape[0] == 0 or s.shape[1] == 0 or y.size != s.shape[0]:
        raise ValueError(f"Expected non-empty scores_matrix (N_q>0, M>0) matching true_indices, got {s.shape} vs {y.shape}")
    n_q, m = s.shape
    order = np.argsort(-s, axis=1)
    top1 = order[:, 0]
    top2 = order[:, : min(2, m)]
    acc1 = float(np.mean(top1 == y))
    acc2 = float(np.mean([y[i] in top2[i] for i in range(n_q)]))
    # Margin = score(true) - max_{j != true} score(j)
    margins = []
    top1_vals = s[np.arange(n_q), top1]
    for i in range(n_q):
        other = np.delete(s[i], int(y[i]))
        margins.append(float(s[i, int(y[i])] - (np.max(other) if other.size else 0.0)))
    out: dict[str, Any] = {
        "n_queries": n_q,
        "n_experts": m,
        "top1_acc": round(acc1, 4),
        "top2_acc": round(acc2, 4),
        "margin_median": round(float(np.median(margins)), 4),
        "margin_p10": round(float(np.percentile(margins, 10)), 4),
        "top1_score_median": round(float(np.median(top1_vals)), 4),
    }
    if null_scores is not None and np.asarray(null_scores).size > 0:
        ns = np.asarray(null_scores, dtype=np.float64)
        null_max = np.max(ns, axis=1) if ns.ndim == 2 else ns.reshape(-1)
        # Exact Mann-Whitney AUROC of max-score separating domain queries vs null queries
        pos = top1_vals[:, None]
        neg = null_max[None, :]
        auroc = float(np.mean((pos > neg) + 0.5 * (pos == neg)))
        out["null_max_median"] = round(float(np.median(null_max)), 4)
        out["null_max_p95"] = round(float(np.percentile(null_max, 95)), 4)
        out["domain_vs_null_auroc"] = round(auroc, 4)
    return out
