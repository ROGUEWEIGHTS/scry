# Depends on: math, typing, numpy, circuit_extras.py.
# Provides: pure-FP64 manifold-conditioned OV spectrum sign, conditioned OV/QK + 2D activation-norm head scoring, balanced head selector, Spearman correlation, and cluster coherence stats.
"""Pure-NumPy FP64 activation-manifold conditioning for attention OV/QK operators."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .circuit_extras import compact_qk_singular_values, energy_rank, ov_spectrum_sign, qk_effective_rank_groups


def active_manifold_factors(cov_sqrt: np.ndarray, *, rel_tol: float = 1e-6) -> dict:
    """Decompose S_x (D x r) into orthonormal U_r, variance-weighted S_active, and S_active^+."""
    sx = np.asarray(cov_sqrt, dtype=np.float64)
    if sx.ndim != 2 or sx.shape[0] < 1 or sx.shape[1] < 1 or not np.isfinite(sx).all():
        raise ValueError(f"Expected finite 2D non-empty cov_sqrt (D, r), got {sx.shape}")
    u, s, _ = np.linalg.svd(sx, full_matrices=False)
    s0 = float(s[0]) if s.size else 0.0
    if s0 <= 1e-30:
        d = sx.shape[0]
        return dict(u_r=np.zeros((d, 1)), s_vals=np.zeros(1), s_active=np.zeros((d, 1)),
                    s_pinv=np.zeros((1, d)), rank=0, trace_cov=0.0, eff_rank=0.0)
    keep = s > float(rel_tol) * s0
    u_r, s_k = u[:, keep], s[keep]
    return dict(u_r=u_r, s_vals=s_k, s_active=u_r * s_k[None, :], s_pinv=(u_r / s_k[None, :]).T,
                rank=int(s_k.size), trace_cov=float(np.sum(s_k * s_k)), eff_rank=float(energy_rank(s_k)))


def _apply_post_norm_o(w_o: np.ndarray, post_norm: np.ndarray | None) -> np.ndarray:
    wo = np.asarray(w_o, dtype=np.float64)
    if post_norm is None:
        return wo
    pn = np.asarray(post_norm, dtype=np.float64)
    if pn.ndim != 1 or pn.shape[0] != wo.shape[0]:
        raise ValueError(f"post_norm shape {pn.shape} != d_model {wo.shape[0]}")
    return pn[:, None] * wo


def _reshape_vo(w_v: np.ndarray, w_o: np.ndarray, n_heads: int, n_kv_heads: int):
    wv, wo = np.asarray(w_v, dtype=np.float64), np.asarray(w_o, dtype=np.float64)
    if wv.ndim != 2 or wo.ndim != 2:
        raise ValueError(f"Expected 2D W_V/W_O, got {wv.shape}, {wo.shape}")
    d_model = wo.shape[0]
    if n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads or wo.shape[1] % n_heads:
        raise ValueError("Incompatible n_heads / n_kv_heads / W_O shape")
    d_h = wo.shape[1] // n_heads
    if wv.shape != (n_kv_heads * d_h, d_model):
        raise ValueError(f"W_V shape {wv.shape} != ({n_kv_heads * d_h}, {d_model})")
    return wv.reshape(n_kv_heads, d_h, d_model), wo.reshape(d_model, n_heads, d_h).transpose(1, 0, 2), d_model, d_h, n_heads // n_kv_heads


def _operator_sign_metrics(mat: np.ndarray) -> dict:
    """Exact similarity-invariant trace_norm, real eig_balance, sign, and spectral strength."""
    m = np.asarray(mat, dtype=np.float64)
    k, frob = int(m.shape[0]), float(np.linalg.norm(m))
    if k == 0 or frob <= 1e-30:
        return dict(trace=0.0, frob=0.0, trace_norm=0.0, eig_balance=0.0, sign=0, spectral_radius=0.0, spec_conc=0.0)
    tr, scale_denom = float(np.trace(m)), math.sqrt(float(k))
    tr_norm = float(np.clip(tr / (scale_denom * frob), -1.0, 1.0))
    eigs = np.linalg.eigvals(m)
    spec_rad = float(np.max(np.abs(eigs))) if eigs.size else 0.0
    scale = max(spec_rad, frob / scale_denom, 1e-30)
    real_tol = max(1e-12, 1e-9 * scale)
    re = eigs.real
    pos_e, neg_e = float(np.sum(re[re > real_tol])), float(np.sum(-re[re < -real_tol]))
    denom = pos_e + neg_e
    eig_bal = 0.0 if denom <= max(1e-12, 1e-8 * scale) else float((pos_e - neg_e) / denom)
    sign = 1 if eig_bal > 0.0 else (-1 if eig_bal < 0.0 else 0)
    sv = np.linalg.svd(m, compute_uv=False)
    sv_e = float(np.sum(sv * sv))
    return dict(trace=tr, frob=frob, trace_norm=tr_norm, eig_balance=eig_bal, sign=sign,
                spectral_radius=spec_rad, spec_conc=float((sv[0] * sv[0]) / sv_e) if sv_e > 1e-30 else 0.0)


def conditioned_ov_spectrum_sign(
    w_v: np.ndarray, w_o: np.ndarray, cov_sqrt: np.ndarray, n_heads: int = 1, n_kv_heads: int = 1,
    *, strong_threshold: float = 0.4, rel_tol: float = 1e-6, post_norm: np.ndarray | None = None,
) -> dict:
    """Manifold-projected (U_r^T O V U_r), cov-weighted (S_x^T O V S_x), and whitened (S_x^+ O V S_x) OV sign vs static."""
    wo_eff = _apply_post_norm_o(w_o, post_norm)
    wv_g, wo_h, d_model, _, gs = _reshape_vo(w_v, wo_eff, n_heads, n_kv_heads)
    mf = active_manifold_factors(cov_sqrt, rel_tol=rel_tol)
    if mf["u_r"].shape[0] != d_model:
        raise ValueError(f"cov_sqrt dim {mf['u_r'].shape[0]} != d_model {d_model}")

    u_r, s_act, s_pinv = mf["u_r"], mf["s_active"], mf["s_pinv"]
    trace_cov, s_frob = max(mf["trace_cov"], 1e-30), math.sqrt(max(mf["trace_cov"], 1e-30))
    static = ov_spectrum_sign(w_v, wo_eff, n_heads, n_kv_heads, strong_threshold=strong_threshold)
    vu_g = [wv_g[g] @ u_r for g in range(n_kv_heads)]
    vs_g = [wv_g[g] @ s_act for g in range(n_kv_heads)]

    cov_tr_norm, cov_tr_cos, cov_bal, cov_str, cov_signs = [], [], [], [], []
    man_tr_norm, man_bal, man_str, man_signs, wh_tr_norm, wh_bal = [], [], [], [], [], []
    for h in range(n_heads):
        g = h // gs
        if mf["rank"] == 0:
            z = _operator_sign_metrics(np.zeros((0, 0), dtype=np.float64))
            mc, mm, mw, t_cos = z, z, z, 0.0
        else:
            mm = _operator_sign_metrics((u_r.T @ wo_h[h]) @ vu_g[g])
            mc = _operator_sign_metrics((s_act.T @ wo_h[h]) @ vs_g[g])
            mw = _operator_sign_metrics((s_pinv @ wo_h[h]) @ vs_g[g])
            ov_s_frob = float(np.linalg.norm(np.linalg.qr(wo_h[h], mode="r") @ vs_g[g]))
            t_cos = float(np.clip(mc["trace"] / (s_frob * ov_s_frob), -1.0, 1.0)) if ov_s_frob > 1e-30 else 0.0
        cov_tr_norm.append(round(mc["trace_norm"], 6))
        cov_tr_cos.append(round(t_cos, 6))
        cov_bal.append(round(mc["eig_balance"], 6))
        cov_str.append(round(mc["frob"] / trace_cov, 6))
        cov_signs.append(int(mc["sign"]))
        man_tr_norm.append(round(mm["trace_norm"], 6))
        man_bal.append(round(mm["eig_balance"], 6))
        man_str.append(round(mm["frob"] / math.sqrt(max(mf["rank"], 1)), 6))
        man_signs.append(int(mm["sign"]))
        wh_tr_norm.append(round(mw["trace_norm"], 6))
        wh_bal.append(round(mw["eig_balance"], 6))

    static_signs = [1 if v > 0 else (-1 if v < 0 else 0) for v in static["eig_balance"]]
    disagree = [h for h in range(n_heads) if cov_signs[h] != 0 and static_signs[h] != 0 and cov_signs[h] != static_signs[h]]
    return {
        "manifold_rank": mf["rank"], "manifold_eff_rank": round(mf["eff_rank"], 4),
        "cov_trace_norm": cov_tr_norm, "cov_trace_cos": cov_tr_cos, "cov_eig_balance": cov_bal,
        "cov_spectral_strength": cov_str, "cond_sign": cov_signs,
        "manifold_trace_norm": man_tr_norm, "manifold_eig_balance": man_bal,
        "manifold_spectral_strength": man_str, "manifold_sign": man_signs,
        "whitened_trace_norm": wh_tr_norm, "whitened_eig_balance": wh_bal,
        "static_sign": static_signs, "disagreement_heads": disagree,
        "strong_pos_heads": [h for h, v in enumerate(cov_bal) if v >= strong_threshold],
        "strong_neg_heads": [h for h, v in enumerate(cov_bal) if v <= -strong_threshold],
        "static": static, "gauge_invariance": "exact_O(D)_GL(d_h)",
    }


def _hosvd_retention_3d(tensor: np.ndarray, max_r1: int = 16, max_r2: int = 16) -> np.ndarray:
    """Exact O(D)-invariant per-head HOSVD core retention for a (H, A, B) tensor."""
    h_cnt, a_dim, b_dim = tensor.shape
    full = np.sum(tensor * tensor, axis=(1, 2))
    if h_cnt < 4:
        return np.where(full > 0.0, 1.0, 0.0)
    r1, r2 = min(a_dim, max_r1), min(b_dim, max_r2)
    m1 = tensor.transpose(1, 0, 2).reshape(a_dim, h_cnt * b_dim)
    u1 = np.linalg.eigh(m1 @ m1.T)[1][:, -r1:]
    m2 = tensor.transpose(2, 0, 1).reshape(b_dim, h_cnt * a_dim)
    u2 = np.linalg.eigh(m2 @ m2.T)[1][:, -r2:]
    core = np.einsum("hab,ai,bj->hij", tensor, u1, u2, optimize=True)
    return np.divide(np.sum(core * core, axis=(1, 2)), full, out=np.zeros_like(full), where=full > 1e-30)


def _compact_unit_ov_retention(a_heads: np.ndarray, b_groups: np.ndarray, max_rank: int = 16) -> np.ndarray:
    """O(D)-invariant per-head retention of unit-normalized M_h = A_h @ B_{g(h)}^T without D x D matrices."""
    h_cnt, d_left, d_h = a_heads.shape
    n_kv, d_right = b_groups.shape[0], b_groups.shape[1]
    if h_cnt < 4:
        return np.ones(h_cnt, dtype=np.float64)
    gs = h_cnt // n_kv
    qa = np.linalg.qr(a_heads.transpose(1, 0, 2).reshape(d_left, h_cnt * d_h), mode="reduced")[0]
    qb = np.linalg.qr(b_groups.transpose(1, 0, 2).reshape(d_right, n_kv * d_h), mode="reduced")[0]
    ca = np.einsum("di,hdk->hik", qa, a_heads, optimize=True)
    cb = np.einsum("dj,gdk->gjk", qb, b_groups, optimize=True)
    mats = np.empty((h_cnt, qa.shape[1], qb.shape[1]), dtype=np.float64)
    for h in range(h_cnt):
        m = ca[h] @ cb[h // gs].T
        nrm = float(np.linalg.norm(m))
        mats[h] = (m / nrm) if nrm > 1e-30 else 0.0
    return _hosvd_retention_3d(mats, max_r1=min(max_rank, qa.shape[1]), max_r2=min(max_rank, qb.shape[1]))


def _sv_stats(sv: np.ndarray) -> tuple[float, float, float]:
    e = sv * sv
    tot = float(np.sum(e))
    return math.sqrt(tot), (float(e[0] / tot) if tot > 1e-30 else 0.0), float(energy_rank(sv))


def conditioned_head_scores(
    w_q: np.ndarray, w_k: np.ndarray, w_v: np.ndarray, w_o: np.ndarray, cov_sqrt: np.ndarray,
    act_head_rms: Sequence[float] | np.ndarray | None = None,
    *, n_heads: int = 1, n_kv_heads: int = 1, rel_tol: float = 1e-6, post_norm: np.ndarray | None = None,
) -> dict:
    """Compute manifold-conditioned OV/QK scores, pure-static unit_OV/O scores, and 2D act_head_rms baseline."""
    wo_eff = _apply_post_norm_o(w_o, post_norm)
    wv_g, wo_h, d_model, d_h, gs = _reshape_vo(w_v, wo_eff, n_heads, n_kv_heads)
    wq = np.asarray(w_q, dtype=np.float64).reshape(n_heads, d_h, d_model)
    wk = np.asarray(w_k, dtype=np.float64).reshape(n_kv_heads, d_h, d_model)
    mf = active_manifold_factors(cov_sqrt, rel_tol=rel_tol)
    if mf["u_r"].shape[0] != d_model:
        raise ValueError(f"cov_sqrt dim {mf['u_r'].shape[0]} != d_model {d_model}")
    s_act = mf["s_active"]

    rv_static = [np.linalg.qr(wv_g[g].T, mode="r") for g in range(n_kv_heads)]
    vs_cond = [wv_g[g] @ s_act for g in range(n_kv_heads)]
    ks_cond = [wk[g] @ s_act for g in range(n_kv_heads)]
    v_frob_st = [float(np.linalg.norm(wv_g[g])) for g in range(n_kv_heads)]
    v_frob_co = [float(np.linalg.norm(vs_cond[g])) for g in range(n_kv_heads)]

    c_ov_f, c_uov_f, c_ov_c, c_ov_e, c_qk_f, c_qk_c, c_qk_e = [], [], [], [], [], [], []
    s_ov_f, s_uov_f, s_ov_c, s_ov_e, s_o_f = [], [], [], [], []
    for h in range(n_heads):
        g = h // gs
        r_o = np.linalg.qr(wo_h[h], mode="r")
        s_o_f.append(float(np.linalg.norm(r_o)))

        cf, cc, ce = _sv_stats(np.linalg.svd(r_o @ vs_cond[g], compute_uv=False) if mf["rank"] > 0 else np.zeros(1))
        c_ov_f.append(cf); c_ov_c.append(cc); c_ov_e.append(ce)
        c_uov_f.append(cf / max(v_frob_co[g], 1e-30) if v_frob_co[g] > 1e-30 else 0.0)

        qf, qc, qe = _sv_stats(np.linalg.svd((wq[h] @ s_act).T @ ks_cond[g], compute_uv=False) if mf["rank"] > 0 else np.zeros(1))
        c_qk_f.append(qf); c_qk_c.append(qc); c_qk_e.append(qe)

        sf, sc_, se = _sv_stats(compact_qk_singular_values(wo_h[h].T, wv_g[g], rk=rv_static[g]))
        s_ov_f.append(sf); s_ov_c.append(sc_); s_ov_e.append(se)
        s_uov_f.append(sf / max(v_frob_st[g], 1e-30) if v_frob_st[g] > 1e-30 else 0.0)

    qk_st = qk_effective_rank_groups(w_q, w_k, n_heads, n_kv_heads)
    s_o_ret = _hosvd_retention_3d(wo_eff.T.reshape(n_heads, d_h, d_model), max_r1=min(d_h, 16), max_r2=min(d_model, 16))
    s_uov_ret = _compact_unit_ov_retention(wo_h, wv_g.transpose(0, 2, 1), max_rank=16)
    c_uov_ret = _compact_unit_ov_retention(wo_h, np.stack([v.T for v in vs_cond], axis=0), max_rank=16) if mf["rank"] > 0 else np.zeros(n_heads)

    out = {
        "n_heads": int(n_heads), "n_kv_heads": int(n_kv_heads), "manifold_rank": mf["rank"],
        "cond_ov_frob": c_ov_f, "cond_unit_ov_frob": c_uov_f, "cond_ov_spec_conc": c_ov_c,
        "cond_ov_eff_rank": c_ov_e, "cond_unit_ov_ret": [float(x) for x in c_uov_ret],
        "cond_qk_frob": c_qk_f, "cond_qk_spec_conc": c_qk_c, "cond_qk_eff_rank": c_qk_e,
        "cond_ov_qk_joint": [math.sqrt(max(a * b, 0.0)) for a, b in zip(c_ov_f, c_qk_f)],
        "static_ov_frob": s_ov_f, "static_unit_ov_frob": s_uov_f, "static_ov_spec_conc": s_ov_c,
        "static_ov_eff_rank": s_ov_e, "static_unit_ov_ret": [float(x) for x in s_uov_ret],
        "static_o_frob": s_o_f, "static_o_ret": [float(x) for x in s_o_ret],
        "static_qk_eff_rank": [float(x) for x in qk_st["head_eff_rank"]],
        "gauge_invariance": "exact_O(D)_all__exact_GL(d_h)_ov_qk_and_unit_ret",
    }
    if act_head_rms is not None:
        rms = np.asarray(act_head_rms, dtype=np.float64)
        if rms.shape != (n_heads,) or not np.isfinite(rms).all():
            raise ValueError(f"Expected finite act_head_rms of shape ({n_heads},), got {rms.shape}")
        tot_r = float(np.sum(rms))
        out["act_head_rms"] = [float(x) for x in rms]
        out["act_head_rms_share"] = [float(x / tot_r) if tot_r > 1e-30 else 0.0 for x in rms]
    return out


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Exact tied-rank Spearman correlation in pure NumPy."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.size < 2:
        return None
    def _ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(v.size, dtype=np.float64)
        r[order] = np.arange(v.size, dtype=np.float64)
        sv, i = v[order], 0
        while i < v.size:
            j = i + 1
            while j < v.size and sv[j] == sv[i]:
                j += 1
            if j - i > 1:
                r[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return r
    da, db = _ranks(a) - 0.5 * (a.size - 1), _ranks(b) - 0.5 * (b.size - 1)
    denom = float(np.linalg.norm(da) * np.linalg.norm(db))
    return float(np.clip(np.dot(da, db) / denom, -1.0, 1.0)) if denom > 1e-30 else None


def select_balanced_sign_heads(layer_records: Sequence[dict], *, n_total: int = 24, max_per_layer: int = 4) -> list[dict]:
    """Select n_total heads balancing + / - conditioned signs while prioritizing static-vs-conditioned disagreements."""
    pool: list[dict] = []
    for rec in layer_records:
        l_idx, sg, sc = int(rec["layer"]), rec["sign"], rec["scores"]
        for h in range(int(sc["n_heads"])):
            cs, ss = int(sg["cond_sign"][h]), int(sg["static_sign"][h])
            if cs == 0:
                continue
            pool.append({
                "layer": l_idx, "head": h, "cond_sign": cs, "static_sign": ss,
                "manifold_sign": int(sg["manifold_sign"][h]), "disagree": (ss != 0 and cs != ss),
                "cov_eig_balance": float(sg["cov_eig_balance"][h]),
                "manifold_eig_balance": float(sg["manifold_eig_balance"][h]),
                "static_eig_balance": float(sg["static"]["eig_balance"][h]),
                "cov_trace_cos": float(sg["cov_trace_cos"][h]),
                "cond_ov_frob": float(sc["cond_ov_frob"][h]), "cond_unit_ov_frob": float(sc["cond_unit_ov_frob"][h]),
                "cond_ov_qk_joint": float(sc["cond_ov_qk_joint"][h]), "static_ov_frob": float(sc["static_ov_frob"][h]),
                "static_unit_ov_frob": float(sc["static_unit_ov_frob"][h]), "static_o_frob": float(sc["static_o_frob"][h]),
                "act_head_rms": float(sc["act_head_rms"][h]) if "act_head_rms" in sc else None,
                "priority": abs(float(sg["cov_eig_balance"][h])) * (float(sc["cond_ov_frob"][h]) + 1e-6),
            })

    chosen, used, l_cnt, half = [], set(), {}, n_total // 2
    def _take(cands: list[dict], quota: int, cap_layer: bool) -> None:
        taken = 0
        for item in sorted(cands, key=lambda r: (-r["priority"], r["layer"], r["head"])):
            if taken >= quota or len(chosen) >= n_total:
                break
            key = (item["layer"], item["head"])
            if key in used or (cap_layer and l_cnt.get(item["layer"], 0) >= max_per_layer):
                continue
            used.add(key); l_cnt[item["layer"]] = l_cnt.get(item["layer"], 0) + 1
            chosen.append(item); taken += 1

    _take([r for r in pool if r["disagree"] and r["cond_sign"] > 0], half, True)
    _take([r for r in pool if r["disagree"] and r["cond_sign"] < 0], n_total - half, True)
    n_pos = sum(1 for r in chosen if r["cond_sign"] > 0)
    n_neg = sum(1 for r in chosen if r["cond_sign"] < 0)
    _take([r for r in pool if r["cond_sign"] > 0], max(0, half - n_pos), True)
    _take([r for r in pool if r["cond_sign"] < 0], max(0, (n_total - half) - n_neg), True)
    if len(chosen) < n_total:
        _take(pool, n_total - len(chosen), False)
    return sorted(chosen, key=lambda r: (r["layer"], r["head"]))


def cluster_coherence_stats(cluster_profiles: dict[str, list[np.ndarray]], control_profiles: Sequence[np.ndarray], *, n_perm: int = 2000, seed: int = 2026) -> dict:
    """Compute within-cluster vs out-of-cluster causal-profile cosine similarity and permutation p-value."""
    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        return float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)) if (nu > 1e-12 and nv > 1e-12) else 0.0

    within, between, vs_ctrl, ctrl_ctrl, all_vecs, labels = [], [], [], [], [], []
    c_names = sorted(cluster_profiles.keys())
    ctrl_arrs = [np.asarray(v, dtype=np.float64) for v in control_profiles]
    for ci, cname in enumerate(c_names):
        vecs = [np.asarray(v, dtype=np.float64) for v in cluster_profiles[cname]]
        for i, u in enumerate(vecs):
            all_vecs.append(u); labels.append(ci)
            within.extend(_cos(u, vecs[j]) for j in range(i + 1, len(vecs)))
            vs_ctrl.extend(_cos(u, cv) for cv in ctrl_arrs)
        for cj in range(ci + 1, len(c_names)):
            between.extend(_cos(u, np.asarray(v, dtype=np.float64)) for u in vecs for v in cluster_profiles[c_names[cj]])
    for i, u in enumerate(ctrl_arrs):
        all_vecs.append(u); labels.append(-1)
        ctrl_ctrl.extend(_cos(u, ctrl_arrs[j]) for j in range(i + 1, len(ctrl_arrs)))

    w_mean = float(np.mean(within)) if within else 0.0
    o_all = between + vs_ctrl
    o_mean = float(np.mean(o_all)) if o_all else 0.0
    diff, p_val = w_mean - o_mean, None
    if within and o_all and len(all_vecs) >= 4:
        mat = np.stack(all_vecs, axis=0)
        nrm = np.linalg.norm(mat, axis=1, keepdims=True)
        sim = (np.divide(mat, nrm, out=np.zeros_like(mat), where=nrm > 1e-12))
        sim = sim @ sim.T
        lab, rng, (iu, ju) = np.asarray(labels, dtype=np.int64), np.random.default_rng(seed), np.triu_indices(len(all_vecs), k=1)
        ge = 0
        for _ in range(n_perm):
            pl = rng.permutation(lab)
            li, lj = pl[iu], pl[ju]
            m_in, m_out = (li >= 0) & (li == lj), ((li >= 0) | (lj >= 0)) & (li != lj)
            if np.any(m_in) and np.any(m_out) and float(np.mean(sim[iu[m_in], ju[m_in]]) - np.mean(sim[iu[m_out], ju[m_out]])) >= diff - 1e-12:
                ge += 1
        p_val = round((ge + 1.0) / (n_perm + 1.0), 5)

    return {
        "n_within_pairs": len(within), "n_between_cluster_pairs": len(between), "n_cluster_vs_ctrl_pairs": len(vs_ctrl),
        "within_cluster_cos_mean": round(w_mean, 5), "between_cluster_cos_mean": round(float(np.mean(between)) if between else 0.0, 5),
        "cluster_vs_ctrl_cos_mean": round(float(np.mean(vs_ctrl)) if vs_ctrl else 0.0, 5),
        "ctrl_vs_ctrl_cos_mean": round(float(np.mean(ctrl_ctrl)) if ctrl_ctrl else 0.0, 5),
        "out_of_cluster_cos_mean": round(o_mean, 5), "within_minus_out": round(diff, 5), "perm_p_value": p_val,
    }
