# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 open-set arbitrary-M router geometry math (`normal_ppf`, `multiplicity_threshold_z`, `species_thresholds_z`, `fit_neutral_covariance`, `build_covector_whitener`, `covector_whitened_energy`, `pairwise_residual_operator`, `pairwise_residual_rerank`, `rank_matched_z_from_quadratic`, `update_library_null_max`, `weber_fechner_surge`, `build_whitened_peeled_projector`, `peeled_whitened_basis`, `shortlist_exclusive_novelty`, `fit_neutral_pca_keyspace`, `build_compact_pca_keys`) with exact basis-gauge invariance, consistent whitened-peeled coordinates, shortlist-exclusive novelty gates, and compact PCA keyspace prefiltering.
"""Pure-CPU FP64 mathematical primitives for open-set, arbitrary-M abstract knowledge routing."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def normal_ppf(p: float) -> float:
    """High-precision Acklam rational approximation to standard normal inverse CDF Phi^{-1}(p)."""
    pf = float(p)
    if not (0.0 < pf < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if pf < plow:
        q = math.sqrt(-2.0 * math.log(pf))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if pf <= phigh:
        q = pf - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - pf))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def multiplicity_threshold_z(n_experts: int, alpha: float = 0.05, *, mode: str = "bonferroni") -> float:
    """Finite-M NULL threshold tau(M, alpha) for standard-normal calibrated scores.

    Assumptions by mode: `bonferroni` (union bound, valid under arbitrary dependence),
    `sidak` (exact under independence/PRDS), `gumbel` (asymptotic Gaussian extreme-value approximation).
    """
    m = int(n_experts)
    if m < 1:
        raise ValueError(f"n_experts must be >= 1, got {n_experts}")
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    if mode == "bonferroni":
        # Use symmetry Phi^{-1}(1 - p) = -Phi^{-1}(p) to avoid float64 rounding to 1.0 for tiny a/m
        return -normal_ppf(a / float(m))
    if mode == "sidak":
        p_tail = -math.expm1(math.log1p(-a) / float(m))
        return -normal_ppf(min(max(p_tail, 1e-300), 1.0 - 1e-15))
    if mode == "gumbel":
        if m == 1:
            return -normal_ppf(a)
        lm = math.log(float(m))
        bm = math.sqrt(2.0 * lm) - (math.log(max(lm, 1e-6)) + math.log(4.0 * math.pi)) / (2.0 * math.sqrt(2.0 * lm))
        return bm + (-math.log(-math.log(1.0 - a))) / math.sqrt(2.0 * lm)
    raise ValueError(f"Unsupported mode={mode!r}; expected 'bonferroni', 'sidak', or 'gumbel'")


def species_thresholds_z(
    species_counts: Mapping[str, int],
    species_alphas: Mapping[str, float],
    *,
    mode: str = "bonferroni",
    total_alpha: float | None = None,
) -> dict[str, float]:
    """Compute per-species multiplicity thresholds tau_g(M_g, alpha_g), validating alpha_g in (0,1) and optional total budget."""
    out: dict[str, float] = {}
    alpha_sum = 0.0
    for sp, cnt in species_counts.items():
        if int(cnt) <= 0:
            continue
        ag = float(species_alphas.get(sp, 0.02))
        if not (0.0 < ag < 1.0):
            raise ValueError(f"species_alphas[{sp!r}] must lie in (0, 1), got {ag}")
        alpha_sum += ag
        out[str(sp)] = multiplicity_threshold_z(int(cnt), ag, mode=mode)
    if total_alpha is not None and alpha_sum > float(total_alpha) + 1e-12:
        raise ValueError(f"Sum of active species alphas ({alpha_sum:.6g}) exceeds total_alpha ({total_alpha})")
    return out


def fit_neutral_covariance(neutral_states: np.ndarray, *, shrinkage: float = 0.05, pca_rank: int | None = None) -> dict[str, Any]:
    """Fit regularized neutral-English mean & covariance Sigma_lambda = (1-lam) Sigma + lam * (tr/D) I."""
    x = np.asarray(neutral_states, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D neutral_states (N>=2, D), got {x.shape}")
    n, d = x.shape
    mu = np.mean(x, axis=0)
    xc = x - mu[None, :]
    cov = (xc.T @ xc) / float(max(n - 1, 1))
    tr_d, lam = float(np.trace(cov)) / float(d), min(max(float(shrinkage), 1e-4), 0.99)
    cov_reg = (1.0 - lam) * cov + lam * tr_d * np.eye(d, dtype=np.float64)
    out: dict[str, Any] = {"mean": mu, "cov": cov_reg, "shrinkage": lam, "trace_per_dim": tr_d, "n_tokens": n, "d_model": d}
    if pca_rank is not None:
        ev, evec = np.linalg.eigh(0.5 * (cov_reg + cov_reg.T))
        order = np.argsort(-ev)
        k = min(int(pca_rank), d)
        out.update({"top_eigvals": ev[order[:k]], "top_eigvecs": evec[:, order[:k]], "tail_eigval": float(np.mean(ev[order[k:]])) if k < d else float(ev[order[-1]])})
    return out


def build_covector_whitener(read_basis: np.ndarray, neutral_mean: np.ndarray, neutral_cov: np.ndarray, *, jitter: float = 0.0) -> dict[str, Any]:
    """Build covector whitener for read matrix P (D, r).

    For `jitter=0.0` and full-column-rank `P`, `E(h) = a^T (P^T Sigma P)^{-1} a` is exact GL(r) basis-gauge invariant;
    positive `jitter` adds coordinate regularization `jitter * mean(diag(K)) * I` for ill-conditioned inputs.
    """
    p = np.asarray(read_basis, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"Expected 2D read_basis (D, r), got {p.shape}")
    d, r = p.shape
    mu, sig = np.asarray(neutral_mean, dtype=np.float64).reshape(d), np.asarray(neutral_cov, dtype=np.float64)
    if sig.shape != (d, d):
        raise ValueError(f"neutral_cov shape {sig.shape} != ({d}, {d})")
    k_mat = p.T @ sig @ p
    k_sym = 0.5 * (k_mat + k_mat.T)
    diag_scale = max(float(np.mean(np.diag(k_sym))), 1e-12)
    k_reg = k_sym + float(jitter) * diag_scale * np.eye(r, dtype=np.float64) if jitter > 0.0 else k_sym
    try:
        chol = np.linalg.cholesky(k_reg)
    except np.linalg.LinAlgError:
        k_reg = k_sym + max(float(jitter), 1e-8) * diag_scale * np.eye(r, dtype=np.float64)
        chol = np.linalg.cholesky(k_reg)
    return {
        "inv_chol": np.linalg.solve(chol, np.eye(r, dtype=np.float64)), "proj_mean": p.T @ mu,
        "rank": r, "packed_fp16_bytes": int((r * (r + 1) // 2 + r) * 2), "cond_k": round(float(np.linalg.cond(k_reg)), 3),
    }


def covector_whitened_energy(states: np.ndarray, read_basis: np.ndarray, inv_chol: np.ndarray, proj_mean: np.ndarray) -> np.ndarray:
    """Compute exact per-token standardized covector energy E(h_t) = ||L^{-1}(P^T h_t - m_p)||^2."""
    h = np.asarray(states, dtype=np.float64)
    h = h[None, :] if h.ndim == 1 else h
    a = (h @ np.asarray(read_basis, dtype=np.float64)) - np.asarray(proj_mean, dtype=np.float64)[None, :]
    w = a @ np.asarray(inv_chol, dtype=np.float64).T
    return np.sum(w * w, axis=1)


def rank_matched_z_from_quadratic(energies: np.ndarray, rank_eff: float) -> np.ndarray:
    """Wilson-Hilferty cube-root chi-square -> N(0, 1) transform equalizing arbitrary ranks r_i."""
    r = max(float(rank_eff), 1.0)
    e = np.maximum(np.asarray(energies, dtype=np.float64), 0.0)
    c = 2.0 / (9.0 * r)
    return ((e / r) ** (1.0 / 3.0) - (1.0 - c)) / math.sqrt(c)


def pairwise_residual_operator(
    u_i: np.ndarray,
    u_j: np.ndarray,
    *,
    whitener_sqrt_cov: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build Astra's soft residual discriminative operator A_{i|j} = Pi_i (I - Pi_j) Pi_i.

    If `whitener_sqrt_cov` (Sigma^{1/2}) is supplied, orthonormalizes both subspaces inside the
    whitened covector metric `col(Sigma^{1/2} P_i)` so directions shared with competitor j are
    weighted by sin^2(theta_k) in exact neutral-whitened coordinates!
    """
    ui = np.asarray(u_i, dtype=np.float64)
    uj = np.asarray(u_j, dtype=np.float64)
    if whitener_sqrt_cov is not None:
        ui = whitener_sqrt_cov @ ui
        uj = whitener_sqrt_cov @ uj
    qi, _ = np.linalg.qr(ui)
    qj, _ = np.linalg.qr(uj)
    cross = qi.T @ qj  # [r_i, r_j]
    # In qi coordinates: M_{i|j} = I - cross @ cross^T (eigenvalues = sin^2(theta_k) in [0, 1]!)
    m_ij = np.eye(qi.shape[1], dtype=np.float64) - cross @ cross.T
    m_ij = 0.5 * (m_ij + m_ij.T)
    ev = np.clip(np.linalg.eigvalsh(m_ij), 0.0, 1.0)
    tr1 = float(np.sum(ev))
    tr2 = float(np.sum(ev * ev))
    return {
        "q_i": qi,
        "m_ij": m_ij,
        "tr_a": tr1,
        "tr_a2": tr2,
        "mean_sin2": round(tr1 / max(qi.shape[1], 1), 6),
        "eff_df": round((tr1 * tr1) / max(tr2, 1e-18), 4),
    }


def pairwise_residual_rerank(
    z_whitened: np.ndarray,
    u_i: np.ndarray,
    u_j: np.ndarray,
    *,
    whitener_sqrt_cov: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute zero-training pairwise residual log-ratio L_{ij} (>0 favors i, <0 favors j) on whitened z (T, D)."""
    z = np.asarray(z_whitened, dtype=np.float64)
    if z.ndim == 1:
        z = z[None, :]
    op_ij = pairwise_residual_operator(u_i, u_j, whitener_sqrt_cov=whitener_sqrt_cov)
    op_ji = pairwise_residual_operator(u_j, u_i, whitener_sqrt_cov=whitener_sqrt_cov)

    ci = z @ op_ij["q_i"]
    e_ij = float(np.mean(np.sum((ci @ op_ij["m_ij"]) * ci, axis=1)))
    cj = z @ op_ji["q_i"]
    e_ji = float(np.mean(np.sum((cj @ op_ji["m_ij"]) * cj, axis=1)))

    s_ij = (e_ij - op_ij["tr_a"]) / math.sqrt(max(2.0 * op_ij["tr_a2"], 1e-12))
    s_ji = (e_ji - op_ji["tr_a"]) / math.sqrt(max(2.0 * op_ji["tr_a2"], 1e-12))
    return {
        "l_ij": round(float(s_ij - s_ji), 6),
        "s_i_given_j": round(float(s_ij), 6),
        "s_j_given_i": round(float(s_ji), 6),
        "e_i_given_j": round(e_ij, 6),
        "e_j_given_i": round(e_ji, 6),
        "mean_sin2_ij": op_ij["mean_sin2"],
    }


def weber_fechner_surge(values: np.ndarray, mean: float, p95: float) -> float:
    """Bounded log-compressed excess over neutral p95: mean(log1p(max(v - p95, 0) / scale))."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    scale = max(float(p95) - float(mean), abs(float(mean)), 1e-5)
    return float(np.mean(np.log1p(np.maximum(arr - float(p95), 0.0) / scale)))


def update_library_null_max(
    running_max: np.ndarray | None,
    new_expert_cal_scores: np.ndarray,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, float]:
    """O(n_cal) hot-plug empirical library-maximum tracker: m_j' = max(m_j, S_new(x_j))."""
    s_new = np.asarray(new_expert_cal_scores, dtype=np.float64).reshape(-1)
    if s_new.size == 0:
        raise ValueError("new_expert_cal_scores must be non-empty")
    if running_max is not None:
        rm = np.asarray(running_max, dtype=np.float64).reshape(-1)
        if rm.shape != s_new.shape:
            raise ValueError(f"running_max length {rm.size} != new_expert_cal_scores length {s_new.size}")
        updated = np.maximum(rm, s_new)
    else:
        updated = s_new.copy()
    q_lvl = min(max(1.0 - float(alpha), 0.0), 1.0)
    n = updated.size
    idx = min(n - 1, max(0, int(math.ceil(q_lvl * (n + 1))) - 1))
    thr = float(np.sort(updated)[idx])
    return updated, thr


def build_whitened_peeled_projector(b_core: np.ndarray, neutral_cov: np.ndarray) -> dict[str, Any]:
    """Build consistent whitened-peeled core coordinates using rank-revealing SVD: Q_B = orth(Sigma^{1/2} B_core)."""
    b = np.asarray(b_core, dtype=np.float64)
    sig = np.asarray(neutral_cov, dtype=np.float64)
    d = int(b.shape[0])
    ev, evec = np.linalg.eigh(0.5 * (sig + sig.T))
    ev = np.maximum(ev, 1e-12)
    sqrt_cov = (evec * np.sqrt(ev)[None, :]) @ evec.T
    inv_sqrt_cov = (evec / np.sqrt(ev)[None, :]) @ evec.T
    u_b, s_b, _ = np.linalg.svd(sqrt_cov @ b, full_matrices=False) if b.shape[1] > 0 else (np.zeros((d, 0)), np.zeros((0,)), None)
    r_b = int(np.sum(s_b > 1e-10 * float(s_b[0]))) if (s_b.size and s_b[0] > 0.0) else 0
    q_b = np.ascontiguousarray(u_b[:, :r_b]) if r_b > 0 else np.zeros((d, 0), dtype=np.float64)
    return {
        "sqrt_cov": sqrt_cov, "inv_sqrt_cov": inv_sqrt_cov, "q_b": q_b,
        "d_model": d, "r_core": r_b, "d_peel": max(1, d - r_b),
    }


def peeled_whitened_basis(read_basis: np.ndarray, sqrt_cov: np.ndarray, q_b: np.ndarray) -> dict[str, Any]:
    """Map read basis U_i into consistent whitened-peeled space Q~_i = orth((I - Q_B Q_B^T) Sigma^{1/2} U_i).

    Scale-invariant for arbitrary nonzero U_i scaling; preserves `rank_kept == 0` when U_i lies in core.
    """
    u = np.asarray(read_basis, dtype=np.float64)
    w_raw = sqrt_cov @ u
    u_raw, s_raw, _ = np.linalg.svd(w_raw, full_matrices=False) if w_raw.shape[1] > 0 else (np.zeros((w_raw.shape[0], 0)), np.zeros((0,)), None)
    r_raw = int(np.sum(s_raw > 1e-10 * float(s_raw[0]))) if (s_raw.size and s_raw[0] > 0.0) else 0
    if r_raw == 0:
        return {"q_peeled": np.zeros((w_raw.shape[0], 0), dtype=np.float64), "core_leakage_frac": 0.0, "rank_kept": 0}
    q_raw = u_raw[:, :r_raw]
    leak = float(np.sum((q_b.T @ q_raw) ** 2)) / float(r_raw) if q_b.shape[1] > 0 else 0.0
    w_peel = (w_raw - q_b @ (q_b.T @ w_raw)) if q_b.shape[1] > 0 else w_raw
    u_svd, s_svd, _ = np.linalg.svd(w_peel, full_matrices=False)
    r_keep = int(np.sum(s_svd > 1e-10 * float(s_raw[0]))) if s_svd.size else 0
    return {
        "q_peeled": np.ascontiguousarray(u_svd[:, :r_keep]) if r_keep > 0 else np.zeros((w_raw.shape[0], 0), dtype=np.float64),
        "core_leakage_frac": round(float(np.clip(leak, 0.0, 1.0)), 6),
        "rank_kept": r_keep,
    }


def shortlist_exclusive_novelty(
    z_peeled: np.ndarray,
    q_winner: np.ndarray,
    q_peers: Sequence[np.ndarray],
    *,
    d_peel: int | None = None,
    mode: str = "soft",
    trace_floor: float = 0.5,
) -> dict[str, float]:
    """Compute Stage-2 O(1) shortlist-exclusive novelty metrics in consistent whitened-peeled coordinates."""
    z = np.asarray(z_peeled, dtype=np.float64)
    if z.ndim == 1:
        z = z[None, :]
    qw = np.asarray(q_winner, dtype=np.float64)
    if qw.ndim != 2 or qw.shape[1] == 0:
        return {"tr_a": 0.0, "eff_df": 0.0, "conc_peel": 0.0, "s_excl_wh": 0.0, "s_excl_wh_c05": 0.0, "norm_excl_rayleigh": 0.0}
    d_eff = int(d_peel) if d_peel is not None else int(z.shape[1])
    e_peel_tot = float(np.sum(z * z))
    e_win_tok = np.sum((z @ qw) ** 2, axis=1)
    conc = float(np.sum(e_win_tok)) / max(e_peel_tot, 1e-12)

    if q_peers:
        p_cat = np.hstack([np.asarray(p, dtype=np.float64) for p in q_peers])
        u_s, s_s, _ = np.linalg.svd(p_cat, full_matrices=False)
        r_s = int(np.sum(s_s > 1e-10 * max(float(s_s[0]), 1.0))) if s_s.size else 0
        q_s = u_s[:, :r_s]
    else:
        q_s = np.zeros((qw.shape[0], 0), dtype=np.float64)

    if mode == "strict" and q_s.shape[1] > 0:
        rem = qw - q_s @ (q_s.T @ qw)
        u_r, s_r, _ = np.linalg.svd(rem, full_matrices=False)
        keep = s_r > 1e-6
        tr1 = float(np.sum(s_r[keep] ** 2))
        tr2 = float(np.sum(s_r[keep] ** 4))
        if tr1 < float(trace_floor) or not np.any(keep):
            return {"tr_a": round(tr1, 6), "eff_df": 0.0, "conc_peel": round(conc, 6), "s_excl_wh": 0.0, "s_excl_wh_c05": 0.0, "norm_excl_rayleigh": 0.0}
        q_ex = u_r[:, keep]
        w_sq = s_r[keep] ** 2
        e_tok = np.sum(((z @ q_ex) ** 2) * w_sq[None, :], axis=1)
    else:
        cross = qw.T @ q_s if q_s.shape[1] > 0 else np.zeros((qw.shape[1], 0), dtype=np.float64)
        m_mat = np.eye(qw.shape[1], dtype=np.float64) - (cross @ cross.T if cross.size else 0.0)
        m_mat = 0.5 * (m_mat + m_mat.T)
        ev = np.clip(np.linalg.eigvalsh(m_mat), 0.0, 1.0)
        tr1, tr2 = float(np.sum(ev)), float(np.sum(ev * ev))
        if tr1 < float(trace_floor):
            return {"tr_a": round(tr1, 6), "eff_df": 0.0, "conc_peel": round(conc, 6), "s_excl_wh": 0.0, "s_excl_wh_c05": 0.0, "norm_excl_rayleigh": 0.0}
        c_proj = z @ qw
        e_tok = np.maximum(np.sum((c_proj @ m_mat) * c_proj, axis=1), 0.0)

    eff_df = (tr1 * tr1) / max(tr2, 1e-12)
    s_wh = float(np.mean(rank_matched_z_from_quadratic(e_tok * (tr1 / max(tr2, 1e-12)), eff_df)))
    norm_r = (float(d_eff) / max(tr1, 1e-12)) * (float(np.sum(e_tok)) / max(e_peel_tot, 1e-12))
    return {
        "tr_a": round(tr1, 6),
        "eff_df": round(eff_df, 4),
        "conc_peel": round(conc, 6),
        "s_excl_wh": round(s_wh, 6),
        "s_excl_wh_c05": round(s_wh * math.sqrt(max(conc, 0.0)), 6),
        "norm_excl_rayleigh": round(norm_r, 6),
    }


def fit_neutral_pca_keyspace(neutral_cov: np.ndarray, b_core: np.ndarray, *, d_key: int = 128) -> dict[str, Any]:
    """Fit zero-domain-data compact PCA keyspace on leading d_key modes of (I - B B^T) Sigma (I - B B^T)."""
    sig = np.asarray(neutral_cov, dtype=np.float64)
    b = np.asarray(b_core, dtype=np.float64)
    d = int(sig.shape[0])
    p_orth = np.eye(d, dtype=np.float64) - b @ b.T
    cov_p = p_orth @ sig @ p_orth
    ev, evec = np.linalg.eigh(0.5 * (cov_p + cov_p.T))
    order = np.argsort(-ev)
    k = min(int(d_key), max(1, d - int(b.shape[1])))
    lam = np.maximum(ev[order[:k]], 1e-12)
    u_pca = evec[:, order[:k]]
    return {
        "u_pca": u_pca,
        "lam_pca": lam,
        "query_proj": u_pca / np.sqrt(lam)[None, :],
        "d_key": k,
        "var_captured_frac": round(float(np.sum(lam) / max(float(np.sum(np.maximum(ev, 0.0))), 1e-12)), 6),
    }


def build_compact_pca_keys(read_basis: np.ndarray, u_pca: np.ndarray, lam_pca: np.ndarray, *, r_key: int = 8) -> np.ndarray:
    """Build library-independent compact subspace keys K_i (d_key, r_eff) in whitened neutral-PCA space."""
    p = np.asarray(read_basis, dtype=np.float64)
    u = np.asarray(u_pca, dtype=np.float64)
    lam = np.maximum(np.asarray(lam_pca, dtype=np.float64).reshape(-1), 1e-12)
    if p.shape[1] == 0 or u.shape[1] == 0:
        return np.zeros((u.shape[1], 0), dtype=np.float32)
    proj = np.sqrt(lam)[:, None] * (u.T @ p)
    uk, sk, _ = np.linalg.svd(proj, full_matrices=False)
    nr = int(np.sum(sk > 1e-10 * float(sk[0]))) if (sk.size and sk[0] > 0.0) else 0
    rk = min(max(0, int(r_key)), nr, int(uk.shape[1]))
    return np.ascontiguousarray(uk[:, :rk], dtype=np.float32) if rk > 0 else np.zeros((u.shape[1], 0), dtype=np.float32)
