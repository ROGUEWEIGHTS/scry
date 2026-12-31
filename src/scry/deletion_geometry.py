# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 zero-data deletion geometry (`differential_rollback_scores`, `rollback_budget_audit`, `swiglu_stein_inhibition_scores`, `select_topk_delete_mask`, `mag_matched_shuffle_mask`, `paper_eq8_init_logits`, `mask_trajectory_forensics`, `sparse_deletion_spectrum`) for analyzing and predicting sparse SwiGLU weight deletions.
"""Pure-CPU FP64 zero-data geometry for sparse SwiGLU weight deletion and inhibition discovery."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _exact_svdvals_fast(mat: np.ndarray) -> np.ndarray:
    m, n = mat.shape
    if min(m, n) <= 256:
        return np.linalg.svd(mat, compute_uv=False)
    gram = (mat @ mat.T) if m <= n else (mat.T @ mat)
    gram = 0.5 * (gram + gram.T)
    ev = np.linalg.eigvalsh(gram)
    return np.sqrt(np.maximum(ev[::-1], 0.0))


def _matrix_spectral_summary(dw: np.ndarray) -> dict[str, float]:
    frob = float(np.linalg.norm(dw))
    if dw.ndim != 2 or min(dw.shape) < 1 or frob <= 1e-18:
        return {"frob": round(frob, 6), "smax": 0.0, "stable_rank": 0.0, "erank": 0.0, "top16_e": 0.0}
    if min(dw.shape) == 1:
        return {"frob": round(frob, 6), "smax": round(frob, 6), "stable_rank": 1.0, "erank": 1.0, "top16_e": 1.0}
    sv = _exact_svdvals_fast(dw)
    s2 = sv * sv
    tot = max(float(np.sum(s2)), 1e-24)
    p = s2 / tot
    p_nz = p[p > 1e-24]
    erank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
    smax = float(sv[0])
    srank = (frob / max(smax, 1e-18)) ** 2
    return {
        "frob": round(frob, 6),
        "smax": round(smax, 6),
        "stable_rank": round(srank, 2),
        "erank": round(erank, 2),
        "top16_e": round(float(np.sum(s2[:16]) / tot), 6),
    }


def differential_rollback_scores(w_a: np.ndarray, w_b: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Exact squared-distance reduction to `w_a` from deleting each entry of `w_b`: `S_ij = b^2 - 2ab`."""
    a = np.asarray(w_a, dtype=np.float64)
    b = np.asarray(w_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    scores = b * (b - 2.0 * a)
    drift_sq = float(np.sum((b - a) ** 2))
    pos = scores > 0.0
    max_rec_sq = float(np.sum(scores[pos])) if np.any(pos) else 0.0
    stats = {
        "n_total": int(scores.size),
        "n_positive": int(np.sum(pos)),
        "pos_frac": round(float(np.mean(pos)) if scores.size > 0 else 0.0, 6),
        "total_drift_sq": round(drift_sq, 6),
        "max_recoverable_sq": round(max_rec_sq, 6),
        "max_recoverable_frac": round(max_rec_sq / max(drift_sq, 1e-24) if drift_sq > 1e-24 else 0.0, 6),
    }
    return scores, stats


def select_topk_delete_mask(scores: np.ndarray, k: int, *, positive_only: bool = True) -> np.ndarray:
    """Return boolean deletion mask (`True` = delete) for the top-`k` entries of `scores`."""
    flat = np.asarray(scores, dtype=np.float64).ravel()
    n = flat.size
    mask = np.zeros(n, dtype=bool)
    k_eff = max(0, min(int(k), n))
    if k_eff == 0:
        return mask.reshape(scores.shape)
    if positive_only:
        pos_idx = np.flatnonzero(flat > 0.0)
        if pos_idx.size == 0:
            return mask.reshape(scores.shape)
        if pos_idx.size <= k_eff:
            mask[pos_idx] = True
            return mask.reshape(scores.shape)
        pos_vals = flat[pos_idx]
        part = np.argpartition(pos_vals, pos_vals.size - k_eff)[-k_eff:]
        mask[pos_idx[part]] = True
        return mask.reshape(scores.shape)
    if k_eff >= n:
        mask[:] = True
        return mask.reshape(scores.shape)
    part = np.argpartition(flat, n - k_eff)[-k_eff:]
    mask[part] = True
    return mask.reshape(scores.shape)


def mag_matched_shuffle_mask(
    w: np.ndarray,
    deleted_mask: np.ndarray,
    *,
    n_bins: int = 32,
    seed: int = 0,
) -> np.ndarray:
    """Draw a random deletion mask matching the exact deletion count inside every `|w|` quantile bin."""
    abs_w = np.abs(np.asarray(w, dtype=np.float64)).ravel()
    dm = np.asarray(deleted_mask, dtype=bool).ravel()
    if abs_w.size != dm.size:
        raise ValueError(f"Size mismatch: {abs_w.size} vs {dm.size}")
    n_del = int(np.sum(dm))
    out = np.zeros(abs_w.size, dtype=bool)
    if n_del == 0:
        return out.reshape(w.shape)
    qs = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    if abs_w.size >= 2000:
        qs = np.unique(np.concatenate([qs, np.array([0.95, 0.975, 0.99, 0.995, 0.998])]))
    edges = np.quantile(abs_w, qs)
    edges[0] = -1.0
    edges[-1] = float(np.max(abs_w)) + 1.0
    n_eff_bins = len(edges) - 1
    bin_ids = np.clip(np.searchsorted(edges[1:-1], abs_w, side="right"), 0, n_eff_bins - 1)
    rng = np.random.default_rng(int(seed))
    for b in range(n_eff_bins):
        idx = np.flatnonzero(bin_ids == b)
        cnt = int(np.sum(dm[idx]))
        if cnt > 0:
            chosen = rng.choice(idx, size=min(cnt, idx.size), replace=False)
            out[chosen] = True
    return out.reshape(w.shape)


def rollback_budget_audit(
    w_a: np.ndarray,
    w_b: np.ndarray,
    k: int,
    *,
    n_mag_bins: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare exact squared-drift recovery at budget `k` against random, magnitude-matched, and |dw| controls."""
    a = np.asarray(w_a, dtype=np.float64)
    b = np.asarray(w_b, dtype=np.float64)
    scores, base_stats = differential_rollback_scores(a, b)
    drift_sq = max(float(np.sum((b - a) ** 2)), 1e-24)
    m_opt = select_topk_delete_mask(scores, k, positive_only=True)
    k_eff = int(np.sum(m_opt))

    rng = np.random.default_rng(int(seed))
    m_rand = np.zeros(b.size, dtype=bool)
    if k_eff > 0:
        m_rand[rng.choice(b.size, size=k_eff, replace=False)] = True
    m_rand = m_rand.reshape(b.shape)
    m_mag = mag_matched_shuffle_mask(b, m_opt, n_bins=n_mag_bins, seed=int(seed) + 1)
    m_abs_dw = select_topk_delete_mask(np.abs(b - a), k_eff, positive_only=False)
    m_small_b = select_topk_delete_mask(-np.abs(b), k_eff, positive_only=False)
    m_large_b = select_topk_delete_mask(np.abs(b), k_eff, positive_only=False)

    def _eval_mask(mask: np.ndarray) -> dict[str, float]:
        rec_sq = float(np.sum(scores[mask])) if np.any(mask) else 0.0
        del_energy = float(np.sum((b[mask]) ** 2)) if np.any(mask) else 0.0
        return {
            "n_deleted": int(np.sum(mask)),
            "recovered_sq": round(rec_sq, 6),
            "recovered_frac": round(rec_sq / drift_sq, 6),
            "deleted_weight_energy": round(del_energy, 6),
            "pos_hit_rate": round(float(np.mean(scores[mask] > 0.0)) if np.any(mask) else 0.0, 5),
        }

    return {
        "base": base_stats,
        "budget_requested": int(k),
        "budget_effective": k_eff,
        "budget_frac": round(k_eff / max(1, b.size), 6),
        "methods": {
            "static_rollback_S": _eval_mask(m_opt),
            "ctrl_random": _eval_mask(m_rand),
            "ctrl_mag_matched": _eval_mask(m_mag),
            "ctrl_largest_abs_dw": _eval_mask(m_abs_dw),
            "ctrl_smallest_abs_b": _eval_mask(m_small_b),
            "ctrl_largest_abs_b": _eval_mask(m_large_b),
        },
    }


def swiglu_stein_inhibition_scores(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    target_vec: np.ndarray,
    *,
    cov: np.ndarray | None = None,
    normalize_down: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Exact zero-data Stein's Lemma score for deleting `w_gate[r, j]` on `E[target_vec^T SwiGLU(x)]`.

    Because `E[SiLU'(z)] = 1/2` identically for any symmetric zero-mean `z`, for `x ~ N(0, Sigma)`:
      `E[t^T W_down (SiLU(W_gate x) * (W_up x))] = 0.5 * sum_{r, j} (t^T w_down[:, r]) * g_{r,j} * (Sigma u_r)_j`.
    Positive scores identify gate connections whose deletion reduces the expected write onto `target_vec`.
    Strictly invariant to SwiGLU `(u_r, w_down[:, r]) -> (a u_r, a^-1 w_down[:, r])` rescaling and coordinate sign flips
    (when `normalize_down=True`, normalizes the gauge-invariant pair `||u_r|| * ||w_down[:, r]||` instead of `||w_down[:, r]||` alone so scale invariance is preserved!).
    """
    g = np.asarray(w_gate, dtype=np.float64)
    u = np.asarray(w_up, dtype=np.float64)
    d = np.asarray(w_down, dtype=np.float64)
    t = np.asarray(target_vec, dtype=np.float64).ravel()
    if g.shape != u.shape or d.shape != (g.shape[1], g.shape[0]) or t.shape != (g.shape[1],):
        raise ValueError(f"Incompatible shapes: gate={g.shape}, up={u.shape}, down={d.shape}, target={t.shape}")

    row_proj = t @ d  # (d_ff,)
    if normalize_down:
        # Divide by ||d_r|| * ||u_r|| so (u -> a*u, d -> d/a) remains strictly invariant!
        dn_un = np.maximum(np.linalg.norm(d, axis=0) * np.linalg.norm(u, axis=1), 1e-30)
        row_proj = row_proj / dn_un
    u_eff = u if cov is None else (u @ np.asarray(cov, dtype=np.float64).T)
    scores = 0.5 * row_proj[:, None] * g * u_eff

    neuron_total = np.sum(scores, axis=1)
    tot_write = float(np.sum(neuron_total))
    pos_sum = float(np.sum(scores[scores > 0.0])) if scores.size else 0.0
    neg_sum = float(np.sum(scores[scores < 0.0])) if scores.size else 0.0
    stats = {
        "expected_total_write": round(tot_write, 6), "pos_entry_sum": round(pos_sum, 6), "neg_entry_sum": round(neg_sum, 6),
        "pos_entry_frac": round(float(np.mean(scores > 0.0)) if scores.size else 0.0, 6),
        "pos_neuron_frac": round(float(np.mean(neuron_total > 0.0)) if neuron_total.size else 0.0, 6),
        "max_entry_score": round(float(np.max(scores)) if scores.size else 0.0, 6),
        "min_entry_score": round(float(np.min(scores)) if scores.size else 0.0, 6),
    }
    return scores, stats


def paper_eq8_init_logits(
    importance_scores: np.ndarray,
    *,
    eta: float = 1.0 / 2048.0,
    mu: float = 0.03,
    sigma: float = 0.01,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Lu et al. Eq. 8 noisy mask initialization: bottom-`eta` gets `-mu`, rest `+mu`, plus `N(0, sigma^2)`."""
    imp = np.asarray(importance_scores, dtype=np.float64)
    n = imp.size
    k_low = max(1, int(round(float(eta) * n)))
    low_mask = select_topk_delete_mask(-imp, k_low, positive_only=False)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=imp.shape) if float(sigma) > 0.0 else np.zeros(imp.shape, dtype=np.float64)
    logits = np.where(low_mask, -float(mu), +float(mu)) + noise
    del_mask = logits <= 0.0
    n_del = int(np.sum(del_mask))
    n_from_keep = int(np.sum(del_mask & (~low_mask)))
    n_from_low = int(np.sum(del_mask & low_mask))

    p_flip = _normal_cdf(-float(mu) / max(float(sigma), 1e-12)) if float(sigma) > 0.0 else 0.0
    q_theory = float(eta) * (1.0 - p_flip) + (1.0 - float(eta)) * p_flip
    keep_share_theory = ((1.0 - float(eta)) * p_flip / q_theory) if q_theory > 0.0 else 0.0
    stats = {
        "n_total": int(n),
        "n_nominal_low": int(k_low),
        "n_deleted": n_del,
        "deleted_frac": round(n_del / max(1, n), 6),
        "deleted_from_keep": n_from_keep,
        "deleted_from_low": n_from_low,
        "from_keep_share": round(n_from_keep / max(1, n_del), 6),
        "theory_deleted_frac": round(q_theory, 6),
        "theory_from_keep_share": round(keep_share_theory, 6),
    }
    return logits, stats


def mask_trajectory_forensics(
    del_init: np.ndarray,
    del_final: np.ndarray,
    *,
    del_final_other_seed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit step-0 vs final deletion mask turnover (retained, restored, newly deleted, neuron overlap)."""
    m0 = np.asarray(del_init, dtype=bool)
    m1 = np.asarray(del_final, dtype=bool)
    if m0.shape != m1.shape:
        raise ValueError(f"Shape mismatch: {m0.shape} vs {m1.shape}")
    retained = m0 & m1
    restored = m0 & (~m1)
    newly_del = (~m0) & m1
    union_c = int(np.sum(m0 | m1))
    out: dict[str, Any] = {
        "n_init": int(np.sum(m0)),
        "n_final": int(np.sum(m1)),
        "n_retained": int(np.sum(retained)),
        "n_restored": int(np.sum(restored)),
        "n_newly_deleted": int(np.sum(newly_del)),
        "coord_jaccard_init_final": round(int(np.sum(retained)) / max(1, union_c), 6),
        "retained_frac_of_init": round(int(np.sum(retained)) / max(1, int(np.sum(m0))), 6),
        "new_frac_of_final": round(int(np.sum(newly_del)) / max(1, int(np.sum(m1))), 6),
    }
    if m1.ndim == 2:
        r0 = np.sum(m0, axis=1)
        r1 = np.sum(m1, axis=1)
        r_new = np.sum(newly_del, axis=1)
        out["active_neurons_final"] = int(np.sum(r1 > 0))
        out["active_neurons_new"] = int(np.sum(r_new > 0))
        out["max_deletions_in_one_neuron"] = int(np.max(r1)) if r1.size else 0
        if del_final_other_seed is not None:
            m2 = np.asarray(del_final_other_seed, dtype=bool)
            r2 = np.sum(m2, axis=1)
            inter_c = int(np.sum(m1 & m2))
            union_12 = int(np.sum(m1 | m2))
            n1_set = r1 > 0
            n2_set = r2 > 0
            denom = float(np.linalg.norm(r1 - np.mean(r1)) * np.linalg.norm(r2 - np.mean(r2)))
            row_corr = float(np.sum((r1 - np.mean(r1)) * (r2 - np.mean(r2))) / denom) if denom > 1e-12 else 0.0
            out["cross_seed_coord_jaccard"] = round(inter_c / max(1, union_12), 6)
            out["cross_seed_neuron_jaccard"] = round(int(np.sum(n1_set & n2_set)) / max(1, int(np.sum(n1_set | n2_set))), 6)
            out["cross_seed_neuron_count_corr"] = round(row_corr, 6)
    return out


def sparse_deletion_spectrum(
    w: np.ndarray,
    deleted_mask: np.ndarray,
    *,
    n_mag_bins: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare SVD stable rank / top-16 energy of `-W * deleted_mask` against matched random sparse controls."""
    wf = np.asarray(w, dtype=np.float64)
    dm = np.asarray(deleted_mask, dtype=bool)
    k = int(np.sum(dm))
    rng = np.random.default_rng(int(seed))
    rand_m = np.zeros(wf.size, dtype=bool)
    if k > 0:
        rand_m[rng.choice(wf.size, size=k, replace=False)] = True
    rand_m = rand_m.reshape(wf.shape)
    mag_m = mag_matched_shuffle_mask(wf, dm, n_bins=n_mag_bins, seed=int(seed) + 1)
    return {
        "n_deleted": k,
        "deleted_frac": round(k / max(1, wf.size), 6),
        "target_mask": _matrix_spectral_summary(np.where(dm, -wf, 0.0)),
        "ctrl_uniform_random": _matrix_spectral_summary(np.where(rand_m, -wf, 0.0)),
        "ctrl_mag_matched": _matrix_spectral_summary(np.where(mag_m, -wf, 0.0)),
    }
