# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 mechanistic diagnostics for query-aware attention reuse (`partition_distant_chunks`, `build_chunk_summaries`, `recombine_exact_chunks`, `analyze_chunk_reuse_step`, `summarize_layer_reuse_steps`, `evaluate_layer_reuse_predictors`) computing exact missed log-mass `log E_p[exp(delta)] - E_p[delta]`, `0.5 * Var_p(delta)`, `Cov_p(v, delta)`, winner-miss rate, Softmax1-exact chunk recombination, and held-out layer predictor controls.
"""Pure-CPU FP64 mechanistic diagnostics for looped attention reuse (ROLM)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _expand_gqa_head(arr: np.ndarray, n_q: int) -> np.ndarray:
    h_kv = int(arr.shape[0])
    if h_kv == n_q:
        return arr
    if h_kv <= 0 or n_q % h_kv != 0:
        raise ValueError(f"n_q ({n_q}) must be divisible by n_kv ({h_kv})")
    return np.repeat(arr, n_q // h_kv, axis=0)


def _normalize_sink(sink_logit: Any, n_q: int) -> np.ndarray | None:
    if sink_logit is None:
        return None
    s = np.asarray(sink_logit, dtype=np.float64).reshape(-1)
    if s.size == 1:
        return np.full((n_q,), float(s[0]), dtype=np.float64)
    if s.size != n_q:
        raise ValueError(f"sink_logit size ({s.size}) must be 1 or n_q ({n_q})")
    return s


def _near_partition(
    q_f: np.ndarray, k_near: np.ndarray | None, v_near: np.ndarray | None, sc: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if k_near is None or v_near is None or int(np.asarray(k_near).shape[1]) == 0:
        return None, None
    n_q = int(q_f.shape[0])
    kn = _expand_gqa_head(np.asarray(k_near, dtype=np.float64), n_q)
    vn = _expand_gqa_head(np.asarray(v_near, dtype=np.float64), n_q)
    sn = np.einsum("hld,hd->hl", kn, q_f) * sc
    mn = np.max(sn, axis=1, keepdims=True)
    exn = np.exp(sn - mn)
    zn = np.maximum(np.sum(exn, axis=1, keepdims=True), 1e-300)
    return mn[:, 0] + np.log(zn[:, 0]), np.einsum("hl,hld->hd", exn / zn, vn)


def _mix_log_partitions(
    ells: np.ndarray,
    outs: np.ndarray,
    *,
    near_ell: np.ndarray | None = None,
    near_out: np.ndarray | None = None,
    sink_logit: np.ndarray | None = None,
) -> np.ndarray:
    """Exact log-partition recombination of chunk outputs, near output, and single Softmax1 sink."""
    n_q, _, d_v = outs.shape
    terms_ell, terms_out = [ells], [outs]
    if near_ell is not None and near_out is not None:
        terms_ell.append(near_ell[:, None])
        terms_out.append(near_out[:, None, :])
    if sink_logit is not None:
        terms_ell.append(sink_logit[:, None])
        terms_out.append(np.zeros((n_q, 1, d_v), dtype=np.float64))
    all_ell = np.concatenate(terms_ell, axis=1)
    all_out = np.concatenate(terms_out, axis=1)
    m = np.max(all_ell, axis=1, keepdims=True)
    w = np.exp(all_ell - m)
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-300)
    return np.sum(w[:, :, None] * all_out, axis=1)


def partition_distant_chunks(n_distant: int, n_chunks: int) -> list[tuple[int, int]]:
    """Partition `[0, n_distant)` into `min(n_chunks, n_distant)` non-empty contiguous chunks."""
    n_d, g = int(n_distant), int(n_chunks)
    if n_d < 0 or g <= 0:
        raise ValueError(f"Expected n_distant >= 0 and n_chunks > 0, got ({n_d}, {g})")
    if n_d == 0:
        return []
    c = min(n_d, g)
    base, rem = divmod(n_d, c)
    chunks: list[tuple[int, int]] = []
    cur = 0
    for idx in range(c):
        nxt = cur + base + (1 if idx < rem else 0)
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


def build_chunk_summaries(
    q0: np.ndarray,
    k_dist: np.ndarray,
    v_dist: np.ndarray,
    chunks: Sequence[tuple[int, int]],
    *,
    scale: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact ROLM anchor chunk summaries `(ell, o, g, q0)` in FP64."""
    q0_f = np.asarray(q0, dtype=np.float64)
    n_q, d_k = int(q0_f.shape[0]), int(q0_f.shape[1])
    k_f = _expand_gqa_head(np.asarray(k_dist, dtype=np.float64), n_q)
    v_f = _expand_gqa_head(np.asarray(v_dist, dtype=np.float64), n_q)
    d_v = int(v_f.shape[2])
    sc = (1.0 / math.sqrt(d_k)) if scale is None else float(scale)
    n_c = len(chunks)
    ell = np.empty((n_q, n_c), dtype=np.float64)
    o = np.empty((n_q, n_c, d_v), dtype=np.float64)
    g = np.empty((n_q, n_c, d_k), dtype=np.float64)
    for ci, (st, en) in enumerate(chunks):
        if en <= st:
            raise ValueError(f"Empty chunk ({st}, {en})")
        kc, vc = k_f[:, st:en, :], v_f[:, st:en, :]
        scores = np.einsum("hld,hd->hl", kc, q0_f) * sc
        m = np.max(scores, axis=1, keepdims=True)
        ex = np.exp(scores - m)
        z = np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-300)
        p = ex / z
        ell[:, ci] = m[:, 0] + np.log(z[:, 0])
        o[:, ci, :] = np.einsum("hl,hld->hd", p, vc)
        g[:, ci, :] = sc * np.einsum("hl,hld->hd", p, kc)
    return {"ell": ell, "o": o, "g": g, "q0": q0_f}


def recombine_exact_chunks(
    q: np.ndarray,
    k_dist: np.ndarray,
    v_dist: np.ndarray,
    chunks: Sequence[tuple[int, int]],
    *,
    k_near: np.ndarray | None = None,
    v_near: np.ndarray | None = None,
    sink_logit: Any | None = None,
    scale: float | None = None,
) -> np.ndarray:
    """Recombine exact chunk `(ell, o)` + exact near region + single Softmax1 sink (matches dense FP64)."""
    q_f = np.asarray(q, dtype=np.float64)
    n_q, d_k = int(q_f.shape[0]), int(q_f.shape[1])
    sc = (1.0 / math.sqrt(d_k)) if scale is None else float(scale)
    sink = _normalize_sink(sink_logit, n_q)
    near_ell, near_out = _near_partition(q_f, k_near, v_near, sc)
    vd_arr = np.asarray(v_dist)
    d_v = int(vd_arr.shape[2]) if vd_arr.ndim == 3 else (int(np.asarray(v_near).shape[2]) if v_near is not None else d_k)
    if len(chunks) == 0:
        if near_ell is None or near_out is None:
            return np.zeros((n_q, d_v), dtype=np.float64)
        if sink is None:
            return near_out
        return _mix_log_partitions(
            np.empty((n_q, 0), dtype=np.float64),
            np.empty((n_q, 0, d_v), dtype=np.float64),
            near_ell=near_ell, near_out=near_out, sink_logit=sink,
        )
    summ = build_chunk_summaries(q_f, k_dist, v_dist, chunks, scale=sc)
    return _mix_log_partitions(summ["ell"], summ["o"], near_ell=near_ell, near_out=near_out, sink_logit=sink)


def analyze_chunk_reuse_step(
    q0: np.ndarray,
    q: np.ndarray,
    k_dist: np.ndarray,
    v_dist: np.ndarray,
    chunks: Sequence[tuple[int, int]],
    *,
    k_near: np.ndarray | None = None,
    v_near: np.ndarray | None = None,
    sink_logit: Any | None = None,
    scale: float | None = None,
) -> dict[str, Any]:
    """Compute exact FP64 missed log-mass, `0.5*Var_p(delta)`, `Cov_p(v,delta)`, winner miss, and 4-mode errors."""
    q0_f, q_f = np.asarray(q0, dtype=np.float64), np.asarray(q, dtype=np.float64)
    n_q, d_k = int(q0_f.shape[0]), int(q0_f.shape[1])
    sc = (1.0 / math.sqrt(d_k)) if scale is None else float(scale)
    k_f = _expand_gqa_head(np.asarray(k_dist, dtype=np.float64), n_q)
    v_f = _expand_gqa_head(np.asarray(v_dist, dtype=np.float64), n_q)
    d_v, sink, dq, n_c = int(v_f.shape[2]), _normalize_sink(sink_logit, n_q), q_f - q0_f, len(chunks)
    if n_c == 0:
        raise ValueError("chunks must be non-empty for reuse diagnostics")

    ell0 = np.empty((n_q, n_c), dtype=np.float64)
    ell_hat = np.empty((n_q, n_c), dtype=np.float64)
    ell_true = np.empty((n_q, n_c), dtype=np.float64)
    o0 = np.empty((n_q, n_c, d_v), dtype=np.float64)
    o_true = np.empty((n_q, n_c, d_v), dtype=np.float64)
    missed_lm = np.empty((n_q, n_c), dtype=np.float64)
    half_var = np.empty((n_q, n_c), dtype=np.float64)
    cov_norm = np.empty((n_q, n_c), dtype=np.float64)
    exact_drift = np.empty((n_q, n_c), dtype=np.float64)
    taylor_cos = np.full((n_q, n_c), np.nan, dtype=np.float64)

    for ci, (st, en) in enumerate(chunks):
        kc, vc = k_f[:, st:en, :], v_f[:, st:en, :]
        s0 = np.einsum("hld,hd->hl", kc, q0_f) * sc
        m0 = np.max(s0, axis=1, keepdims=True)
        ex0 = np.exp(s0 - m0)
        z0 = np.maximum(np.sum(ex0, axis=1, keepdims=True), 1e-300)
        p0 = ex0 / z0
        ell0[:, ci] = m0[:, 0] + np.log(z0[:, 0])
        o0_c = np.einsum("hl,hld->hd", p0, vc)
        o0[:, ci, :] = o0_c

        delta = np.einsum("hld,hd->hl", kc, dq) * sc
        mean_d = np.sum(p0 * delta, axis=1, keepdims=True)
        dc = delta - mean_d
        # Compute exact updated log-sum-exp directly from s_true = s0 + delta (avoids p0 underflow, Astra P1-09)
        s_true = s0 + delta
        mt_c = np.max(s_true, axis=1, keepdims=True)
        ex_t = np.exp(s_true - mt_c)
        z_t = np.maximum(np.sum(ex_t, axis=1, keepdims=True), 1e-300)
        ell_true[:, ci] = mt_c[:, 0] + np.log(z_t[:, 0])
        ell_hat[:, ci] = ell0[:, ci] + mean_d[:, 0]
        missed_lm[:, ci] = np.maximum(0.0, ell_true[:, ci] - ell_hat[:, ci])
        half_var[:, ci] = 0.5 * np.sum(p0 * dc * dc, axis=1)

        cov_vec = np.einsum("hl,hld->hd", p0 * dc, vc - o0_c[:, None, :])
        cn = np.linalg.norm(cov_vec, axis=1)
        cov_norm[:, ci] = cn

        p_true = ex_t / z_t
        ot_c = np.einsum("hl,hld->hd", p_true, vc)
        o_true[:, ci, :] = ot_c
        diff_vec = ot_c - o0_c
        dn = np.linalg.norm(diff_vec, axis=1)
        exact_drift[:, ci] = dn
        valid = (cn > 1e-12) & (dn > 1e-12)
        if np.any(valid):
            taylor_cos[valid, ci] = np.sum(diff_vec[valid] * cov_vec[valid], axis=1) / (dn[valid] * cn[valid])

    near_ell, near_out = _near_partition(q_f, k_near, v_near, sc)
    mt = np.max(ell_true, axis=1, keepdims=True)
    wt = np.exp(ell_true - mt)
    wt = wt / np.maximum(np.sum(wt, axis=1, keepdims=True), 1e-300)

    c_hat, c_true, h_idx = np.argmax(ell_hat, axis=1), np.argmax(ell_true, axis=1), np.arange(n_q)
    winner_miss = (c_hat != c_true).astype(np.float64)
    winner_gap = np.maximum(0.0, ell_true[h_idx, c_true] - ell_true[h_idx, c_hat])

    y_exact = _mix_log_partitions(ell_true, o_true, near_ell=near_ell, near_out=near_out, sink_logit=sink)
    y_frozen = _mix_log_partitions(ell0, o0, near_ell=near_ell, near_out=near_out, sink_logit=sink)
    y_mass = _mix_log_partitions(ell_hat, o0, near_ell=near_ell, near_out=near_out, sink_logit=sink)

    ell_wo, o_wo = ell0.copy(), o0.copy()
    ell_wo[h_idx, c_hat], o_wo[h_idx, c_hat] = ell_true[h_idx, c_hat], o_true[h_idx, c_hat]
    y_win = _mix_log_partitions(ell_wo, o_wo, near_ell=near_ell, near_out=near_out, sink_logit=sink)

    ell_r, o_r = ell_hat.copy(), o0.copy()
    ell_r[h_idx, c_hat], o_r[h_idx, c_hat] = ell_true[h_idx, c_hat], o_true[h_idx, c_hat]
    y_rolm = _mix_log_partitions(ell_r, o_r, near_ell=near_ell, near_out=near_out, sink_logit=sink)

    y_norm = np.maximum(np.linalg.norm(y_exact, axis=1), 1e-12)
    q0_n, q_n = np.maximum(np.linalg.norm(q0_f, axis=1), 1e-12), np.maximum(np.linalg.norm(q_f, axis=1), 1e-12)
    q_cos, q_rel = np.sum(q0_f * q_f, axis=1) / (q0_n * q_n), np.linalg.norm(dq, axis=1) / q0_n
    mw_missed, mw_hv = np.sum(wt * missed_lm, axis=1), np.sum(wt * half_var, axis=1)
    mw_cov, mw_drift = np.sum(wt * cov_norm, axis=1), np.sum(wt * exact_drift, axis=1)
    valid_cos = taylor_cos[np.isfinite(taylor_cos)]
    rel_rolm = np.linalg.norm(y_rolm - y_exact, axis=1) / y_norm

    return {
        "n_heads": n_q, "n_chunks": n_c,
        "query_cosine_mean": float(np.mean(q_cos)), "query_rel_drift_mean": float(np.mean(q_rel)),
        "missed_log_mass_mean": float(np.mean(missed_lm)), "missed_log_mass_weighted": float(np.mean(mw_missed)),
        "half_var_delta_mean": float(np.mean(half_var)), "half_var_delta_weighted": float(np.mean(mw_hv)),
        "cov_v_delta_norm_mean": float(np.mean(cov_norm)), "cov_v_delta_norm_weighted": float(np.mean(mw_cov)),
        "exact_content_drift_mean": float(np.mean(exact_drift)), "exact_content_drift_weighted": float(np.mean(mw_drift)),
        "content_taylor_cos_mean": float(np.mean(valid_cos)) if valid_cos.size > 0 else None,
        "winner_miss_rate": float(np.mean(winner_miss)), "winner_log_mass_gap_mean": float(np.mean(winner_gap)),
        "rel_err_frozen": float(np.mean(np.linalg.norm(y_frozen - y_exact, axis=1) / y_norm)),
        "rel_err_mass_only": float(np.mean(np.linalg.norm(y_mass - y_exact, axis=1) / y_norm)),
        "rel_err_winner_only": float(np.mean(np.linalg.norm(y_win - y_exact, axis=1) / y_norm)),
        "rel_err_rolm_combined": float(np.mean(rel_rolm)),
        "per_head": {
            "query_cosine": q_cos.tolist(), "missed_log_mass_weighted": mw_missed.tolist(),
            "half_var_delta_weighted": mw_hv.tolist(), "cov_v_delta_norm_weighted": mw_cov.tolist(),
            "winner_miss": winner_miss.tolist(), "rel_err_rolm_combined": rel_rolm.tolist(),
        },
    }


def summarize_layer_reuse_steps(step_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-token/per-loop reuse diagnostics with mean and standard error."""
    if not step_rows:
        raise ValueError("step_rows must be non-empty")
    keys = (
        "query_cosine_mean", "query_rel_drift_mean", "missed_log_mass_mean", "missed_log_mass_weighted",
        "half_var_delta_mean", "half_var_delta_weighted", "cov_v_delta_norm_mean", "cov_v_delta_norm_weighted",
        "exact_content_drift_mean", "exact_content_drift_weighted", "content_taylor_cos_mean",
        "winner_miss_rate", "winner_log_mass_gap_mean",
        "rel_err_frozen", "rel_err_mass_only", "rel_err_winner_only", "rel_err_rolm_combined",
    )
    out: dict[str, Any] = {"n_samples": len(step_rows)}
    for k in keys:
        raw_vals = [float(r[k]) for r in step_rows if r.get(k) is not None]
        vals = np.asarray(raw_vals, dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        out[k] = float(np.mean(vals)) if vals.size > 0 else None
        out[f"{k}_se"] = float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else (0.0 if vals.size == 1 else None)
    return out


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and sx[j] == sx[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    xf, yf = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if xf.size < 2 or np.std(xf) == 0.0 or np.std(yf) == 0.0:
        return 0.0
    rx, ry = _average_ranks(xf), _average_ranks(yf)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0


def evaluate_layer_reuse_predictors(
    layer_records: Sequence[Mapping[str, Any]],
    *,
    error_key: str = "rel_err_rolm_combined",
    seed: int = 0,
    n_shuffles: int = 200,
) -> dict[str, Any]:
    """Compare static RoPE coherence against depth, NoPE tap, `v_lambda`, and shuffled ranks."""
    rows = sorted(layer_records, key=lambda r: int(r["layer_idx"]))
    errs = np.asarray([float(r[error_key]) for r in rows], dtype=np.float64)
    by_idx = {int(r["layer_idx"]): r for r in rows}
    predictors = {
        name: _spearman_np(np.asarray([fn(r) for r in rows], dtype=np.float64), errs)
        for name, fn in (
            ("neg_rope_excess", lambda r: -float(r.get("rope_excess", 0.0))),
            ("depth_idx", lambda r: float(r["layer_idx"])),
            ("has_nope_tap", lambda r: float(bool(r.get("has_nope_tap", False)))),
            ("v_lambda", lambda r: float(r.get("v_lambda", 0.0))),
        )
    }
    rng = np.random.default_rng(seed)
    base_rank = np.arange(len(rows), dtype=np.float64)
    shuf = np.asarray([_spearman_np(rng.permutation(base_rank), errs) for _ in range(max(1, int(n_shuffles)))], dtype=np.float64)

    def _pair(a: int, b: int) -> dict[str, Any] | None:
        if a not in by_idx or b not in by_idx:
            return None
        ea, eb = float(by_idx[a][error_key]), float(by_idx[b][error_key])
        return {"layer_a": a, "layer_b": b, "err_a": ea, "err_b": eb, "diff_a_minus_b": ea - eb, "a_more_tolerant": bool(ea < eb)}

    return {
        "error_key": error_key,
        "spearman_with_error": predictors,
        "shuffled_null_abs_mean": float(np.mean(np.abs(shuf))),
        "shuffled_null_p95": float(np.quantile(shuf, 0.95)),
        "core2_vs_core3": _pair(2, 3),
        "matched_nope_core2_vs_core0": _pair(2, 0),
        "matched_plain_core3_vs_core1": _pair(3, 1),
    }
