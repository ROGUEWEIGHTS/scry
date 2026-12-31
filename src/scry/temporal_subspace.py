# Depends on: __future__, itertools, math, typing, numpy, scry.cartridge_mri.
# Provides: Pure-CPU FP64 zero-data temporal subspace geometry (`cartridge_output_subspace`, `composed_ov_input_subspace`, `full_block_read_subspace`, `mean_squared_principal_cosine`, `predict_cartridge_timing_subspace`, `evaluate_timing_predictor`, `shapley_pass_attribution`) for predicting pass-selective cartridge write benefits and computing exact K-pass Shapley attributions.
"""Zero-data FP64 temporal subspace geometry and exact K-pass Shapley attribution for looped cores."""

from __future__ import annotations

from itertools import permutations
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .cartridge_mri import canonical_balance_cartridge


def _orthonormal_top_basis_from_gram(gram: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Top-`rank` numerically supported orthonormal eigenvectors of PSD `gram` (D, D) + spectral boundary gap check."""
    g = 0.5 * (np.asarray(gram, dtype=np.float64) + np.asarray(gram, dtype=np.float64).T)
    d = int(g.shape[0])
    if int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    evals, evecs = np.linalg.eigh(g)
    order = np.argsort(evals)[::-1]
    evals_s = np.maximum(evals[order], 0.0)
    num_rank = int(np.sum(evals_s > 1e-12 * float(evals_s[0]))) if (evals_s.size and evals_s[0] > 0.0) else 0
    r_eff = min(int(rank), num_rank, d)
    # Detect spectral degeneracy at truncation boundary (Astra Pass-2 P0-R2)
    bdeg = bool(r_eff > 0 and r_eff < evals_s.size and (evals_s[r_eff - 1] - evals_s[r_eff]) <= 1e-6 * max(float(evals_s[r_eff - 1]), 1e-300))
    basis = np.ascontiguousarray(evecs[:, order[:r_eff]]) if r_eff > 0 else np.zeros((d, 0), dtype=np.float64)
    return basis, evals_s, num_rank, bdeg


def _shannon_erank_from_sq(sq_vals: np.ndarray) -> float:
    e = np.maximum(np.asarray(sq_vals, dtype=np.float64).ravel(), 0.0)
    tot = float(np.sum(e))
    if tot <= 1e-30:
        return 0.0
    p = e / tot
    pos = p[p > 1e-18]
    return float(math.exp(-float(np.sum(pos * np.log(pos)))))


def cartridge_output_subspace(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    rank: int,
) -> dict[str, Any]:
    """Extract canonical-balanced top-`rank` cartridge output subspace U_out (D, r_eff) respecting numerical rank."""
    if int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    bal = canonical_balance_cartridge(w_gate, w_up, w_down, sort_by_energy=True)
    wd = np.asarray(bal["w_down"], dtype=np.float64)  # (D, d_ff)
    u, s, _ = np.linalg.svd(wd, full_matrices=False)
    d = int(wd.shape[0])
    sq = s * s
    tot = float(np.sum(sq))
    num_rank = int(np.sum(s > 1e-12 * float(s[0]))) if (s.size and s[0] > 0.0) else 0
    r_eff = min(int(rank), num_rank, d)
    bdeg = bool(r_eff > 0 and r_eff < s.size and (s[r_eff - 1] - s[r_eff]) <= 1e-6 * max(float(s[r_eff - 1]), 1e-300))
    cap = float(np.sum(sq[:r_eff]) / tot) if (tot > 0.0 and r_eff > 0) else 0.0
    basis = np.ascontiguousarray(u[:, :r_eff]) if r_eff > 0 else np.zeros((d, 0), dtype=np.float64)
    return {
        "basis": basis, "rank": r_eff, "requested_rank": int(rank), "numerical_rank": num_rank,
        "boundary_degenerate": bdeg, "identifiable": bool(r_eff >= int(rank) and not bdeg),
        "d_model": d, "output_erank": _shannon_erank_from_sq(sq),
        "energy_captured_at_r": cap, "frob_norm": math.sqrt(tot),
    }


def composed_ov_input_subspace(
    w_o: np.ndarray,
    w_v: np.ndarray,
    rank: int,
    *,
    n_heads: int,
    n_kv_heads: int,
    rms_norm_weight: np.ndarray | None = None,
    mode: str = "head_gram",
) -> dict[str, Any]:
    """Extract top-`rank` input read subspace V_ov (D, rank) of composed attention OV in residual coordinates.

    `mode="head_gram"` (default) sums per-head input Grams `sum_h (W_{O,h} W_{V,g(h)})^T (W_{O,h} W_{V,g(h)})`,
    measuring total multi-head OV read energy along residual directions without sign cancellation.
    `mode="summed_ov"` uses the summed OV operator `(sum_h W_{O,h} W_{V,g(h)})^T (...)`.
    """
    wo = np.asarray(w_o, dtype=np.float64)
    wv = np.asarray(w_v, dtype=np.float64)
    if wo.ndim != 2 or wv.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got wo={wo.shape}, wv={wv.shape}")
    d_model = int(wo.shape[0])
    if wo.shape[1] % int(n_heads) != 0 or wv.shape[1] != d_model:
        raise ValueError(f"Shape mismatch: wo={wo.shape}, wv={wv.shape}, n_heads={n_heads}")
    head_dim = int(wo.shape[1]) // int(n_heads)
    if wv.shape[0] != int(n_kv_heads) * head_dim or int(n_heads) % int(n_kv_heads) != 0:
        raise ValueError(f"Invalid GQA geometry: wv={wv.shape}, n_heads={n_heads}, n_kv_heads={n_kv_heads}")
    if rms_norm_weight is not None:
        gamma = np.asarray(rms_norm_weight, dtype=np.float64).reshape(1, d_model)
        wv = wv * gamma

    n_rep = int(n_heads) // int(n_kv_heads)
    wo_h = wo.reshape(d_model, int(n_heads), head_dim).transpose(1, 0, 2)  # (H, D, d_h)
    wv_g = wv.reshape(int(n_kv_heads), head_dim, d_model)  # (G, d_h, D)

    if mode == "head_gram":
        # sum_{h in group g} (W_{O,h} W_{V,g})^T (W_{O,h} W_{V,g}) = W_{V,g}^T (sum_{h in g} W_{O,h}^T W_{O,h}) W_{V,g}
        gram = np.zeros((d_model, d_model), dtype=np.float64)
        for g in range(int(n_kv_heads)):
            h0, h1 = g * n_rep, (g + 1) * n_rep
            o_blk = wo_h[h0:h1]  # (n_rep, D, d_h)
            c_g = np.einsum("rdk,rdl->kl", o_blk, o_blk)  # (d_h, d_h)
            vg = wv_g[g]  # (d_h, D)
            gram += vg.T @ c_g @ vg
    elif mode == "summed_ov":
        m_sum = np.zeros((d_model, d_model), dtype=np.float64)
        for g in range(int(n_kv_heads)):
            h0, h1 = g * n_rep, (g + 1) * n_rep
            o_sum = np.sum(wo_h[h0:h1], axis=0)  # (D, d_h)
            m_sum += o_sum @ wv_g[g]
        gram = m_sum.T @ m_sum
    else:
        raise ValueError(f"Unsupported mode={mode!r}; expected 'head_gram' or 'summed_ov'")

    basis, evals, num_rank, bdeg = _orthonormal_top_basis_from_gram(gram, rank)
    tot = float(np.sum(evals))
    r = int(basis.shape[1])
    return {
        "basis": basis, "rank": r, "requested_rank": int(rank), "numerical_rank": num_rank,
        "boundary_degenerate": bdeg, "identifiable": bool(r >= int(rank) and not bdeg),
        "d_model": d_model, "mode": mode, "erank": _shannon_erank_from_sq(evals),
        "energy_captured_at_r": float(np.sum(evals[:r]) / tot) if (tot > 0.0 and r > 0) else 0.0,
        "frob_norm": math.sqrt(tot),
    }


def full_block_read_subspace(
    attn_mats: Sequence[np.ndarray],
    mlp_mats: Sequence[np.ndarray],
    rank: int,
    *,
    attn_norm_weight: np.ndarray | None = None,
    mlp_norm_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Secondary control: combined block input read subspace (Q, K, V + MLP gate, up) in residual coordinates."""
    blocks: list[np.ndarray] = []
    for mat in attn_mats:
        m = np.asarray(mat, dtype=np.float64)
        if attn_norm_weight is not None:
            m = m * np.asarray(attn_norm_weight, dtype=np.float64).reshape(1, -1)
        blocks.append(m)
    for mat in mlp_mats:
        m = np.asarray(mat, dtype=np.float64)
        if mlp_norm_weight is not None:
            m = m * np.asarray(mlp_norm_weight, dtype=np.float64).reshape(1, -1)
        blocks.append(m)
    stacked = np.vstack(blocks)
    gram = stacked.T @ stacked
    basis, evals, num_rank, bdeg = _orthonormal_top_basis_from_gram(gram, rank)
    tot = float(np.sum(evals))
    r = int(basis.shape[1])
    return {
        "basis": basis, "rank": r, "requested_rank": int(rank), "numerical_rank": num_rank,
        "boundary_degenerate": bdeg, "identifiable": bool(r >= int(rank) and not bdeg),
        "d_model": int(basis.shape[0]), "erank": _shannon_erank_from_sq(evals),
        "energy_captured_at_r": float(np.sum(evals[:r]) / tot) if (tot > 0.0 and r > 0) else 0.0,
    }


def mean_squared_principal_cosine(u_a: np.ndarray, u_b: np.ndarray) -> float:
    """Exact mean squared principal cosine (1/r) ||U_A^T U_B||_F^2 between equal-rank orthonormal bases."""
    a = np.asarray(u_a, dtype=np.float64)
    b = np.asarray(u_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Require equal-shape (D, r) bases, got {a.shape} and {b.shape}")
    r = int(a.shape[1])
    if r == 0:
        return 0.0
    cross = a.T @ b
    return float(np.clip(np.sum(cross * cross) / float(r), 0.0, 1.0))


def _haar_subspace(d_model: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((d_model, rank)), mode="reduced")
    return q


def predict_cartridge_timing_subspace(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    exit_read_basis: np.ndarray | Mapping[str, Any],
    core_read_basis: np.ndarray | Mapping[str, Any],
    *,
    rank: int,
    n_random_trials: int = 128,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Static zero-data timing score: exit-minus-core MSPC + matched Haar-random null + output erank control.

    `exit_read_basis` / `core_read_basis` may be `(D, r)` arrays or dicts returned by `composed_ov_input_subspace` /
    `full_block_read_subspace` (propagating read-side `identifiable=False` automatically when dicts are passed).
    """
    r = int(rank)
    ex_id = bool(exit_read_basis.get("identifiable", True)) if isinstance(exit_read_basis, Mapping) else True
    co_id = bool(core_read_basis.get("identifiable", True)) if isinstance(core_read_basis, Mapping) else True
    ex = np.asarray(exit_read_basis["basis"] if isinstance(exit_read_basis, Mapping) else exit_read_basis, dtype=np.float64)
    co = np.asarray(core_read_basis["basis"] if isinstance(core_read_basis, Mapping) else core_read_basis, dtype=np.float64)
    if ex.ndim != 2 or co.ndim != 2 or ex.shape[0] != co.shape[0]:
        raise ValueError(f"exit_read_basis {ex.shape} and core_read_basis {co.shape} must be 2D with matching D")
    out_info = cartridge_output_subspace(w_gate, w_up, w_down, rank=r)
    d_model = int(out_info["d_model"])
    if not (ex_id and co_id) or ex.shape[1] < r or co.shape[1] < r or not out_info["identifiable"]:
        if not (ex_id and co_id):
            reason = "read_subspace_unidentifiable"
        elif ex.shape[1] < r or co.shape[1] < r:
            if not isinstance(exit_read_basis, Mapping) and not isinstance(core_read_basis, Mapping):
                raise ValueError(f"Basis width ({ex.shape[1]}, {co.shape[1]}) < requested rank {r}")
            reason = "read_subspace_rank_deficient"
        else:
            reason = "spectral_boundary_degenerate" if out_info["boundary_degenerate"] else "rank_deficient"
        return {
            "rank": r, "effective_rank_supported": int(out_info["rank"]), "identifiable": False,
            "reason": reason, "d_model": d_model, "exit_mspc": None, "core_mspc": None,
            "exit_minus_core": None, "exit_over_core": None,
            "output_erank": round(float(out_info["output_erank"]), 4),
            "output_energy_at_r": round(float(out_info["energy_captured_at_r"]), 6),
            "analytic_null_mspc": round(float(r) / float(d_model), 8),
            "random_exit_mspc_mean": None, "random_core_mspc_mean": None,
            "random_diff_mean": None, "random_diff_std": None, "z_diff_vs_random": None,
        }
    ex_r, co_r, u_out = ex[:, :r], co[:, :r], out_info["basis"]

    exit_mspc = mean_squared_principal_cosine(u_out, ex_r)
    core_mspc = mean_squared_principal_cosine(u_out, co_r)
    diff = exit_mspc - core_mspc

    rng = np.random.default_rng(seed)
    rand_diffs = np.empty(max(1, int(n_random_trials)), dtype=np.float64)
    rand_exits = np.empty_like(rand_diffs)
    rand_cores = np.empty_like(rand_diffs)
    for t in range(rand_diffs.size):
        ur = _haar_subspace(d_model, r, rng)
        re_t = mean_squared_principal_cosine(ur, ex_r)
        rc_t = mean_squared_principal_cosine(ur, co_r)
        rand_exits[t], rand_cores[t], rand_diffs[t] = re_t, rc_t, re_t - rc_t

    rand_std = float(np.std(rand_diffs, ddof=1)) if rand_diffs.size > 1 else 0.0
    z_vs_rand = (diff - float(np.mean(rand_diffs))) / max(rand_std, 1e-12)
    return {
        "rank": r, "effective_rank_supported": int(out_info["rank"]), "identifiable": True,
        "d_model": d_model,
        "exit_mspc": round(exit_mspc, 8), "core_mspc": round(core_mspc, 8),
        "exit_minus_core": round(diff, 8), "exit_over_core": round(exit_mspc / max(core_mspc, 1e-12), 6),
        "output_erank": round(float(out_info["output_erank"]), 4),
        "output_energy_at_r": round(float(out_info["energy_captured_at_r"]), 6),
        "analytic_null_mspc": round(float(r) / float(d_model), 8),
        "random_exit_mspc_mean": round(float(np.mean(rand_exits)), 8),
        "random_core_mspc_mean": round(float(np.mean(rand_cores)), 8),
        "random_diff_mean": round(float(np.mean(rand_diffs)), 8),
        "random_diff_std": round(rand_std, 8), "z_diff_vs_random": round(float(z_vs_rand), 4),
    }


def _rankdata(vals: np.ndarray) -> np.ndarray:
    x = np.asarray(vals, dtype=np.float64).ravel()
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 2 or y.size != x.size:
        return 0.0
    xc, yc = x - np.mean(x), y - np.mean(y)
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return float(np.dot(xc, yc) / den) if den > 1e-18 else 0.0


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rankdata(a), _rankdata(b))


def evaluate_timing_predictor(
    predictions: Mapping[str, Mapping[str, Any]],
    observed_late_minus_early: Mapping[str, float],
    *,
    n_permutations: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Evaluate static predictors vs observed late-minus-early benefit, filtering unidentifiable cartridges."""
    all_overlap = sorted(set(predictions.keys()) & set(observed_late_minus_early.keys()))
    names = [n for n in all_overlap if predictions[n].get("identifiable", True) is not False and predictions[n].get("exit_minus_core") is not None]
    excluded = [n for n in all_overlap if n not in names]
    if len(names) < 3:
        raise ValueError(f"Need >= 3 identifiable overlapping cartridges, got {len(names)} (excluded={len(excluded)})")
    rng = np.random.default_rng(seed)
    metrics: dict[str, Any] = {}
    for feat in ("exit_minus_core", "exit_mspc", "core_mspc", "output_erank", "random_diff_mean"):
        valid = [n for n in names if predictions[n].get(feat) is not None]
        if len(valid) < 3:
            continue
        x = np.array([float(predictions[n][feat]) for n in valid], dtype=np.float64)
        y = np.array([float(observed_late_minus_early[n]) for n in valid], dtype=np.float64)
        rho, r_p = _spearman(x, y), _pearson(x, y)
        ge_rho = ge_abs_rho = 0
        for _ in range(int(n_permutations)):
            rp = _spearman(x, rng.permutation(y))
            if rp >= rho - 1e-12: ge_rho += 1
            if abs(rp) >= abs(rho) - 1e-12: ge_abs_rho += 1
        metrics[feat] = {
            "n_used": len(valid), "spearman_rho": round(rho, 6), "pearson_r": round(r_p, 6),
            "perm_p_one_sided_pos": round((ge_rho + 1.0) / (n_permutations + 1.0), 6),
            "perm_p_two_sided": round((ge_abs_rho + 1.0) / (n_permutations + 1.0), 6),
        }
    return {"n_cartridges": len(names), "n_excluded": len(excluded), "excluded": excluded, "cartridges": names, "predictors": metrics}


def shapley_pass_attribution(
    mask_values: Mapping[str, float],
    *,
    k_passes: int,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Exact K-pass Shapley attribution over all K! orderings of the 2^K binary write masks.

    When `higher_is_better=False` (e.g. loss or NLL), contributions measure loss *reduction* `v(S) - v(S u {i})`
    so positive values always indicate improvement. Reports shares only when total improvement is strictly
    positive (`> 1e-9`); always reports raw contributions and late-half mask retention.
    """
    k = int(k_passes)
    if k < 1 or k > 8:
        raise ValueError(f"k_passes must be in [1, 8], got {k}")
    required = [format(m, f"0{k}b") for m in range(1 << k)]
    missing = [b for b in required if b not in mask_values]
    if missing:
        raise ValueError(f"Missing {len(missing)} binary masks (e.g. {missing[:4]})")

    sign = 1.0 if higher_is_better else -1.0
    zero_mask, full_mask = "0" * k, "1" * k
    v0 = float(mask_values[zero_mask])
    v_full = float(mask_values[full_mask])
    total_gain = sign * (v_full - v0)

    phi = np.zeros(k, dtype=np.float64)
    n_orders = 0
    for order in permutations(range(k)):
        n_orders += 1
        bits = ["0"] * k
        cur_val = float(mask_values["".join(bits)])
        for idx in order:
            bits[idx] = "1"
            nxt_val = float(mask_values["".join(bits)])
            phi[idx] += sign * (nxt_val - cur_val)
            cur_val = nxt_val
    phi /= float(n_orders)

    n_early = k // 2
    late_mask = ("0" * n_early) + ("1" * (k - n_early))
    early_mask = ("1" * n_early) + ("0" * (k - n_early))
    late_gain = sign * (float(mask_values[late_mask]) - v0)
    early_gain = sign * (float(mask_values[early_mask]) - v0)
    has_pos_gain = total_gain > 1e-9

    return {
        "k_passes": k,
        "n_orders": n_orders,
        "higher_is_better": bool(higher_is_better),
        "zero_mask": zero_mask,
        "full_mask": full_mask,
        "late_mask": late_mask,
        "early_mask": early_mask,
        "v_zero": round(v0, 8),
        "v_full": round(v_full, 8),
        "total_gain": round(total_gain, 8),
        "raw_shapley": [round(float(x), 8) for x in phi],
        "shapley_sum_error": round(float(abs(np.sum(phi) - total_gain)), 12),
        "shapley_shares": ([round(float(x / total_gain), 6) for x in phi] if has_pos_gain else None),
        "late_shapley_share": (round(float(np.sum(phi[n_early:]) / total_gain), 6) if has_pos_gain else None),
        "late_mask_gain": round(late_gain, 8),
        "early_mask_gain": round(early_gain, 8),
        "late_mask_retention": (round(float(late_gain / total_gain), 6) if has_pos_gain else None),
        "early_mask_retention": (round(float(early_gain / total_gain), 6) if has_pos_gain else None),
    }
