# Depends on: __future__, itertools, math, typing, numpy.
# Provides: Pure-CPU FP64 stratified multi-feature matched head-control partitioning (`partition_head_controls`, `evaluate_head_control_split`, `benchmark_head_control_methods`) balancing OV Frobenius mass and copy/anti-copy OV trace while constraining GQA KV-group and RoPE/NoPE membership.
"""Pure-CPU stratified multi-feature matched head-control selection for controlled ablation studies."""

from __future__ import annotations

from itertools import combinations
import math
from typing import Any, Mapping, Sequence

import numpy as np


def _validate_heads(
    ov_fro: Sequence[float] | np.ndarray,
    ov_tr: Sequence[float] | np.ndarray | None = None,
    kv_groups: Sequence[int] | None = None,
    is_rope: Sequence[bool] | None = None,
    strata: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[Any, ...]]:
    fro = np.asarray(ov_fro, dtype=np.float64).reshape(-1)
    n = int(fro.size)
    if n < 2 or (n % 2) != 0:
        raise ValueError(f"Expected an even head count >= 2, got {n}")
    if not np.all(np.isfinite(fro)) or np.any(fro < 0.0):
        raise ValueError("ov_fro must be finite and non-negative")
    tr = None
    if ov_tr is not None:
        tr = np.asarray(ov_tr, dtype=np.float64).reshape(-1)
        if tr.size != n or not np.all(np.isfinite(tr)):
            raise ValueError("ov_tr must be finite with length matching ov_fro")
    if kv_groups is not None and len(kv_groups) != n:
        raise ValueError("kv_groups length mismatch")
    if is_rope is not None and len(is_rope) != n:
        raise ValueError("is_rope length mismatch")
    if strata is not None:
        if len(strata) != n:
            raise ValueError("strata length mismatch")
        keys = tuple(strata)
    elif kv_groups is not None or is_rope is not None:
        keys = tuple(
            (int(kv_groups[i]) if kv_groups is not None else 0, bool(is_rope[i]) if is_rope is not None else False)
            for i in range(n)
        )
    else:
        keys = tuple(0 for _ in range(n))
    return fro, tr, keys


def _feature_matrix(
    fro: np.ndarray,
    tr: np.ndarray | None,
    feature_weights: Sequence[float],
    extra_features: Mapping[str, Sequence[float] | np.ndarray] | None,
) -> np.ndarray:
    cols: list[np.ndarray] = []
    fro_scale = max(0.5 * float(np.sum(fro)), 1e-12)
    cols.append(fro / fro_scale)
    if tr is not None:
        tr_scale = 0.5 * float(np.sum(np.abs(tr)))
        cols.append(tr / tr_scale if tr_scale > 1e-12 else np.zeros_like(tr))
    if extra_features:
        for _, vals in extra_features.items():
            arr = np.asarray(vals, dtype=np.float64).reshape(-1)
            if arr.size != fro.size or not np.all(np.isfinite(arr)):
                raise ValueError("extra_features entries must be finite with length matching ov_fro")
            sc = 0.5 * float(np.sum(np.abs(arr)))
            cols.append(arr / sc if sc > 1e-12 else np.zeros_like(arr))
    mat = np.stack(cols, axis=1)
    for j in range(mat.shape[1]):
        w = float(feature_weights[j]) if j < len(feature_weights) else 1.0
        mat[:, j] *= w
    return mat


def _split_even_stratum(
    idxs: list[int],
    x_mat: np.ndarray,
    fro: np.ndarray,
    method: str,
    exact_limit: int,
) -> tuple[list[int], list[int], str]:
    m = len(idxs)
    half = m // 2
    if method == "dealing":
        ranked = sorted(idxs, key=lambda i: (-float(fro[i]), i))
        return sorted(ranked[::2]), sorted(ranked[1::2]), "dealing"
    if method == "exact" or (method == "auto" and m <= exact_limit):
        # Fix idxs[0] in local group A to eliminate symmetric duplicates.
        first, rest = idxs[0], idxs[1:]
        total = np.sum(x_mat[idxs], axis=0)
        best_cost = math.inf
        best_a: tuple[int, ...] = ()
        for comb in combinations(rest, half - 1):
            a_tup = (first, *comb)
            diff = 2.0 * np.sum(x_mat[list(a_tup)], axis=0) - total
            cost = float(np.dot(diff, diff))
            if cost < best_cost:
                best_cost = cost
                best_a = a_tup
        a_set = set(best_a)
        return sorted(best_a), sorted(i for i in idxs if i not in a_set), "exact"
    # Scalable O(m log m) vector pair-differencing: sort by primary feature, form adjacent pairs,
    # and orient pairs largest-vector-gap-first to cancel running multi-feature imbalance.
    ranked = sorted(idxs, key=lambda i: (-float(fro[i]), i))
    pairs = [(ranked[2 * k], ranked[2 * k + 1]) for k in range(half)]
    pairs.sort(key=lambda p: -float(np.linalg.norm(x_mat[p[0]] - x_mat[p[1]])))
    acc = np.zeros(x_mat.shape[1], dtype=np.float64)
    a_list, b_list = [], []
    for u, v in pairs:
        dv = x_mat[u] - x_mat[v]
        if float(np.dot(acc + dv, acc + dv)) <= float(np.dot(acc - dv, acc - dv)):
            a_list.append(u)
            b_list.append(v)
            acc = acc + dv
        else:
            a_list.append(v)
            b_list.append(u)
            acc = acc - dv
    return sorted(a_list), sorted(b_list), "greedy_pairs"


def _greedy_sign_assign(
    diffs: list[np.ndarray],
    base_acc: np.ndarray | None = None,
    *,
    target_pos: int | None = None,
) -> set[int]:
    """Greedily choose +1 sign subset (optionally of fixed size `target_pos`) minimizing ||acc||_2."""
    n = len(diffs)
    order = sorted(range(n), key=lambda j: -float(np.linalg.norm(diffs[j])))
    acc = np.zeros_like(diffs[0]) if base_acc is None else base_acc.copy()
    pos_set: set[int] = set()
    pos_rem = n if target_pos is None else target_pos
    neg_rem = n if target_pos is None else (n - target_pos)
    for j in order:
        dv = diffs[j]
        prefer_pos = float(np.dot(acc + dv, acc + dv)) <= float(np.dot(acc - dv, acc - dv))
        if (target_pos is None and prefer_pos) or (target_pos is not None and (neg_rem == 0 or (pos_rem > 0 and prefer_pos))):
            pos_set.add(j)
            acc = acc + dv
            pos_rem -= 1
        else:
            acc = acc - dv
            neg_rem -= 1
    return pos_set


def _orient_chunks(
    chunks: list[tuple[list[int], list[int]]],
    x_mat: np.ndarray,
    exact_strata_limit: int = 12,
) -> tuple[list[int], list[int]]:
    if not chunks:
        return [], []
    diffs = [np.sum(x_mat[a], axis=0) - np.sum(x_mat[b], axis=0) for a, b in chunks]
    n_c = len(chunks)
    if n_c <= exact_strata_limit:
        best_cost, best_mask = math.inf, 0
        for mask in range(1 << (n_c - 1)):
            acc = diffs[0].copy()
            for j in range(1, n_c):
                acc = acc + diffs[j] if ((mask >> (j - 1)) & 1) == 0 else acc - diffs[j]
            cost = float(np.dot(acc, acc))
            if cost < best_cost:
                best_cost, best_mask = cost, mask
        pos_set = {0} | {j for j in range(1, n_c) if ((best_mask >> (j - 1)) & 1) == 0}
    else:
        pos_set = _greedy_sign_assign(diffs)
    group_a: list[int] = []
    group_b: list[int] = []
    for j, (a, b) in enumerate(chunks):
        (group_a if j in pos_set else group_b).extend(a)
        (group_b if j in pos_set else group_a).extend(b)
    return sorted(group_a), sorted(group_b)


def evaluate_head_control_split(
    group_a: Sequence[int],
    group_b: Sequence[int],
    ov_fro: Sequence[float] | np.ndarray,
    *,
    ov_tr: Sequence[float] | np.ndarray | None = None,
    kv_groups: Sequence[int] | None = None,
    is_rope: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Score a head-control split on OV Frobenius balance, OV trace balance, and structural strata."""
    fro, tr, _ = _validate_heads(ov_fro, ov_tr=ov_tr, kv_groups=kv_groups, is_rope=is_rope)
    n = int(fro.size)
    a_idx, b_idx = [int(i) for i in group_a], [int(i) for i in group_b]
    if len(a_idx) != len(b_idx) or set(a_idx) | set(b_idx) != set(range(n)) or (set(a_idx) & set(b_idx)):
        raise ValueError("group_a and group_b must form an equal-size partition of range(n_heads)")

    fro_tot = float(np.sum(fro))
    fro_diff = abs(float(np.sum(fro[a_idx])) - float(np.sum(fro[b_idx])))
    out: dict[str, Any] = {
        "ov_fro_abs_diff": round(fro_diff, 6),
        "ov_fro_rel_imbalance": round(fro_diff / fro_tot if fro_tot > 1e-12 else 0.0, 6),
    }
    if tr is not None:
        tr_abs_tot = float(np.sum(np.abs(tr)))
        tr_diff = abs(float(np.sum(tr[a_idx])) - float(np.sum(tr[b_idx])))
        out["ov_tr_abs_diff"] = round(tr_diff, 6)
        out["ov_tr_rel_imbalance"] = round(tr_diff / tr_abs_tot if tr_abs_tot > 1e-12 else 0.0, 6)
    exact_strat = True
    if kv_groups is not None:
        mismatch = 0
        for g in sorted(set(int(x) for x in kv_groups)):
            ca = sum(1 for i in a_idx if int(kv_groups[i]) == g)
            cb = sum(1 for i in b_idx if int(kv_groups[i]) == g)
            mismatch += abs(ca - cb)
        out["kv_group_l1_mismatch"] = int(mismatch)
        exact_strat = exact_strat and (mismatch == 0)
    if is_rope is not None:
        ra = sum(1 for i in a_idx if bool(is_rope[i]))
        rb = sum(1 for i in b_idx if bool(is_rope[i]))
        out["rope_mismatch"] = int(abs(ra - rb))
        exact_strat = exact_strat and (abs(ra - rb) == 0)
    if kv_groups is not None or is_rope is not None:
        out["exact_stratified"] = bool(exact_strat)
    return out


def _orient_balanced_pairs(
    pairs: list[tuple[int, int]],
    x_mat: np.ndarray,
    base_acc: np.ndarray,
    exact_limit: int = 12,
) -> tuple[list[int], list[int]]:
    """Orient K mixed (rope, nope) pairs with K//2 positive and K - K//2 negative to balance strata."""
    k = len(pairs)
    if k == 0:
        return [], []
    diffs = [x_mat[u] - x_mat[v] for u, v in pairs]
    target_pos = k // 2
    if k <= exact_limit:
        best_cost, best_pos = math.inf, set()
        for pos_idxs in combinations(range(k), target_pos):
            pset = set(pos_idxs)
            acc = base_acc.copy()
            for j, dv in enumerate(diffs):
                acc = acc + dv if j in pset else acc - dv
            cost = float(np.dot(acc, acc))
            if cost < best_cost:
                best_cost, best_pos = cost, pset
    else:
        best_pos = _greedy_sign_assign(diffs, base_acc, target_pos=target_pos)
    return (
        [u if j in best_pos else v for j, (u, v) in enumerate(pairs)],
        [v if j in best_pos else u for j, (u, v) in enumerate(pairs)],
    )


def partition_head_controls(
    ov_fro: Sequence[float] | np.ndarray,
    *,
    ov_tr: Sequence[float] | np.ndarray | None = None,
    kv_groups: Sequence[int] | None = None,
    is_rope: Sequence[bool] | None = None,
    strata: Sequence[Any] | None = None,
    method: str = "auto",
    feature_weights: Sequence[float] = (1.0, 1.0),
    exact_limit: int = 12,
    extra_features: Mapping[str, Sequence[float] | np.ndarray] | None = None,
) -> dict[str, Any]:
    """Partition attention heads into two equal-size matched control groups (pure-CPU FP64).

    Constrains structural strata (GQA KV groups and/or RoPE vs NoPE heads) while jointly balancing
    OV Frobenius norms and optional OV trace sign (copy vs anti-copy). Uses exact search up to
    `exact_limit` heads per stratum and O(H log H) vector pair-differencing for larger layers.
    """
    if method not in ("auto", "exact", "dealing", "greedy_pairs"):
        raise ValueError(f"Unknown method {method!r}; expected auto, exact, dealing, or greedy_pairs")
    fro, tr, keys = _validate_heads(ov_fro, ov_tr=ov_tr, kv_groups=kv_groups, is_rope=is_rope, strata=strata)
    x_mat = _feature_matrix(fro, tr, feature_weights, extra_features)

    grouped: dict[Any, list[int]] = {}
    for idx, key in enumerate(keys):
        grouped.setdefault(key, []).append(idx)

    chunks: list[tuple[list[int], list[int]]] = []
    odd_leftovers: dict[Any, int] = {}
    used_methods: set[str] = set()
    for key, idxs in sorted(grouped.items(), key=lambda kv: kv[1][0]):
        work = list(idxs)
        if len(work) % 2 == 1:
            # Hold out median-OV element so intra-stratum pairs remain balanced; pair leftovers cleanly.
            ranked = sorted(work, key=lambda i: (-float(fro[i]), i))
            odd_leftovers[key] = ranked.pop(len(ranked) // 2)
            work = sorted(ranked)
        if work:
            a_s, b_s, used = _split_even_stratum(work, x_mat, fro, method, exact_limit)
            chunks.append((a_s, b_s))
            used_methods.add(used)

    # When both kv_groups and is_rope produce odd strata (e.g. 3:1 Hybrid RoPE/NoPE GQA), pair
    # the (g, True) and (g, False) leftovers within each KV group and balance RoPE count globally.
    mixed_kv_pairs: list[tuple[int, int]] = []
    if strata is None and kv_groups is not None and is_rope is not None and odd_leftovers:
        by_kv: dict[int, dict[bool, int]] = {}
        for (g, r_flag), h_idx in list(odd_leftovers.items()):
            by_kv.setdefault(int(g), {})[bool(r_flag)] = h_idx
        for g in sorted(by_kv):
            if True in by_kv[g] and False in by_kv[g]:
                mixed_kv_pairs.append((by_kv[g][True], by_kv[g][False]))
                del odd_leftovers[(g, True)]
                del odd_leftovers[(g, False)]

    if odd_leftovers:
        a_o, b_o, used = _split_even_stratum(sorted(odd_leftovers.values()), x_mat, fro, method, exact_limit)
        chunks.append((a_o, b_o))
        used_methods.add(used)

    group_a, group_b = _orient_chunks(chunks, x_mat)
    if mixed_kv_pairs:
        base_acc = (
            np.sum(x_mat[group_a], axis=0) - np.sum(x_mat[group_b], axis=0)
            if group_a
            else np.zeros(x_mat.shape[1], dtype=np.float64)
        )
        ma, mb = _orient_balanced_pairs(mixed_kv_pairs, x_mat, base_acc)
        group_a = sorted(group_a + ma)
        group_b = sorted(group_b + mb)

    diff_vec = np.sum(x_mat[group_a], axis=0) - np.sum(x_mat[group_b], axis=0)
    fit_metrics = evaluate_head_control_split(
        group_a, group_b, fro, ov_tr=tr, kv_groups=kv_groups, is_rope=is_rope
    )
    return {
        "group_a": group_a,
        "group_b": group_b,
        "method_used": "+".join(sorted(used_methods)) if used_methods else method,
        "n_heads": int(fro.size),
        "n_strata": len(grouped),
        "weighted_l2_imbalance": round(float(np.linalg.norm(diff_vec)), 6),
        "fit_metrics": fit_metrics,
    }


def benchmark_head_control_methods(
    early_ov_fro: Sequence[float] | np.ndarray,
    target_ov_fro: Sequence[float] | np.ndarray,
    *,
    early_ov_tr: Sequence[float] | np.ndarray | None = None,
    target_ov_tr: Sequence[float] | np.ndarray | None = None,
    kv_groups: Sequence[int] | None = None,
    is_rope: Sequence[bool] | None = None,
    n_random: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare random, dealing, early-matched, and target-oracle head splits on target-step metrics."""
    fro_t, tr_t, _ = _validate_heads(target_ov_fro, ov_tr=target_ov_tr, kv_groups=kv_groups, is_rope=is_rope)
    n = int(fro_t.size)
    half = n // 2

    if n <= 12:
        rand_splits = [(list(c), [i for i in range(n) if i not in c]) for c in combinations(range(n), half)]
    else:
        rng = np.random.default_rng(seed)
        rand_splits = []
        for _ in range(max(1, n_random)):
            perm = rng.permutation(n).tolist()
            rand_splits.append((sorted(perm[:half]), sorted(perm[half:])))
    rand_evals = [
        evaluate_head_control_split(a, b, fro_t, ov_tr=tr_t, kv_groups=kv_groups, is_rope=is_rope)
        for a, b in rand_splits
    ]
    rand_summary: dict[str, float] = {
        "ov_fro_rel_imbalance": round(float(np.mean([e["ov_fro_rel_imbalance"] for e in rand_evals])), 6)
    }
    if tr_t is not None:
        rand_summary["ov_tr_rel_imbalance"] = round(float(np.mean([e["ov_tr_rel_imbalance"] for e in rand_evals])), 6)

    kw = dict(ov_tr=target_ov_tr, kv_groups=kv_groups, is_rope=is_rope)
    deal = partition_head_controls(early_ov_fro, ov_tr=early_ov_tr, kv_groups=kv_groups, is_rope=is_rope, method="dealing")
    matched = partition_head_controls(early_ov_fro, ov_tr=early_ov_tr, kv_groups=kv_groups, is_rope=is_rope, method="auto")
    oracle = partition_head_controls(target_ov_fro, ov_tr=target_ov_tr, kv_groups=kv_groups, is_rope=is_rope, method="auto")
    return {
        "random": rand_summary,
        "dealing": evaluate_head_control_split(deal["group_a"], deal["group_b"], fro_t, **kw),
        "matched": evaluate_head_control_split(matched["group_a"], matched["group_b"], fro_t, **kw),
        "oracle": evaluate_head_control_split(oracle["group_a"], oracle["group_b"], fro_t, **kw),
    }
