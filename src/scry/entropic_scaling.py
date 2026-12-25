# Depends on: math, numpy, scipy.optimize.
# Provides: entropic scaling for F^theta(T), asymptotic slice rank, and order-3 geometric brackets.
"""Computable quantum/support tensor functionals and Euclidean order-3 geometric brackets."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize


def _mode_gram(t: np.ndarray, k: int) -> np.ndarray:
    """Normalized mode-k Gram matrix rho_k = A_{t,k} A_{t,k}^H / ||t||_F^2."""
    mat = np.moveaxis(t, k, 0).reshape(t.shape[k], -1)
    gram = mat @ mat.conj().T
    gram = 0.5 * (gram + gram.conj().T)
    tr = float(np.trace(gram).real)
    return gram / tr if tr > 0.0 else gram


def _von_neumann_entropy(eigvals: np.ndarray) -> float:
    """Base-2 von Neumann entropy S(rho) = -sum_{p>0} p log2(p)."""
    pos = eigvals[eigvals > 1e-300]
    if pos.size == 0:
        return 0.0
    pos = pos / float(np.sum(pos))
    return float(-np.sum(pos * np.log2(pos)))


def _mode_n_product(t: np.ndarray, mats: Sequence[np.ndarray]) -> np.ndarray:
    """Apply (M_0 x ... x M_{d-1}) to order-d tensor t."""
    out = t
    for k, mat in enumerate(mats):
        out = np.tensordot(mat, out, axes=([1], [k]))
        out = np.moveaxis(out, 0, k)
    return out


def _active_cond(mat: np.ndarray, active_rank: int) -> float:
    """Condition number of mat restricted to its top active_rank singular values."""
    if active_rank <= 1:
        return 1.0
    s = np.linalg.svd(mat, compute_uv=False)[:active_rank]
    return math.inf if s[-1] <= 0.0 else float(s[0] / s[-1])


def _prepare_tensor_and_theta(T, theta) -> tuple[np.ndarray, tuple[float, ...]]:
    """Validate and normalize tensor T (FP64/C128) and simplex weights theta."""
    arr = np.asarray(T)
    if arr.ndim < 2:
        raise ValueError("Tensor must have order >= 2.")
    dtype = np.complex128 if np.iscomplexobj(arr) else np.float64
    t = arr.astype(dtype, copy=True)
    peak = float(np.max(np.abs(t)))
    if peak > 0 and math.isfinite(peak):
        t /= peak
    norm = float(np.linalg.norm(t))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("Tensor must be nonzero and finite.")
    t /= norm
    if np.count_nonzero(t) < np.count_nonzero(arr):
        raise ValueError("Normalization lost nonzero support")
    d = t.ndim
    if theta is None:
        w = tuple(1.0 / d for _ in range(d))
    else:
        raw = [float(x) for x in theta]
        if len(raw) != d or any(not math.isfinite(x) or x < 0.0 for x in raw) or not math.isfinite(sum(raw)) or sum(raw) <= 0.0:
            raise ValueError("theta must be nonnegative of length T.ndim with positive sum.")
        s = sum(raw)
        w = tuple(x / s for x in raw)
    return t, w


def _scaling_step(
    t: np.ndarray,
    theta: tuple[float, ...],
    damping: float,
    eig_floor: float,
    init_ranks: list[int],
) -> tuple[list[np.ndarray], tuple[float, ...], float, float, bool]:
    """Compute mode operators M_k, entropies, lower bound, step log-stretch, and floor hit."""
    d = t.ndim
    mats: list[np.ndarray] = []
    entropies: list[float] = []
    step_log_stretch = 0.0
    hit_floor = False
    for k in range(d):
        rho = _mode_gram(t, k)
        w, u = np.linalg.eigh(rho)
        entropies.append(_von_neumann_entropy(w))
        if theta[k] == 0.0:
            mats.append(np.eye(t.shape[k], dtype=t.dtype))
            continue
        active = w > eig_floor
        if not np.any(active):
            hit_floor = True
            mats.append(np.eye(t.shape[k], dtype=t.dtype))
            continue
        if np.count_nonzero(active) != init_ranks[k] or np.any((w > 0) & (~active)):
            hit_floor = True
        exp = -0.5 * damping * theta[k]
        powers = np.zeros_like(w)
        powers[active] = w[active] ** exp
        mats.append((u * powers) @ u.conj().T)
        w_act = w[active]
        step_log_stretch += (-exp) * math.log(float(w_act[-1] / w_act[0]))
    weighted_ent = sum(th * s for th, s in zip(theta, entropies))
    return mats, tuple(entropies), float(2.0 ** weighted_ent), step_log_stretch, hit_floor


def _update_accumulated_g(
    g_acc: list[np.ndarray],
    mats: list[np.ndarray],
    init_ranks: list[int],
) -> tuple[list[np.ndarray], tuple[float, ...], float]:
    """Update normalized cumulative mode transforms and return active condition numbers."""
    cand_g: list[np.ndarray] = []
    for m, g in zip(mats, g_acc):
        nxt = m @ g
        gn = float(np.linalg.norm(nxt))
        cand_g.append(nxt / gn if gn > 0.0 else nxt)
    conds = tuple(_active_cond(cg, r) for cg, r in zip(cand_g, init_ranks))
    return cand_g, conds, math.prod(conds)


def entropic_scaling(
    T,
    theta: Sequence[float] | None = None,
    max_iter: int = 500,
    tol: float = 1e-9,
    damping: float = 1.0,
    eig_floor: float = 1e-14,
    cond_limit: float = 1e12,
) -> dict:
    """Run [DSW26] entropic scaling to compute certified lower bounds on F^theta(T)."""
    if not (0 < damping <= 1 and 0 <= eig_floor < 1 and 0 <= tol < 1):
        raise ValueError("Require damping in (0,1], floor and tolerance in [0,1)")
    t, w_theta = _prepare_tensor_and_theta(T, theta)
    d = t.ndim
    g_acc = [np.eye(t.shape[k], dtype=t.dtype) for k in range(d)]
    init_ranks = [int(np.sum(np.linalg.eigvalsh(_mode_gram(t, k)) > eig_floor)) for k in range(d)]
    # An SVD rank tolerance can also erase weak support. A row/column
    # count is a rigorous upper bound, conservative for dense dependencies.
    unresolved = False
    for k, r in enumerate(init_ranks):
        if w_theta[k] and r < t.shape[k]:
            mat = np.moveaxis(t, k, 0).reshape(t.shape[k], -1)
            if min(np.count_nonzero(mat.any(axis=i)) for i in (0, 1)) > r:
                unresolved = True
    mats, entropies, bound, step_stretch, floored = _scaling_step(t, w_theta, damping, eig_floor, init_ranks)
    bounds, ent_hist, drifts, cond_hist = [bound], [entropies], [], [1.0]
    cum_stretch, mode_conds, tensor_cond = 0.0, tuple(1.0 for _ in range(d)), 1.0
    converged, stopped_reason, warning = False, "max_iter", None

    for _ in range(max_iter):
        cand_g, cand_conds, cand_tcond = _update_accumulated_g(g_acc, mats, init_ranks)
        if cand_tcond > cond_limit:
            stopped_reason, warning = "cond_limit", "orbit_boundary_conditioning"
            break
        t_next = _mode_n_product(t, mats)
        tn = float(np.linalg.norm(t_next))
        if tn == 0.0 or not math.isfinite(tn):
            stopped_reason, warning = "eig_underflow", "tensor_norm_underflow"
            break
        t_next /= tn
        drift = float(np.linalg.norm(t_next - t))
        next_mats, next_ent, next_bound, next_stretch, hit_floor = _scaling_step(
            t_next, w_theta, damping, eig_floor, init_ranks
        )
        floored |= hit_floor
        if hit_floor and next_bound < bound - 1e-9 * max(1.0, bound):
            stopped_reason, warning = "eig_underflow", "eigenvalue_floor_drop"
            break
        t, g_acc, mats = t_next, cand_g, next_mats
        prev_bound, bound, entropies = bound, next_bound, next_ent
        mode_conds, tensor_cond = cand_conds, cand_tcond
        previous_stretch = step_stretch
        cum_stretch += step_stretch
        step_stretch = next_stretch
        bounds.append(bound)
        ent_hist.append(entropies)
        drifts.append(drift)
        cond_hist.append(tensor_cond)
        if tol > 0.0 and abs(bound - prev_bound) <= tol * max(1.0, prev_bound) and drift <= damping * max(tol, 1e-12):
            # A stationary normalized tensor can still stretch the orbit indefinitely.
            # The next step's log condition bounds its change in log tensor_cond.
            if step_stretch > damping * max(tol, 1e-12):
                if step_stretch < previous_stretch * (1 - 1e-6):
                    continue  # Balanced examples may settle later than the normalized tensor.
                stopped_reason, warning = "unbalanced_fixed_point", "conditioning_not_stationary"
            else:
                converged, stopped_reason = True, "converged"
            break

    if unresolved or (floored and converged):
        converged, stopped_reason, warning = False, "support_uncertain", "eigenvalue_floor"
    return {
        "initial_mode_ranks": init_ranks, "floor_hit": bool(floored or unresolved),
        "next_step_log_stretch": step_stretch,
        "objective_stationary": converged or stopped_reason == "unbalanced_fixed_point",
        "value": bound, "theta": w_theta, "entropies": entropies, "converged": converged,
        "iterations": len(drifts), "stopped_reason": stopped_reason, "warning": warning,
        "tensor_cond": tensor_cond, "mode_conds": mode_conds, "cumulative_log_stretch": cum_stretch,
        "history": {"bounds": bounds, "entropies": ent_hist, "step_drifts": drifts, "tensor_conds": cond_hist},
        "scaled_tensor": t,
    }


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {x >= 0, sum x = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1)
    cond = u - cssv / ind > 0
    rho = int(ind[cond][-1])
    tau = cssv[rho - 1] / rho
    return np.maximum(v - tau, 0.0)


def _simplex_seeds(d: int) -> list[tuple[float, ...]]:
    """Generate simplex vertices, uniform center, and interior/edge seeds."""
    seeds: list[tuple[float, ...]] = [tuple(1.0 / d for _ in range(d))]
    for k in range(d):
        v = [0.0] * d
        v[k] = 1.0
        seeds.append(tuple(v))
    if d == 3:
        seeds += [(0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
    for k in range(d):
        other = 0.4 / (d - 1)
        seeds.append(tuple(0.6 if j == k else other for j in range(d)))
    return seeds


def asymptotic_slice_rank(
    T,
    max_iter: int = 300,
    tol: float = 1e-8,
    refine: bool = True,
    **scaling_kwargs,
) -> dict:
    """Compute asymptotic slice rank SR~(T) = min_{theta in Theta} F^theta(T)."""
    arr = np.asarray(T)
    d = arr.ndim
    if d < 2:
        raise ValueError("Tensor must have order >= 2.")
    ranks = tuple(
        int(np.linalg.matrix_rank(np.moveaxis(arr, k, 0).reshape(arr.shape[k], -1)))
        for k in range(d)
    )
    evals = 0
    best_res: dict | None = None

    def evaluate(theta_vec: Sequence[float]) -> dict:
        nonlocal evals, best_res
        evals += 1
        res = entropic_scaling(arr, theta=theta_vec, max_iter=max_iter, tol=tol, **scaling_kwargs)
        if best_res is None or res["value"] < best_res["value"]:
            best_res = res
        return res

    for seed in _simplex_seeds(d):
        evaluate(seed)

    if refine and best_res is not None:
        x0 = np.array(best_res["theta"], dtype=np.float64)

        def objective(x: np.ndarray) -> float:
            proj = _project_simplex(x)
            res = evaluate(proj)
            penalty = 1e-3 * float(np.sum((x - proj) ** 2))
            return math.log2(max(res["value"], 1e-300)) + penalty

        minimize(
            objective,
            x0,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 60},
        )

    assert best_res is not None
    return {
        "value": best_res["value"],
        "theta": best_res["theta"],
        "flattening_ranks": ranks,
        "entropic_result": best_res,
        "evaluations": evals,
    }


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance from point p to closed segment [a, b]."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return float(np.linalg.norm(p - a))
    alpha = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
    return float(np.linalg.norm(p - (a + alpha * ab)))


def _fermat_weber(
    coords: np.ndarray,
    weights: np.ndarray,
    tol: float = 1e-13,
    max_iter: int = 500,
) -> tuple[np.ndarray, float]:
    """Exact weighted Fermat-Weber minimizer z* of sum_i w_i ||x_i - z||_2."""
    w_sum = float(np.sum(weights))
    if w_sum == 0.0:
        return np.mean(coords, axis=0), 0.0
    n = coords.shape[0]
    for k in range(n):
        if weights[k] <= 0.0:
            continue
        grad = np.zeros(coords.shape[1], dtype=np.float64)
        for i in range(n):
            if i == k or weights[i] <= 0.0:
                continue
            diff = coords[k] - coords[i]
            dist = float(np.linalg.norm(diff))
            if dist > 0.0:
                grad += weights[i] * (diff / dist)
        if float(np.linalg.norm(grad)) <= weights[k] + 1e-14:
            val = float(sum(weights[i] * np.linalg.norm(coords[i] - coords[k]) for i in range(n)))
            return coords[k].copy(), val

    z = (weights @ coords) / w_sum
    scale = float(np.max(np.linalg.norm(coords - z, axis=1))) + 1.0
    for _ in range(max_iter):
        dists = np.linalg.norm(coords - z, axis=1)
        if np.any(dists < 1e-14 * scale):
            k = int(np.argmin(dists))
            val = float(sum(weights[i] * np.linalg.norm(coords[i] - coords[k]) for i in range(n)))
            return coords[k].copy(), val
        inv = weights / dists
        z_next = (inv @ coords) / float(np.sum(inv))
        if float(np.linalg.norm(z_next - z)) <= tol * scale:
            z = z_next
            break
        z = z_next
    val = float(np.sum(weights * np.linalg.norm(coords - z, axis=1)))
    return z, val


def order3_brackets(
    T,
    coords: np.ndarray | Sequence[Sequence[float]] | None = None,
    rtol: float = 1e-10,
) -> dict:
    """Compute exact geometric brackets on H(T; x) and Crofton proxy Cr(T; x) for order-3 T."""
    arr = np.asarray(T)
    if arr.ndim != 3:
        raise ValueError("order3_brackets requires an order-3 tensor.")
    if coords is None:
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5 * math.sqrt(3.0)]], dtype=np.float64)
    else:
        pts = np.asarray(coords, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] != 3:
            raise ValueError("coords must have shape (3, D).")

    ranks = []
    for k in range(3):
        mat = np.moveaxis(arr, k, 0).reshape(arr.shape[k], -1)
        s = np.linalg.svd(mat, compute_uv=False)
        rk = int(np.sum(s > rtol * s[0])) if s.size > 0 and s[0] > 0.0 else 0
        ranks.append(rk)
    log2_ranks = tuple(math.log2(r) if r > 0 else -math.inf for r in ranks)

    a = float(np.linalg.norm(pts[1] - pts[2]))
    b = float(np.linalg.norm(pts[0] - pts[2]))
    c = float(np.linalg.norm(pts[0] - pts[1]))
    mean_width = 0.5 * (a + b + c)
    heights = (
        _point_to_segment_dist(pts[0], pts[1], pts[2]),
        _point_to_segment_dist(pts[1], pts[0], pts[2]),
        _point_to_segment_dist(pts[2], pts[0], pts[1]),
    )
    if any(r == 0 for r in ranks):
        lb_proj, ub_fw, fw_pt, cr = -math.inf, -math.inf, np.mean(pts, axis=0), -math.inf
    else:
        w = np.array(log2_ranks, dtype=np.float64)
        lb_proj = max(h * lr for h, lr in zip(heights, log2_ranks))
        fw_pt, ub_fw = _fermat_weber(pts, w)
        cr = 0.5 * ((b + c - a) * log2_ranks[0] + (a + c - b) * log2_ranks[1] + (a + b - c) * log2_ranks[2])

    return {
        "ranks": tuple(ranks),
        "log2_ranks": log2_ranks,
        "heights": heights,
        "side_lengths": (a, b, c),
        "mean_width": mean_width,
        "lower_bound_proj": lb_proj,
        "upper_bound_fw": ub_fw,
        "fw_point": fw_pt,
        "crofton": cr,
    }
