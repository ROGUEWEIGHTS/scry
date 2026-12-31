# Depends on: __future__, math, typing, numpy, scry.cartridge_mri, scry.mlp_gauge.
# Provides: Pure-CPU FP64 composite-operator Tucker SwiGLU factorization (`composite_tucker_factors`, `reconstruct_tucker_weights`, `exact_3d_tensor_rel_error`, `analyze_swiglu_structural_splits`, `build_shared_read_atlas_factors`, `gram_rotation_null_cos`) without ever materializing D^3 tensors.
"""Composite-operator Tucker factorization, even/odd & gate-transverse splits, and shared-read atlas codec."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .cartridge_mri import canonical_balance_cartridge, swiglu_tensor_inner_product
from .mlp_gauge import gated_mlp_forward


def _top_eigh(sym_mat: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Return top `rank` orthonormal eigenvectors (D, r) and eigenvalues (r,) of symmetric PSD matrix."""
    if int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    m = 0.5 * (sym_mat + sym_mat.T)
    ev, ec = np.linalg.eigh(m)
    r = min(int(rank), m.shape[0])
    return np.ascontiguousarray(ec[:, -r:][:, ::-1]), np.maximum(ev[-r:][::-1], 0.0)


def _orth_complement_basis(cov_perp: np.ndarray, q0: np.ndarray, max_rank: int) -> np.ndarray:
    """Extract strictly orthonormal complement basis perp to `q0`, returning 0 columns if complement is empty."""
    d_model = int(q0.shape[0])
    rem_dim = max(0, d_model - int(q0.shape[1]))
    r_cap = min(int(max_rank), rem_dim)
    if r_cap <= 0:
        return np.zeros((d_model, 0), dtype=np.float64)
    m = 0.5 * (cov_perp + cov_perp.T)
    ev, ec = np.linalg.eigh(m)
    order = np.argsort(-ev)
    ev = np.maximum(ev[order], 0.0)
    ec = ec[:, order]
    tol = 1e-12 * max(float(ev[0]), 1.0)
    keep = int(np.sum(ev[:r_cap] > tol))
    if keep <= 0:
        return np.zeros((d_model, 0), dtype=np.float64)
    cand = ec[:, :keep]
    cand = cand - q0 @ (q0.T @ cand)
    u_c, s_c, _ = np.linalg.svd(cand, full_matrices=False)
    k_eff = int(np.sum(s_c > 1e-10))
    if k_eff <= 0:
        return np.zeros((d_model, 0), dtype=np.float64)
    return np.ascontiguousarray(u_c[:, :k_eff])


def gram_rotation_null_cos(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
    """Exact expected Frobenius Gram cosine E[cos_F(A^T A, R B^T B R^T)] under Haar-random R in O(D)."""
    a = np.asarray(mat_a, dtype=np.float64)
    b = np.asarray(mat_b, dtype=np.float64)
    d = a.shape[1]
    tr_a = float(np.sum(a * a))
    tr_b = float(np.sum(b * b))
    na = math.sqrt(max(float(np.sum((a @ a.T) ** 2)), 1e-30))
    nb = math.sqrt(max(float(np.sum((b @ b.T) ** 2)), 1e-30))
    return float(np.clip((tr_a * tr_b) / max(float(d) * na * nb, 1e-30), 0.0, 1.0))


def exact_3d_tensor_rel_error(
    orig: tuple[np.ndarray, np.ndarray, np.ndarray],
    approx: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    symmetric: bool = True,
) -> float:
    """Exact relative Frobenius error ||T - T_hat||_F / ||T||_F via blocked Hadamard contraction.

    Returns 0.0 when both `orig` and `approx` vanish, and `inf` when `orig` vanishes while `approx` is nonzero.
    """
    n_orig = swiglu_tensor_inner_product(orig, orig, symmetric=symmetric)
    n_app = swiglu_tensor_inner_product(approx, approx, symmetric=symmetric)
    if n_orig <= 1e-300:
        return 0.0 if n_app <= 1e-300 else float("inf")
    cross = swiglu_tensor_inner_product(orig, approx, symmetric=symmetric)
    err_sq = max(0.0, n_orig + n_app - 2.0 * cross)
    return float(math.sqrt(err_sq / n_orig))


def _composite_output_cov(wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    """Exact output-mode covariance C_out^(T) = 0.5 D [(GG^T * UU^T) + (GU^T * UG^T)] D^T."""
    kg = wg @ wg.T
    ku = wu @ wu.T
    kgu = wg @ wu.T
    w_mid = 0.5 * (kg * ku + kgu * kgu.T)
    return wd @ w_mid @ wd.T


def _composite_read_cov(wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    """Symmetric composite read covariance weighting gate & up directions by their exact 3-tensor contraction."""
    kg = wg @ wg.T
    ku = wu @ wu.T
    kd = wd.T @ wd
    kgu = wg @ wu.T
    # Contracting output + one input mode of T_sym gives 0.5 (G^T(ku*kd)G + U^T(kg*kd)U + G^T(kgu^T*kd)U + U^T(kgu*kd)G)
    c_gg = wg.T @ (ku * kd) @ wg
    c_uu = wu.T @ (kg * kd) @ wu
    c_gu = wg.T @ (kgu.T * kd) @ wu
    return 0.5 * (c_gg + c_uu + c_gu + c_gu.T)


def composite_tucker_factors(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    r_in: int,
    r_out: int,
    method: str = "composite_als",
    n_als_iter: int = 3,
    keep_neurons: int | None = None,
) -> dict[str, Any]:
    """Factor balanced SwiGLU into FP64 Q_in (D, r_in), Q_out (D, r_out), A_g (m, r_in), A_u (m, r_in), A_d (r_out, m)."""
    if int(r_in) < 1 or int(r_out) < 1:
        raise ValueError(f"r_in ({r_in}) and r_out ({r_out}) must be >= 1")
    if keep_neurons is not None and int(keep_neurons) < 1:
        raise ValueError(f"keep_neurons must be >= 1, got {keep_neurons}")
    bal = canonical_balance_cartridge(w_gate, w_up, w_down, sort_by_energy=True)
    wg, wu, wd = bal["w_gate"], bal["w_up"], bal["w_down"]
    if keep_neurons is not None and int(keep_neurons) < wg.shape[0]:
        k = int(keep_neurons)
        wg, wu, wd = wg[:k], wu[:k], wd[:, :k]
    d_ff, d_model = wg.shape
    ri = min(int(r_in), d_model)
    ro = min(int(r_out), d_model)

    if method == "separate_svd":
        gu = np.vstack([wg, wu])
        q_in, _ = _top_eigh(gu.T @ gu, ri)
        q_out, _ = _top_eigh(wd @ wd.T, ro)
    elif method in ("composite", "composite_als"):
        # Step 1: exact contracted composite initialization
        q_out, _ = _top_eigh(_composite_output_cov(wg, wu, wd), ro)
        q_in, _ = _top_eigh(_composite_read_cov(wg, wu, wd), ri)
        if method == "composite_als":
            for _ in range(max(0, int(n_als_iter))):
                # Given Q_in, optimize Q_out on projected reads (wg @ Q_in, wu @ Q_in)
                ag, au = wg @ q_in, wu @ q_in
                q_out, _ = _top_eigh(_composite_output_cov(ag, au, wd), ro)
                # Given Q_out, optimize Q_in on projected writes (Q_out^T @ wd)
                ad = q_out.T @ wd
                q_in, _ = _top_eigh(_composite_read_cov(wg, wu, ad), ri)
    else:
        raise ValueError(f"Unsupported method {method!r}")

    a_g = np.ascontiguousarray(wg @ q_in)
    a_u = np.ascontiguousarray(wu @ q_in)
    a_d = np.ascontiguousarray(q_out.T @ wd)
    rec = (a_g @ q_in.T, a_u @ q_in.T, q_out @ a_d)
    t_err = exact_3d_tensor_rel_error((bal["w_gate"], bal["w_up"], bal["w_down"]), rec, symmetric=True)
    return {
        "q_in": q_in,
        "q_out": q_out,
        "a_g": a_g,
        "a_u": a_u,
        "a_d": a_d,
        "r_in": ri,
        "r_out": ro,
        "d_ff": d_ff,
        "tensor_rel_err": round(t_err, 5),
    }


def reconstruct_tucker_weights(factors: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct dense (w_gate, w_up, w_down) from Tucker factors for verification."""
    qi, qo = factors["q_in"], factors["q_out"]
    return factors["a_g"] @ qi.T, factors["a_u"] @ qi.T, qo @ factors["a_d"]


def analyze_swiglu_structural_splits(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    x_probe: np.ndarray,
) -> dict[str, Any]:
    """Decompose SwiGLU into exact Even/Odd (F_2 vs F_odd) and Gate-Aligned/Transverse (u_j = a_j g_j + v_j)."""
    bal = canonical_balance_cartridge(w_gate, w_up, w_down, sort_by_energy=True)
    wg, wu, wd = bal["w_gate"], bal["w_up"], bal["w_down"]
    x = np.asarray(x_probe, dtype=np.float64)

    # 1. Exact Even (quadratic F_2) vs Odd (tanh modulation F_odd) split
    fp = gated_mlp_forward(x, wg, wu, wd, "silu")
    fm = gated_mlp_forward(-x, wg, wu, wd, "silu")
    f_even = 0.5 * (fp + fm)
    f_odd = 0.5 * (fp - fm)
    tot_sq = max(float(np.sum(fp * fp)), 1e-30)
    even_frac = float(np.sum(f_even * f_even) / tot_sq)
    odd_frac = float(np.sum(f_odd * f_odd) / tot_sq)
    even_odd_cos = float(
        np.sum(f_even * f_odd) / max(math.sqrt(float(np.sum(f_even * f_even) * np.sum(f_odd * f_odd))), 1e-30)
    )

    # 2. Exact Gate-Aligned (a_j g_j) vs Transverse (v_j perp g_j) split
    gn2 = np.maximum(np.sum(wg * wg, axis=1), 1e-30)
    alpha = np.sum(wu * wg, axis=1) / gn2
    wu_par = alpha[:, None] * wg
    wu_perp = wu - wu_par
    f_par = gated_mlp_forward(x, wg, wu_par, wd, "silu")
    f_perp = gated_mlp_forward(x, wg, wu_perp, wd, "silu")
    par_frac = float(np.sum(f_par * f_par) / tot_sq)
    perp_frac = float(np.sum(f_perp * f_perp) / tot_sq)
    par_rel_err = float(np.linalg.norm(fp - f_par) / math.sqrt(tot_sq))
    perp_rel_err = float(np.linalg.norm(fp - f_perp) / math.sqrt(tot_sq))

    # 3. Haar-random dimensional null for read-write Gram cosine
    gu = np.vstack([wg, wu])
    null_ud = gram_rotation_null_cos(wu, wd.T)
    null_gud = gram_rotation_null_cos(gu, wd.T)
    # Empirical Gram cosine for comparison
    c11 = float(np.sum((wu @ wu.T) ** 2))
    c22 = float(np.sum((wd.T @ wd) ** 2))
    emp_ud = float(np.sum((wu @ wd) ** 2) / max(math.sqrt(c11 * c22), 1e-30))

    return {
        "even_quadratic_frac": round(even_frac, 4),
        "odd_tanh_frac": round(odd_frac, 4),
        "even_odd_cos": round(even_odd_cos, 4),
        "gate_aligned_frac": round(par_frac, 4),
        "transverse_frac": round(perp_frac, 4),
        "drop_transverse_rel_err": round(par_rel_err, 4),
        "drop_aligned_rel_err": round(perp_rel_err, 4),
        "emp_gram_ud": round(emp_ud, 4),
        "haar_null_gram_ud": round(null_ud, 4),
        "ud_over_null_ratio": round(emp_ud / max(null_ud, 1e-12), 3),
        "haar_null_gram_gud": round(null_gud, 4),
    }


def build_shared_read_atlas_factors(
    cartridges: Mapping[str, Mapping[str, np.ndarray]],
    *,
    r_shared_in: int = 256,
    r_priv_in: int = 64,
    r_out: int = 64,
    n_als_iter: int = 2,
) -> dict[str, Any]:
    """Architecture B FP64 codec: global composite read basis Q_0 + orthogonal per-skill complement P_i, V_i, (A_i, B_i, C_i)."""
    if int(r_shared_in) < 1 or int(r_priv_in) < 0 or int(r_out) < 1:
        raise ValueError(f"Invalid atlas ranks: r_shared_in={r_shared_in}, r_priv_in={r_priv_in}, r_out={r_out}")
    names = sorted(cartridges.keys())
    if not names:
        return {"q_shared_in": np.zeros((0, 0)), "r_shared_in": 0, "r_priv_in": 0, "r_out": 0, "skills": {}}

    bal_map: dict[str, dict[str, Any]] = {}
    cov_global = None
    for nm in names:
        c = cartridges[nm]
        bal = canonical_balance_cartridge(c["gate_proj.weight"], c["up_proj.weight"], c["down_proj.weight"])
        bal_map[nm] = bal
        cr = _composite_read_cov(bal["w_gate"], bal["w_up"], bal["w_down"])
        tr = float(np.trace(cr))
        cr_n = cr / max(tr, 1e-30)
        cov_global = cr_n if cov_global is None else (cov_global + cr_n)

    assert cov_global is not None
    q0, _ = _top_eigh(cov_global, r_shared_in)  # (D, r_shared_in_eff)
    d_model = q0.shape[0]
    proj_orth = np.eye(d_model, dtype=np.float64) - q0 @ q0.T
    r_priv_cap = min(int(r_priv_in), max(0, d_model - int(q0.shape[1])))

    skills: dict[str, Any] = {}
    for nm in names:
        bal = bal_map[nm]
        wg, wu, wd = bal["w_gate"], bal["w_up"], bal["w_down"]
        if r_priv_cap > 0:
            cr_perp = proj_orth @ _composite_read_cov(wg, wu, wd) @ proj_orth
            p_i = _orth_complement_basis(cr_perp, q0, r_priv_cap)
            q_eff = np.hstack([q0, p_i]) if p_i.shape[1] > 0 else q0
        else:
            p_i = np.zeros((d_model, 0), dtype=np.float64)
            q_eff = q0

        ag, au = wg @ q_eff, wu @ q_eff
        v_i, _ = _top_eigh(_composite_output_cov(ag, au, wd), r_out)
        for _ in range(max(0, int(n_als_iter))):
            ad = v_i.T @ wd
            if r_priv_cap > 0:
                cr_step = proj_orth @ _composite_read_cov(wg, wu, ad) @ proj_orth
                p_i = _orth_complement_basis(cr_step, q0, r_priv_cap)
                q_eff = np.hstack([q0, p_i]) if p_i.shape[1] > 0 else q0
            ag, au = wg @ q_eff, wu @ q_eff
            v_i, _ = _top_eigh(_composite_output_cov(ag, au, wd), r_out)

        ad = v_i.T @ wd
        rec = (ag @ q_eff.T, au @ q_eff.T, v_i @ ad)
        t_err = exact_3d_tensor_rel_error((wg, wu, wd), rec, symmetric=True)
        skills[nm] = {
            "p_in": p_i,
            "v_out": v_i,
            "a_g": np.ascontiguousarray(ag),
            "a_u": np.ascontiguousarray(au),
            "a_d": np.ascontiguousarray(ad),
            "r_priv_eff": int(p_i.shape[1]),
            "tensor_rel_err": round(t_err, 5) if math.isfinite(t_err) else None,
        }
    return {"q_shared_in": q0, "r_shared_in": int(q0.shape[1]), "r_priv_in": r_priv_cap, "r_out": min(int(r_out), d_model), "skills": skills}
