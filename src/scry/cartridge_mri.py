# Depends on: __future__, math, typing, numpy, scry.swiglu_tensor.
# Provides: Pure-CPU FP64 gauge-invariant zero-data 3D MRI for SwiGLU Knowledge Cartridges (`canonical_balance_cartridge`, `swiglu_tensor_inner_product`, `analyze_cartridge_anatomy`, `analyze_cartridge_library`, `project_cartridge_onto_basis`, `compute_shared_tucker_capture`).
"""Zero-data FP64 3D weight-geometry MRI for native SwiGLU Knowledge Cartridges & multi-cartridge libraries."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .swiglu_tensor import entropic_scaling_f_theta, project_swiglu_core


def _gini(values: np.ndarray) -> float:
    x = np.sort(np.maximum(np.asarray(values, dtype=np.float64).ravel(), 0.0))
    n = x.size
    total = float(np.sum(x))
    if n == 0 or total <= 1e-30:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x)) / (n * total) - (n + 1.0) / n)


def _spectrum_stats(svals: np.ndarray, shape: tuple[int, int]) -> dict[str, Any]:
    s = np.maximum(np.asarray(svals, dtype=np.float64).ravel(), 0.0)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-30 or s.size == 0:
        return {"frob": 0.0, "erank": 0.0, "r50": 0, "r80": 0, "r90": 0, "r95": 0, "r99": 0, "top1": 0.0, "top8": 0.0, "top32": 0.0, "mp_spikes": 0}
    p = e / tot
    pos = p[p > 1e-18]
    erank = float(math.exp(-float(np.sum(pos * np.log(pos)))))
    cum = np.cumsum(p)
    def _rk(thr: float) -> int:
        return int(np.searchsorted(cum, thr) + 1)
    # Bulk Marchenko-Pastur upper edge estimate from median singular value
    m, n = sorted(int(v) for v in shape)
    gamma = m / max(float(n), 1.0)
    med_e = float(np.median(e))
    mp_edge = med_e * ((1.0 + math.sqrt(gamma)) ** 2) / max(1e-12, (1.0 - 0.25 * gamma))
    mp_spikes = int(np.sum(e > 1.5 * mp_edge)) if med_e > 1e-30 else int(np.sum(p > 1e-4))
    return {
        "frob": round(math.sqrt(tot), 6), "erank": round(erank, 2),
        "r50": _rk(0.50), "r80": _rk(0.80), "r90": _rk(0.90), "r95": _rk(0.95), "r99": _rk(0.99),
        "top1": round(float(cum[0]), 4), "top8": round(float(cum[min(7, cum.size - 1)]), 4),
        "top32": round(float(cum[min(31, cum.size - 1)]), 4), "mp_spikes": mp_spikes,
    }


def canonical_balance_cartridge(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    sort_by_energy: bool = True,
) -> dict[str, Any]:
    """Exact SwiGLU gauge balancing (u_j *= s_j, d_j /= s_j) + neuron energy E_j = ||g_j|| ||u_j|| ||d_j||."""
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Incompatible shapes: gate={wg.shape}, up={wu.shape}, down={wd.shape}")
    g_n = np.linalg.norm(wg, axis=1)
    u_n = np.linalg.norm(wu, axis=1)
    d_n = np.linalg.norm(wd, axis=0)
    active = (g_n > 1e-18) & (u_n > 1e-18) & (d_n > 1e-18)
    scale = np.ones_like(u_n)
    scale[active] = np.sqrt(d_n[active] / u_n[active])
    wg_b = wg.copy()
    wu_b = wu * scale[:, None]
    wd_b = wd / scale[None, :]
    if not np.all(active):
        wg_b[~active, :], wu_b[~active, :], wd_b[:, ~active] = 0.0, 0.0, 0.0
    energy = g_n * u_n * d_n
    raw_du_ratio = np.where(active, d_n / np.maximum(u_n, 1e-30), 0.0)
    if sort_by_energy:
        order = np.argsort(-energy, kind="mergesort")
        wg_b, wu_b, wd_b = wg_b[order], wu_b[order], wd_b[:, order]
        energy, raw_du_ratio, active = energy[order], raw_du_ratio[order], active[order]
    else:
        order = np.arange(wg.shape[0], dtype=np.int64)
    return {"w_gate": wg_b, "w_up": wu_b, "w_down": wd_b, "energy": energy, "raw_du_ratio": raw_du_ratio, "active": active, "order": order}


def swiglu_tensor_inner_product(
    cart_a: tuple[np.ndarray, np.ndarray, np.ndarray],
    cart_b: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    symmetric: bool = True,
) -> float:
    """Exact (P, D, O(D))-invariant 3-tensor inner product <T_A, T_B> via O(d_ff^2 D) Hadamard trick."""
    ga, ua, da = (np.asarray(x, dtype=np.float64) for x in cart_a)
    gb, ub, db = (np.asarray(x, dtype=np.float64) for x in cart_b)
    dd = da.T @ db
    gg = ga @ gb.T
    uu = ua @ ub.T
    if not symmetric:
        return float(np.sum(gg * uu * dd))
    gu = ga @ ub.T
    ug = ua @ gb.T
    return float(0.5 * np.sum((gg * uu + gu * ug) * dd))


def swiglu_tensor_cosine(
    cart_a: tuple[np.ndarray, np.ndarray, np.ndarray],
    cart_b: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    symmetric: bool = True,
) -> float:
    """Exact gauge-invariant 3-tensor cosine between two SwiGLU cartridges in [-1, 1]."""
    na = swiglu_tensor_inner_product(cart_a, cart_a, symmetric=symmetric)
    nb = swiglu_tensor_inner_product(cart_b, cart_b, symmetric=symmetric)
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0
    ab = swiglu_tensor_inner_product(cart_a, cart_b, symmetric=symmetric)
    return float(np.clip(ab / math.sqrt(na * nb), -1.0, 1.0))


def _weighted_gram_cos(m1: np.ndarray, m2: np.ndarray) -> float:
    """Exact Frobenius cosine between M1^T M1 and M2^T M2 (O(D) invariant, rows = neurons)."""
    a = np.asarray(m1, dtype=np.float64)
    b = np.asarray(m2, dtype=np.float64)
    c11 = float(np.sum((a @ a.T) ** 2))
    c22 = float(np.sum((b @ b.T) ** 2))
    if c11 <= 1e-30 or c22 <= 1e-30:
        return 0.0
    c12 = float(np.sum((a @ b.T) ** 2))
    return float(np.clip(c12 / math.sqrt(c11 * c22), 0.0, 1.0))


def analyze_cartridge_anatomy(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    router_w: np.ndarray | None = None,
    router_b: np.ndarray | None = None,
    write_s0_s2: np.ndarray | None = None,
    core_rank: int = 24,
) -> dict[str, Any]:
    """Deep zero-data FP64 anatomy of one SwiGLU Knowledge Cartridge."""
    bal = canonical_balance_cartridge(w_gate, w_up, w_down, sort_by_energy=True)
    wg, wu, wd = bal["w_gate"], bal["w_up"], bal["w_down"]
    e = bal["energy"]
    e2 = e * e
    tot_e2 = float(np.sum(e2))
    d_ff, d_model = wg.shape

    # Neuron energy concentration
    if tot_e2 > 1e-30:
        pe = e2 / tot_e2
        pos = pe[pe > 1e-18]
        n_eff = float(math.exp(-float(np.sum(pos * np.log(pos)))))
        cum_e = np.cumsum(pe)
        n_counts = {f"n{k}": int(np.searchsorted(cum_e, k / 100.0) + 1) for k in (50, 80, 90, 95, 99)}
        dead_frac = float(np.mean(e < 0.01 * float(e[0])))
        max_over_med = float(e[0] / max(float(np.median(e)), 1e-18))
    else:
        n_eff, n_counts, dead_frac, max_over_med = 0.0, {f"n{k}": 0 for k in (50, 80, 90, 95, 99)}, 1.0, 0.0

    # Matrix SVD spectra on balanced legs + joint read [G; U]
    sg = np.linalg.svd(wg, compute_uv=False)
    su = np.linalg.svd(wu, compute_uv=False)
    sd = np.linalg.svd(wd, compute_uv=False)
    gu_stack = np.vstack([wg, wu])
    sgu = np.linalg.svd(gu_stack, compute_uv=False)

    # Gate-Up per-neuron collinearity (does SwiGLU collapse toward 1D ReLU^2 / silu(z)*z?)
    gn = np.linalg.norm(wg, axis=1)
    un = np.linalg.norm(wu, axis=1)
    denom = np.maximum(gn * un, 1e-30)
    gu_cos_row = np.where((gn > 1e-18) & (un > 1e-18), np.sum(wg * wu, axis=1) / denom, 0.0)
    w_norm = e2 / max(tot_e2, 1e-30)
    gu_abs_cos_w = float(np.sum(w_norm * np.abs(gu_cos_row)))
    gu_signed_cos_w = float(np.sum(w_norm * gu_cos_row))

    # Subspace alignments (O(D)-invariant Frobenius Gram cosines)
    align_gu = _weighted_gram_cos(wg, wu)
    align_gd = _weighted_gram_cos(wg, wd.T)
    align_ud = _weighted_gram_cos(wu, wd.T)

    # 3-site SwiGLU core tensor + [SDW] F_theta
    core_info = project_swiglu_core(wg, wu, wd, core_rank=min(core_rank, d_ff, d_model), canonical_balance=False)
    t_norm_sq = swiglu_tensor_inner_product((wg, wu, wd), (wg, wu, wd), symmetric=False)
    t_sym_sq = swiglu_tensor_inner_product((wg, wu, wd), (wg, wu, wd), symmetric=True)
    sdw = entropic_scaling_f_theta(core_info["core"], max_iter=120)

    # Exact neuron-pruned energy retention curve
    prune_ret = {
        str(k): round(float(np.sum(e2[: min(k, d_ff)]) / max(tot_e2, 1e-30)), 5)
        for k in (8, 16, 32, 64, 128, 256, 384)
        if k <= d_ff
    }
    act_ratios = bal["raw_du_ratio"][bal["active"]]
    out: dict[str, Any] = {
        "shape": [d_ff, d_model],
        "neuron_energy": {
            "gini": round(_gini(e), 4), "n_eff": round(n_eff, 2), **n_counts,
            "dead_frac_1pct": round(dead_frac, 4), "max_over_med": round(max_over_med, 2),
            "raw_du_ratio_med": round(float(np.median(act_ratios)), 4) if act_ratios.size else 0.0,
            "prune_e2_retention": prune_ret,
        },
        "spectra": {
            "gate": _spectrum_stats(sg, wg.shape), "up_bal": _spectrum_stats(su, wu.shape),
            "down_bal": _spectrum_stats(sd, wd.shape), "read_gu": _spectrum_stats(sgu, gu_stack.shape),
        },
        "coupling": {
            "neuron_gu_abs_cos_w": round(gu_abs_cos_w, 4), "neuron_gu_signed_cos_w": round(gu_signed_cos_w, 4),
            "gram_cos_gu": round(align_gu, 4), "gram_cos_gd": round(align_gd, 4), "gram_cos_ud": round(align_ud, 4),
            "sym_over_asym_tensor": round(t_sym_sq / max(t_norm_sq, 1e-30), 4),
        },
        "tensor_3d": {
            "full_frob": round(math.sqrt(max(t_norm_sq, 0.0)), 6), "core_rank": core_info["core_rank"],
            "core_capture_frac": round((core_info["core_frob"] ** 2) / max(t_norm_sq, 1e-30), 4),
            "sdw_f_theta": round(float(sdw["f_theta"]), 4),
        },
    }
    if router_w is not None:
        rw = np.asarray(router_w, dtype=np.float64).reshape(1, -1)
        out["router"] = {
            "norm": round(float(np.linalg.norm(rw)), 5),
            "bias": round(float(np.asarray(router_b, dtype=np.float64).ravel()[0]), 5) if router_b is not None else None,
            "gram_cos_gate": round(_weighted_gram_cos(rw, wg), 4),
            "gram_cos_up": round(_weighted_gram_cos(rw, wu), 4),
            "gram_cos_down": round(_weighted_gram_cos(rw, wd.T), 4),
        }
    if write_s0_s2 is not None:
        out["write_s0_s2"] = [round(float(v), 5) for v in np.asarray(write_s0_s2, dtype=np.float64).ravel()]
    return out


def project_cartridge_onto_basis(
    mat_rows: np.ndarray,
    basis_cols: np.ndarray,
) -> float:
    """Fraction of squared Frobenius energy of rows of `mat_rows` (N, D) lying inside orthonormal columns `basis_cols` (D, R)."""
    m = np.asarray(mat_rows, dtype=np.float64)
    q = np.asarray(basis_cols, dtype=np.float64)
    tot = float(np.sum(m * m))
    if tot <= 1e-30:
        return 0.0
    proj = m @ q
    return float(np.clip(float(np.sum(proj * proj)) / tot, 0.0, 1.0))


def compute_shared_tucker_capture(
    matrices: Mapping[str, np.ndarray],
    ranks: Sequence[int] = (16, 32, 64, 128, 256, 384, 512),
) -> dict[str, Any]:
    """Measure global shared-basis energy capture + leave-one-out transfer across M cartridges."""
    names = sorted(matrices.keys())
    if not names:
        return {"n_carts": 0, "ranks": {}, "loo_transfer": {}}
    # Unit-Frobenius normalize each cartridge so shared basis weights every skill equally
    normed = {}
    d_model = None
    for nm in names:
        m = np.asarray(matrices[nm], dtype=np.float64)
        d_model = m.shape[1]
        fn = float(np.linalg.norm(m))
        normed[nm] = m / max(fn, 1e-30)

    # Global covariance G = sum_i M_i^T M_i
    cov_per = {nm: normed[nm].T @ normed[nm] for nm in names}
    cov_all = sum(cov_per.values())
    evals, evecs = np.linalg.eigh(0.5 * (cov_all + cov_all.T))
    order = np.argsort(-evals)
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    valid_ranks = [int(r) for r in ranks if int(r) <= int(d_model)]

    rank_summary: dict[str, Any] = {}
    for r in valid_ranks:
        q = evecs[:, :r]
        caps = {nm: round(project_cartridge_onto_basis(normed[nm], q), 4) for nm in names}
        vals = list(caps.values())
        rank_summary[str(r)] = {
            "mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4), "per_cart": caps,
        }

    # Leave-one-out basis transfer: does an UNSEEN cartridge live in the other M-1 cartridges' subspace?
    loo: dict[str, dict[str, float]] = {str(r): {} for r in valid_ranks}
    if len(names) >= 2:
        for nm in names:
            cov_loo = cov_all - cov_per[nm]
            ev_l, ec_l = np.linalg.eigh(0.5 * (cov_loo + cov_loo.T))
            ord_l = np.argsort(-ev_l)
            ec_l = ec_l[:, ord_l]
            for r in valid_ranks:
                loo[str(r)][nm] = round(project_cartridge_onto_basis(normed[nm], ec_l[:, :r]), 4)

    loo_agg = {
        rk: {"mean": round(float(np.mean(list(d.values()))), 4), "min": round(float(np.min(list(d.values()))), 4)}
        for rk, d in loo.items()
        if d
    }
    return {
        "n_carts": len(names),
        "global_spectrum": _spectrum_stats(np.sqrt(evals), (len(names) * 768, int(d_model))),
        "shared_capture": rank_summary, "loo_transfer": loo_agg,
    }


def analyze_cartridge_library(
    cartridges: Mapping[str, Mapping[str, np.ndarray]],
    *,
    host_bases: Mapping[str, np.ndarray] | None = None,
    ranks: Sequence[int] = (16, 32, 64, 128, 256, 384, 512),
) -> dict[str, Any]:
    """Full zero-data multi-cartridge library MRI: shared Tucker bases, pairwise 3D cosines, Regulator & host alignment."""
    names = sorted(cartridges.keys())
    balanced: dict[str, dict[str, Any]] = {}
    per_cart: dict[str, Any] = {}
    read_mats, write_mats, gate_mats, up_mats = {}, {}, {}, {}

    for nm in names:
        c = cartridges[nm]
        wg, wu, wd = c["gate_proj.weight"], c["up_proj.weight"], c["down_proj.weight"]
        rw = c.get("router.weight")
        rb = c.get("router.bias")
        ws = c.get("write_s0_s2")
        bal = canonical_balance_cartridge(wg, wu, wd, sort_by_energy=True)
        balanced[nm] = bal
        per_cart[nm] = analyze_cartridge_anatomy(wg, wu, wd, router_w=rw, router_b=rb, write_s0_s2=ws)
        gate_mats[nm] = bal["w_gate"]
        up_mats[nm] = bal["w_up"]
        read_mats[nm] = np.vstack([bal["w_gate"], bal["w_up"]])
        write_mats[nm] = bal["w_down"].T

    n = len(names)
    gram_read = np.eye(n, dtype=np.float64)
    gram_write = np.eye(n, dtype=np.float64)
    tensor_sym = np.eye(n, dtype=np.float64)
    router_cos = np.eye(n, dtype=np.float64)

    for i in range(n):
        ni = names[i]
        bi = balanced[ni]
        ci = (bi["w_gate"], bi["w_up"], bi["w_down"])
        ri = cartridges[ni].get("router.weight")
        for j in range(i + 1, n):
            nj = names[j]
            bj = balanced[nj]
            cj = (bj["w_gate"], bj["w_up"], bj["w_down"])
            gr = _weighted_gram_cos(read_mats[ni], read_mats[nj])
            gw = _weighted_gram_cos(write_mats[ni], write_mats[nj])
            tc = swiglu_tensor_cosine(ci, cj, symmetric=True)
            gram_read[i, j] = gram_read[j, i] = gr
            gram_write[i, j] = gram_write[j, i] = gw
            tensor_sym[i, j] = tensor_sym[j, i] = tc
            rj = cartridges[nj].get("router.weight")
            if ri is not None and rj is not None:
                a, b = np.asarray(ri, dtype=np.float64).ravel(), np.asarray(rj, dtype=np.float64).ravel()
                rc = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))
                router_cos[i, j] = router_cos[j, i] = rc

    # m-way Regulators (det(G)^(1/m))
    def _reg(mat: np.ndarray) -> float:
        ev = np.maximum(np.linalg.eigvalsh(0.5 * (mat + mat.T)), 1e-18)
        return float(math.exp(float(np.mean(np.log(ev)))))

    host_align: dict[str, dict[str, dict[str, float]]] = {}
    if host_bases:
        for bname, basis in host_bases.items():
            q = np.asarray(basis, dtype=np.float64)
            host_align[bname] = {
                nm: {
                    "read": round(project_cartridge_onto_basis(read_mats[nm], q), 4),
                    "write": round(project_cartridge_onto_basis(write_mats[nm], q), 4),
                    "gate": round(project_cartridge_onto_basis(gate_mats[nm], q), 4),
                    "up": round(project_cartridge_onto_basis(up_mats[nm], q), 4),
                }
                for nm in names
            }

    return {
        "names": names, "per_cart": per_cart,
        "shared_tucker": {
            "read_gu": compute_shared_tucker_capture(read_mats, ranks=ranks),
            "write_down": compute_shared_tucker_capture(write_mats, ranks=ranks),
            "gate": compute_shared_tucker_capture(gate_mats, ranks=ranks),
            "up_bal": compute_shared_tucker_capture(up_mats, ranks=ranks),
        },
        "pairwise": {
            "gram_read": np.round(gram_read, 4).tolist(), "gram_write": np.round(gram_write, 4).tolist(),
            "tensor_3d_sym_cos": np.round(tensor_sym, 4).tolist(), "router_cos": np.round(router_cos, 4).tolist(),
        },
        "regulators": {
            "read_regulator": round(_reg(gram_read), 5), "write_regulator": round(_reg(gram_write), 5),
            "tensor_3d_regulator": round(_reg(tensor_sym), 5),
        },
        "host_alignment": host_align,
    }
