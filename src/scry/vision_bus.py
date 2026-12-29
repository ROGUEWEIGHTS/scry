# Depends on: __future__, math, typing, numpy.
# Provides: Pure-FP64 zero-data multimodal Vision->LLM bus geometry (`analyze_projector_vs_text`, `analyze_layer_visual_bus`, `analyze_moe_visual_routers`, `analyze_deepstack_orthogonality`).
"""Pure-FP64 zero-data scry multimodal Vision-to-LLM bus tracing math."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _gini(vals: np.ndarray) -> float:
    v = np.sort(np.abs(np.asarray(vals, dtype=np.float64).reshape(-1)))
    tot = float(np.sum(v))
    if v.size == 0 or tot <= 1e-30:
        return 0.0
    idx = np.arange(1, v.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v)) / (v.size * tot) - (v.size + 1.0) / v.size)


def randomized_svd(mat: np.ndarray, rank: int = 128, n_iter: int = 2, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(mat, dtype=np.float64)
    m, n = a.shape
    r = min(rank, m, n)
    if min(m, n) <= r + 16:
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        return u[:, :r], s[:r], vt[:r, :]
    rng = np.random.default_rng(seed)
    k = min(min(m, n), r + 16)
    if m <= n:
        om = rng.standard_normal((n, k))
        y = a @ om
        for _ in range(n_iter):
            q, _ = np.linalg.qr(y)
            y = a @ (a.T @ q)
        q, _ = np.linalg.qr(y)
        ub, s, vt = np.linalg.svd(q.T @ a, full_matrices=False)
        return (q @ ub)[:, :r], s[:r], vt[:r, :]
    om = rng.standard_normal((m, k))
    y = a.T @ om
    for _ in range(n_iter):
        q, _ = np.linalg.qr(y)
        y = a.T @ (a @ q)
    q, _ = np.linalg.qr(y)
    u, s, vtb = np.linalg.svd(a @ q, full_matrices=False)
    return u[:, :r], s[:r], (vtb @ q.T)[:r, :]


def top_basis(mat: np.ndarray, rank: int = 64, side: str = "left", seed: int = 7) -> np.ndarray:
    u, _, vt = randomized_svd(mat, rank=rank, n_iter=2, seed=seed)
    return u if side == "left" else vt.T


def enrichment(w: np.ndarray, u: np.ndarray, side: str = "right") -> float:
    w64 = np.asarray(w, dtype=np.float64)
    u64 = np.asarray(u, dtype=np.float64)
    denom = float(np.sum(w64 * w64))
    if denom <= 1e-30 or u64.size == 0:
        return 0.0
    d, r = u64.shape
    proj = (w64 @ u64) if side == "right" else (u64.T @ w64)
    return float((d / max(r, 1)) * (float(np.sum(proj * proj)) / denom))


def principal_angles(u_a: np.ndarray, u_b: np.ndarray) -> dict[str, float]:
    c = np.clip(np.linalg.svd(u_a.T @ u_b, compute_uv=False), 0.0, 1.0)
    return {
        "mean_cos": round(float(np.mean(c)), 5),
        "mean_cos2": round(float(np.mean(c ** 2)), 5),
        "max_cos": round(float(np.max(c)), 5),
        "expected_rand_cos2": round(float(u_b.shape[1] / max(u_a.shape[0], 1)), 5),
    }


def analyze_projector_vs_text(
    w_proj: np.ndarray,
    b_proj: np.ndarray | None,
    we_rows: np.ndarray,
    wu_rows: np.ndarray | None,
    rank: int = 64,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure vision-projector output subspace U_vis vs text W_E and output W_U subspaces."""
    wp = np.asarray(w_proj, dtype=np.float64)
    u_vis, s, _ = randomized_svd(wp, rank=max(rank, 128), n_iter=2)
    e_tot = max(float(np.sum(wp * wp)), 1e-30)
    s2 = s ** 2
    p = s2 / max(float(np.sum(s2)), 1e-30)
    erank = math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30)))))
    u_vis_r = u_vis[:, :rank]
    u_we = top_basis(we_rows, rank=rank, side="right")
    u_wu = top_basis(wu_rows, rank=rank, side="right") if wu_rows is not None else u_we

    mean_e = np.mean(np.asarray(we_rows, dtype=np.float64), axis=0)
    bias_cos, bias_norm = None, None
    if b_proj is not None:
        b64 = np.asarray(b_proj, dtype=np.float64).reshape(-1)
        bias_norm = round(float(np.linalg.norm(b64)), 4)
        bias_cos = round(float(np.dot(b64, mean_e) / (np.linalg.norm(b64) * np.linalg.norm(mean_e) + 1e-12)), 5)

    proj_on_we = float(np.sum((u_we.T @ wp) ** 2) / e_tot)
    rep = {
        "shape": [int(wp.shape[0]), int(wp.shape[1])],
        "fro": round(math.sqrt(e_tot), 4),
        "smax": round(float(s[0]), 4),
        "top64_energy": round(float(np.sum(s2[:64]) / e_tot), 5),
        "erank_128": round(erank, 2),
        "vis_on_WE_enrichment": round(enrichment(wp, u_we, side="left"), 4),
        "vis_on_WU_enrichment": round(enrichment(wp, u_wu, side="left"), 4),
        "vis_energy_in_WE64_frac": round(proj_on_we, 5),
        "vis64_vs_WE64_angles": principal_angles(u_vis_r, u_we),
        "vis64_vs_WU64_angles": principal_angles(u_vis_r, u_wu),
        "WE64_vs_WU64_angles": principal_angles(u_we, u_wu),
        "bias_norm": bias_norm,
        "bias_vs_mean_WE_cos": bias_cos,
    }
    return rep, {"U_vis": u_vis_r, "U_WE": u_we, "U_WU": u_wu}


def analyze_layer_visual_bus(
    layer_mats: dict[str, np.ndarray],
    u_vis: np.ndarray,
    u_we: np.ndarray,
    *,
    head_dim: int = 0,
    gated_q: bool = False,
) -> dict[str, Any]:
    """Measure read/write enrichment on U_vis vs U_WE across a layer's attention, linear-attn, and MLP projections."""
    out: dict[str, Any] = {}
    for name, mat in layer_mats.items():
        side = "left" if any(t in name for t in ("o_proj", "out_proj", "down_proj")) else "right"
        ev = enrichment(mat, u_vis, side=side)
        et = enrichment(mat, u_we, side=side)
        rec: dict[str, Any] = {
            "side": side, "vis_enr": round(ev, 4), "txt_enr": round(et, 4),
            "vis_over_txt": round(ev / max(et, 1e-6), 4),
        }
        if head_dim > 0 and name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w64 = np.asarray(mat, dtype=np.float64)
            if name == "o_proj":
                nh = w64.shape[1] // head_dim
                heads = [w64[:, h * head_dim : (h + 1) * head_dim] for h in range(nh)]
            elif name == "q_proj" and gated_q:
                nh = w64.shape[0] // (2 * head_dim)
                rs = w64.reshape(nh, 2, head_dim, w64.shape[1])
                heads = [rs[h, 0] for h in range(nh)]
            else:
                nh = w64.shape[0] // head_dim
                heads = [w64[h * head_dim : (h + 1) * head_dim, :] for h in range(nh)]
            hv = [enrichment(hm, u_vis, side=side) for hm in heads]
            ht = [enrichment(hm, u_we, side=side) for hm in heads]
            ratios = [v / max(t, 1e-6) for v, t in zip(hv, ht)]
            top_h = int(np.argmax(ratios))
            rec["head_vis_enr_max"] = round(max(hv), 4)
            rec["head_vis_enr_gini"] = round(_gini(np.asarray(hv)), 4)
            rec["head_top_vis_over_txt"] = round(ratios[top_h], 4)
            rec["head_top_idx"] = top_h
        out[name] = rec
    return out


def analyze_moe_visual_routers(
    routers_by_layer: dict[int, np.ndarray],
    u_vis: np.ndarray,
    u_we: np.ndarray,
    top_k: int = 15,
) -> dict[str, Any]:
    """Scan MoE routers `[E, D]` across depth against U_vis vs U_WE to discover zero-data Visual Experts."""
    d, r = u_vis.shape
    scale = d / max(r, 1)
    by_layer: dict[str, Any] = {}
    all_experts: list[dict[str, Any]] = []
    all_vis_enrs: list[float] = []

    for li in sorted(routers_by_layer.keys()):
        rm = np.asarray(routers_by_layer[li], dtype=np.float64)
        n2 = np.maximum(np.sum(rm * rm, axis=1), 1e-30)
        vis_e = scale * (np.sum((rm @ u_vis) ** 2, axis=1) / n2)
        txt_e = scale * (np.sum((rm @ u_we) ** 2, axis=1) / n2)
        sel = vis_e / np.maximum(txt_e, 1e-6)
        best_e = int(np.argmax(vis_e))
        by_layer[f"L{li:02d}"] = {
            "n_experts": int(rm.shape[0]),
            "vis_enr_mean": round(float(np.mean(vis_e)), 4),
            "vis_enr_max": round(float(vis_e[best_e]), 4),
            "vis_enr_best_e": best_e,
            "txt_enr_mean": round(float(np.mean(txt_e)), 4),
            "vis_over_txt_mean": round(float(np.mean(vis_e) / max(float(np.mean(txt_e)), 1e-6)), 4),
            "vis_enr_gini": round(_gini(vis_e), 4),
            "n_experts_vis_gt2x": int(np.sum(vis_e > 2.0)),
            "n_experts_sel_gt2x": int(np.sum((vis_e > 1.5) & (sel > 2.0))),
        }
        all_vis_enrs.extend(vis_e.tolist())
        for ei in range(rm.shape[0]):
            if vis_e[ei] > 1.8:
                all_experts.append({
                    "layer": li, "expert": ei,
                    "vis_enr": round(float(vis_e[ei]), 4),
                    "txt_enr": round(float(txt_e[ei]), 4),
                    "vis_over_txt": round(float(sel[ei]), 4),
                })

    all_experts.sort(key=lambda x: (x["vis_enr"], x["vis_over_txt"]), reverse=True)
    top_by_sel = sorted(all_experts, key=lambda x: (x["vis_over_txt"], x["vis_enr"]), reverse=True)[:top_k]
    return {
        "n_layers": len(routers_by_layer),
        "total_experts": len(all_vis_enrs),
        "global_vis_enr_mean": round(float(np.mean(all_vis_enrs)), 4) if all_vis_enrs else 0.0,
        "global_vis_enr_max": round(float(np.max(all_vis_enrs)), 4) if all_vis_enrs else 0.0,
        "global_vis_enr_gini": round(_gini(np.asarray(all_vis_enrs)), 4) if all_vis_enrs else 0.0,
        "top_by_vis_enr": all_experts[:top_k],
        "top_by_vis_selectivity": top_by_sel,
        "by_layer": by_layer,
    }


def analyze_deepstack_orthogonality(
    mergers: dict[str, np.ndarray],
    u_we: np.ndarray,
    u_wu: np.ndarray,
    rank: int = 64,
) -> dict[str, Any]:
    """Compute pairwise principal-angle matrix across multi-layer DeepStack vision mergers."""
    names = sorted(mergers.keys())
    bases = {n: top_basis(mergers[n], rank=rank, side="left") for n in names}
    pairwise: dict[str, dict[str, Any]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pairwise[f"{a}__vs__{b}"] = principal_angles(bases[a], bases[b])
    per_merger = {
        n: {
            "on_WE_enr": round(enrichment(mergers[n], u_we, side="left"), 4),
            "on_WU_enr": round(enrichment(mergers[n], u_wu, side="left"), 4),
            "fro": round(float(np.linalg.norm(mergers[n])), 4),
        }
        for n in names
    }
    return {"per_merger": per_merger, "pairwise_angles": pairwise}
