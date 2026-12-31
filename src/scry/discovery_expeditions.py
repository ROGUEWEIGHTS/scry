# Depends on: __future__, math, typing, numpy, scry.discovery_trilogy.
# Provides: Pure-CPU FP64 zero-data `scry` Discovery Expeditions 4 & 5 (`census_dormant_heads_and_conduits`, `predict_loop_spectral_resonance`) implementing `R1+R2` dormant specialist-head / silent 2-hop quiver conduit census with weight-shuffled negative controls & BH-FDR, and `R3` recurrent-core eigenmode period prediction (`T = 2*pi/|theta|`) with frozen SHA-256 `G0` manifests.
"""Pure-CPU FP64 zero-data scry Expeditions 4 (Dormant Conduits) & 5 (Loop Spectral Resonance)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .discovery_trilogy import sign_g0_prediction


def _bh_fdr_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank in range(m, 0, -1):
        idx = int(order[rank - 1])
        running = min(running, float(arr[idx]) * m / float(rank))
        adj[idx] = min(1.0, max(0.0, running))
    return [round(float(x), 6) for x in adj]


def _extract_head_mats(
    weights: Mapping[str, np.ndarray],
    prefix: str,
    n_heads: int,
    n_kv_heads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return `(W_q, W_k, W_v, W_o)` shaped `[H, d_h, D]` and `W_o [H, D, d_h]` for one attention layer."""
    k_q = f"{prefix}.attn.q_proj.weight"
    k_k = f"{prefix}.attn.k_proj.weight"
    k_v = f"{prefix}.attn.v_proj.weight"
    k_o = f"{prefix}.attn.o_proj.weight"
    if not (k_q in weights and k_k in weights and k_v in weights and k_o in weights):
        return None
    wq = np.asarray(weights[k_q], dtype=np.float64)
    wk = np.asarray(weights[k_k], dtype=np.float64)
    wv = np.asarray(weights[k_v], dtype=np.float64)
    wo = np.asarray(weights[k_o], dtype=np.float64)
    d_model = int(wo.shape[0])
    d_h = int(wq.shape[0]) // int(n_heads)
    gqa = max(1, int(n_heads) // max(1, int(n_kv_heads)))
    q_h = wq.reshape(n_heads, d_h, d_model)
    k_h = np.repeat(wk.reshape(n_kv_heads, d_h, d_model), gqa, axis=0)
    v_h = np.repeat(wv.reshape(n_kv_heads, d_h, d_model), gqa, axis=0)
    o_h = wo.reshape(d_model, n_heads, d_h).transpose(1, 0, 2)  # [H, D, d_h]
    return q_h, k_h, v_h, o_h


def _discover_layer_prefixes(weights: Mapping[str, np.ndarray]) -> list[str]:
    prefixes = sorted(
        {k[: -len(".attn.o_proj.weight")] for k in weights if k.endswith(".attn.o_proj.weight")},
        key=lambda p: (0 if p.startswith("prelude") else (1 if p.startswith("core") else 2), p),
    )
    return prefixes


def census_dormant_heads_and_conduits(
    weights: Mapping[str, np.ndarray],
    *,
    n_heads: int,
    n_kv_heads: int,
    top_k_heads: int = 6,
    top_k_conduits: int = 8,
    n_null_shuffles: int = 32,
    seed: int = 20261231,
) -> dict[str, Any]:
    """`Exp 4` (`R1 + R2`): Zero-data census of sharp specialist heads & 2-hop quiver conduits vs shuffled null."""
    rng = np.random.default_rng(int(seed))
    prefixes = _discover_layer_prefixes(weights)
    layer_mats: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    head_rows: list[dict[str, Any]] = []

    for pref in prefixes:
        mats = _extract_head_mats(weights, pref, n_heads, n_kv_heads)
        if mats is None:
            continue
        q_h, k_h, v_h, o_h = mats
        layer_mats.append((pref, q_h, k_h, v_h, o_h))
        o_norms = np.linalg.norm(o_h, axis=(1, 2))
        v_norms = np.linalg.norm(v_h, axis=(1, 2))
        mean_o = max(float(np.mean(o_norms)), 1e-12)
        for hi in range(n_heads):
            # Spectral concentration (top-1 singular value share) of W_O * W_V in small d_h x d_h Gram!
            # Gauge-invariant eigenvalues of M = (W_V @ W_O) [d_h, d_h] and singular values of W_O^T W_O
            gram_o = o_h[hi].T @ o_h[hi]
            evals_o = np.maximum(np.linalg.eigvalsh(gram_o), 0.0)
            s_o = np.sqrt(evals_o)
            frob_o = float(o_norms[hi])
            top1_share = float(s_o[-1] / max(frob_o, 1e-12))
            p_s = evals_o / max(float(np.sum(evals_o)), 1e-12)
            p_s = p_s[p_s > 1e-12]
            erank_o = float(math.exp(-float(np.sum(p_s * np.log(p_s))))) if p_s.size else 0.0
            # Specialist sharpness: high relative norm + low effective rank (concentrated subspace)
            rel_norm = frob_o / mean_o
            sharpness = rel_norm * top1_share / max(math.sqrt(max(erank_o, 1.0)), 1.0)
            head_rows.append({
                "site_id": f"{pref}.head_{hi}",
                "layer": pref,
                "head_idx": hi,
                "wo_norm": round(frob_o, 5),
                "wv_norm": round(float(v_norms[hi]), 5),
                "rel_layer_norm": round(rel_norm, 5),
                "top1_sv_share": round(top1_share, 5),
                "erank_o": round(erank_o, 4),
                "specialist_sharpness": round(sharpness, 6),
            })

    # R2: Silent 2-hop Quiver Conduits across adjacent layers (W_O[l, h1] -> W_V[l+1, h2] & W_Q[l+1, h2])
    conduit_rows: list[dict[str, Any]] = []
    for li in range(len(layer_mats) - 1):
        p_src, _, _, _, o_src = layer_mats[li]
        p_dst, q_dst, _, v_dst, _ = layer_mats[li + 1]
        d_model = int(o_src.shape[1])
        # Normalized unit columns for gauge-invariant cosine conduit strength
        o_flat = o_src.reshape(n_heads, d_model, -1)
        o_n = np.maximum(np.linalg.norm(o_flat, axis=(1, 2)), 1e-12)
        v_n = np.maximum(np.linalg.norm(v_dst, axis=(1, 2)), 1e-12)
        q_n = np.maximum(np.linalg.norm(q_dst, axis=(1, 2)), 1e-12)

        # Compute full [H_src, H_dst] V-composition and Q-composition Frobenius norms via fast einsum
        # M_v[h1, h2, a, b] = sum_d v_dst[h2, a, d] * o_src[h1, d, b]
        mv = np.einsum("iad,hdb->hiab", v_dst, o_src, optimize=True)
        mq = np.einsum("iad,hdb->hiab", q_dst, o_src, optimize=True)
        v_comp = np.linalg.norm(mv, axis=(2, 3)) / (o_n[:, None] * v_n[None, :])
        q_comp = np.linalg.norm(mq, axis=(2, 3)) / (o_n[:, None] * q_n[None, :])
        total_comp = np.maximum(v_comp, q_comp)

        # Shuffled-coordinate negative control (preserves exact per-head Frobenius norms & spectra!)
        null_vals: list[float] = []
        n_pairs_per_shuf = max(32, min(64, n_heads * n_heads))
        for _ in range(int(n_null_shuffles)):
            perm = rng.permutation(d_model)
            h1s = rng.integers(0, n_heads, size=n_pairs_per_shuf)
            h2s = rng.integers(0, n_heads, size=n_pairs_per_shuf)
            for h1, h2 in zip(h1s, h2s):
                sv = np.linalg.norm(v_dst[h2][:, perm] @ o_src[h1]) / (o_n[h1] * v_n[h2])
                sq = np.linalg.norm(q_dst[h2][:, perm] @ o_src[h1]) / (o_n[h1] * q_n[h2])
                null_vals.append(float(max(sv, sq)))
        null_arr = np.asarray(null_vals, dtype=np.float64)
        null_mean = float(np.mean(null_arr)) if null_arr.size else 0.0
        null_std = max(float(np.std(null_arr)), 1e-8)

        # Keep top conduits per transition
        flat_idx = np.argsort(total_comp.ravel())[::-1][: min(top_k_conduits, total_comp.size)]
        for fi in flat_idx:
            h1, h2 = divmod(int(fi), n_heads)
            score = float(total_comp[h1, h2])
            emp_p = float((1 + np.sum(null_arr >= score)) / (null_arr.size + 1))
            conduit_rows.append({
                "conduit_id": f"{p_src}.head_{h1}->{p_dst}.head_{h2}",
                "src_site": f"{p_src}.head_{h1}",
                "dst_site": f"{p_dst}.head_{h2}",
                "v_comp_cos": round(float(v_comp[h1, h2]), 6),
                "q_comp_cos": round(float(q_comp[h1, h2]), 6),
                "conduit_strength": round(score, 6),
                "null_mean": round(null_mean, 6),
                "z_vs_shuffled_null": round((score - null_mean) / null_std, 4),
                "emp_p_value": round(emp_p, 6),
            })

    # BH-FDR across all candidate conduits
    conduit_rows.sort(key=lambda r: (-r["z_vs_shuffled_null"], r["conduit_id"]))
    qvals = _bh_fdr_adjust([r["emp_p_value"] for r in conduit_rows])
    for r, qv in zip(conduit_rows, qvals):
        r["bh_fdr_q"] = qv

    head_rows.sort(key=lambda r: (-r["specialist_sharpness"], r["site_id"]))
    nominated_heads = head_rows[: int(top_k_heads)]
    nom_ids = {r["site_id"] for r in nominated_heads}
    # Norm-matched controls in the same layers (excluding nominated)
    ctrl_heads: list[dict[str, Any]] = []
    used_ctrl: set[str] = set()
    for nh in nominated_heads:
        cands = [r for r in head_rows if r["layer"] == nh["layer"] and r["site_id"] not in nom_ids and r["site_id"] not in used_ctrl]
        if cands:
            best = min(cands, key=lambda r: abs(r["wo_norm"] - nh["wo_norm"]))
            ctrl_heads.append(best)
            used_ctrl.add(best["site_id"])

    payload = {
        "expedition": "Exp4_Dormant_Heads_And_Silent_Conduits_R1_R2",
        "n_layers_scanned": len(layer_mats),
        "n_heads_scanned": len(head_rows),
        "nominated_specialist_heads": nominated_heads,
        "norm_matched_control_heads": ctrl_heads,
        "top_silent_conduits": conduit_rows[: int(top_k_conduits)],
        "n_fdr_significant_conduits_005": sum(1 for r in conduit_rows if r["bh_fdr_q"] <= 0.05),
    }
    payload["g0_sha256"] = sign_g0_prediction(payload)
    return payload


def _extract_linear_core_operator(
    weights: Mapping[str, np.ndarray],
    *,
    n_heads: int,
    n_kv_heads: int,
    subspace_dim: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a reduced-dimension (`r x r`) linearized single-loop operator `J_core` from static weights."""
    core_prefixes = [p for p in _discover_layer_prefixes(weights) if p.startswith("core")]
    if not core_prefixes:
        core_prefixes = _discover_layer_prefixes(weights)
    if not core_prefixes:
        raise ValueError("No attention layers found in weights for spectral resonance scan")

    # Determine d_model from first core layer
    first = _extract_head_mats(weights, core_prefixes[0], n_heads, n_kv_heads)
    assert first is not None
    d_model = int(first[3].shape[1])

    # Check for explicit Householder / SO(2) loop rotation weights (Loom v1.2/v1.3/v1.5/v1.6!)
    rot_keys = [k for k in sorted(weights) if any(tok in k for tok in ("u1_proj", "du_proj", "orth_down", "givens", "rot_"))]
    meta: dict[str, Any] = {"core_layers": core_prefixes, "d_model": d_model, "rotation_param_keys": rot_keys[:12]}

    # Accumulate static attention OV map per layer: M_l = sum_h W_O[h] W_V[h] (divided by n_heads for scale)
    # Build orthonormal basis Q [D, r] from dominant singular vectors of the stacked core OV updates!
    ov_mats: list[np.ndarray] = []
    for pref in core_prefixes:
        mats = _extract_head_mats(weights, pref, n_heads, n_kv_heads)
        if mats is None:
            continue
        _, _, v_h, o_h = mats
        # Sum_h O_h @ V_h: [D, D]
        m_ov = np.einsum("hdk,hkj->dj", o_h, v_h, optimize=True) / max(float(n_heads), 1.0)
        ov_mats.append(m_ov)

    r = min(int(subspace_dim), d_model)
    # Use exact SVD of mean OV operator when d_model <= 256, or randomized range finder for d_model > 256
    if d_model <= 256:
        j_full = np.eye(d_model, dtype=np.float64)
        for m_ov in ov_mats:
            j_full = (np.eye(d_model, dtype=np.float64) + m_ov) @ j_full
        return j_full, meta

    rng = np.random.default_rng(20261231)
    omega = rng.standard_normal((d_model, r + 12))
    y = np.zeros_like(omega)
    for m_ov in ov_mats:
        y = y + (m_ov @ omega)
    q_basis, _ = np.linalg.qr(y, mode="reduced")
    q_basis = q_basis[:, :r]  # [D, r]
    # Compose reduced single-loop propagator J_r = prod_l (I_r + Q^T M_l Q)
    j_red = np.eye(r, dtype=np.float64)
    for m_ov in ov_mats:
        m_r = q_basis.T @ (m_ov @ q_basis)
        j_red = (np.eye(r, dtype=np.float64) + m_r) @ j_red
    meta["reduced_subspace_dim"] = r
    return j_red, meta


def predict_loop_spectral_resonance(
    weights: Mapping[str, np.ndarray],
    *,
    n_heads: int,
    n_kv_heads: int,
    candidate_periods: Sequence[int] = (2, 3, 4, 5, 6, 8),
    subspace_dim: int = 64,
    explicit_operator: np.ndarray | None = None,
) -> dict[str, Any]:
    """`Exp 5` (`R3`): Predict cyclic resonance periods `T = 2*pi/|theta|` from static core eigenmodes."""
    if explicit_operator is not None:
        j_op = np.asarray(explicit_operator, dtype=np.float64)
        meta = {"source": "explicit_operator", "dim": int(j_op.shape[0])}
    else:
        j_op, meta = _extract_linear_core_operator(weights, n_heads=n_heads, n_kv_heads=n_kv_heads, subspace_dim=subspace_dim)

    evals = np.linalg.eigvals(j_op)
    mags = np.abs(evals)
    angles = np.abs(np.angle(evals))  # [0, pi]
    # Keep oscillatory modes with non-trivial phase (|theta| > 0.05 rad)
    osc_mask = angles > 0.05
    osc_evals = evals[osc_mask]
    osc_mags = mags[osc_mask]
    osc_angles = angles[osc_mask]

    if osc_evals.size > 0:
        # Rank oscillatory modes by spectral modulus * sin(|theta|) (strongest sustained rotation)
        mode_strength = osc_mags * np.sin(np.minimum(osc_angles, math.pi / 2.0))
        order = np.argsort(mode_strength)[::-1]
        top_modes = []
        for idx in order[:8]:
            th = float(osc_angles[idx])
            top_modes.append({
                "modulus": round(float(osc_mags[idx]), 5),
                "theta_rad": round(th, 5),
                "predicted_period": round(2.0 * math.pi / max(th, 1e-6), 4),
                "half_period": round(math.pi / max(th, 1e-6), 4),
                "resonance_strength": round(float(mode_strength[idx]), 5),
            })
        dom_theta = float(osc_angles[order[0]])
        dom_period = float(2.0 * math.pi / max(dom_theta, 1e-6))
    else:
        top_modes = []
        dom_theta = 0.0
        dom_period = float("inf")

    # Score every candidate integer period m by spectral alignment with all oscillatory modes!
    period_scores: list[dict[str, Any]] = []
    for per in candidate_periods:
        target_theta = 2.0 * math.pi / float(per)
        if osc_angles.size > 0:
            # Circular kernel alignment weighted by mode modulus
            dist = np.abs(osc_angles - target_theta)
            align = float(np.sum(osc_mags * np.exp(-0.5 * (dist / 0.25) ** 2)) / max(float(np.sum(osc_mags)), 1e-12))
            min_err = float(np.min(dist))
        else:
            align, min_err = 0.0, math.pi
        period_scores.append({
            "period": int(per),
            "target_theta_rad": round(target_theta, 5),
            "spectral_alignment": round(align, 6),
            "min_phase_err_rad": round(min_err, 5),
            "norm_control_score": round(1.0 / float(per), 6),
        })
    period_scores.sort(key=lambda r: (-r["spectral_alignment"], r["period"]))

    payload = {
        "expedition": "Exp5_Loop_Spectral_Resonance_R3",
        "operator_meta": meta,
        "spectral_radius": round(float(np.max(mags)) if mags.size else 0.0, 5),
        "oscillatory_fraction": round(float(np.mean(osc_mask)) if mags.size else 0.0, 5),
        "dominant_theta_rad": round(dom_theta, 5),
        "dominant_period": None if not math.isfinite(dom_period) else round(dom_period, 4),
        "top_oscillatory_modes": top_modes,
        "ranked_periods": period_scores,
    }
    payload["g0_sha256"] = sign_g0_prediction(payload)
    return payload
