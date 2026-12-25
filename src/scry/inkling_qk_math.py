# Depends on: numpy.
# Provides: pure-logic math for Inkling QK-neuron geometry, gate-axis symmetry breaking, and sparse routing.
"""Pure NumPy/stdlib analysis for Goodfire-style sparse QK attention neurons and gated OV axes."""

from __future__ import annotations

import numpy as np


def qk_config(config: dict) -> dict | None:
    """Validate optional Goodfire qk_neurons_config; return None for vanilla Inkling."""
    raw = config.get("qk_neurons_config")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("qk_neurons_config must be a mapping")
    text = config.get("text_config", {})
    req = {
        "neurons_per_head": int(raw.get("neurons_per_head", 0)),
        "num_query_heads": int(raw.get("num_query_heads", 0)),
        "num_key_value_heads": int(raw.get("num_key_value_heads", 0)),
        "head_dim": int(raw.get("head_dim", 0)),
        "num_physical_layers": int(raw.get("num_physical_layers", 0)),
    }
    if any(v <= 0 for v in req.values()):
        raise ValueError("qk_neurons_config dimensions must be positive")
    if (req["num_query_heads"] != text.get("num_attention_heads")
            or req["num_key_value_heads"] != text.get("num_key_value_heads")
            or req["head_dim"] != text.get("head_dim")
            or req["num_physical_layers"] != text.get("num_hidden_layers")
            or req["num_query_heads"] % req["num_key_value_heads"] != 0):
        raise ValueError("qk_neurons_config disagrees with text_config head layout")
    weights_file = raw.get("weights_file", "qk_neurons.safetensors")
    if not isinstance(weights_file, str) or not weights_file or "/" in weights_file:
        raise ValueError("Invalid qk_neurons_config weights_file")
    return {
        **req,
        "architecture": str(raw.get("architecture", "unknown")),
        "checkpoint_version": str(raw.get("checkpoint_version", "unknown")),
        "rate_cap": float(raw["rate_cap"]) if "rate_cap" in raw else None,
        "weights_file": weights_file,
    }


def qk_neuron_forward_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dec: np.ndarray):
    """Exact NumPy reference for z = ReLU(x W^T + b), y = sum_a z_a d_a."""
    x_arr = np.asarray(x, dtype=np.float32)
    w_arr = np.asarray(weight, dtype=np.float32)
    b_arr = np.asarray(bias, dtype=np.float32)
    d_arr = np.asarray(dec, dtype=np.float32)
    n_heads, m_head, hd = d_arr.shape
    if w_arr.shape != (n_heads * m_head, x_arr.shape[-1]) or b_arr.shape != (n_heads * m_head,):
        raise ValueError("Incompatible QK neuron shapes")
    orig = x_arr.shape
    x2 = x_arr.reshape(-1, orig[-1])
    z_flat = np.maximum(x2 @ w_arr.T + b_arr, 0.0)
    z = z_flat.reshape(-1, n_heads, m_head)
    out = np.einsum("nhm,hmd->nhd", z, d_arr, optimize=True)
    return out.reshape(*orig[:-1], n_heads * hd), z_flat.reshape(*orig[:-1], n_heads * m_head)


def effective_rank(singular_values: np.ndarray) -> float:
    """Roy-Vetterli effective rank exp(H(s^2)) of a singular spectrum."""
    energy = np.asarray(singular_values, dtype=np.float64) ** 2
    total = float(energy.sum())
    if total <= 0.0:
        return 0.0
    p = energy[energy > 0.0] / total
    return float(np.exp(-np.sum(p * np.log(p))))


def _orthonormal_rows(matrix: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal row basis for the non-trivial row space of `matrix`."""
    _, s, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64), full_matrices=False)
    if s.size == 0 or s[0] <= tol:
        return np.zeros((0, matrix.shape[1]), dtype=np.float64)
    return vt[s > s[0] * tol]


def dictionary_head_metrics(
    weight: np.ndarray,
    dec: np.ndarray,
    linear_w: np.ndarray | None = None,
) -> dict:
    """Summarize per-head decoder effective rank, norms, and overlap with a dense linear projection."""
    n_heads, m_head, hd = dec.shape
    w_heads = np.asarray(weight, dtype=np.float64).reshape(n_heads, m_head, -1)
    d_heads = np.asarray(dec, dtype=np.float64)
    lin_heads = None if linear_w is None else np.asarray(linear_w, dtype=np.float64).reshape(n_heads, hd, -1)

    dec_eranks, enc_eranks, dec_norm_cvs, overlaps = [], [], [], []
    for h in range(n_heads):
        s_dec = np.linalg.svd(d_heads[h], compute_uv=False)
        s_enc = np.linalg.svd(w_heads[h], compute_uv=False)
        dec_eranks.append(effective_rank(s_dec))
        enc_eranks.append(effective_rank(s_enc))
        norms = np.linalg.norm(d_heads[h], axis=1)
        mean_n = float(norms.mean())
        dec_norm_cvs.append(float(norms.std() / mean_n) if mean_n > 0 else 0.0)
        if lin_heads is not None:
            # Effective linear map M_h = D_h^T W_h (hd x D) vs original dense head (hd x D).
            eff = d_heads[h].T @ w_heads[h]
            q_eff = _orthonormal_rows(eff)
            q_lin = _orthonormal_rows(lin_heads[h])
            denom = min(len(q_eff), len(q_lin))
            overlap = float(np.sum((q_eff @ q_lin.T) ** 2) / denom) if denom > 0 else 0.0
            overlaps.append(overlap)

    result = {
        "dec_erank_per_head": dec_eranks,
        "dec_erank_mean": float(np.mean(dec_eranks)),
        "enc_erank_mean": float(np.mean(enc_eranks)),
        "dec_norm_cv_mean": float(np.mean(dec_norm_cvs)),
    }
    if overlaps:
        result["linear_subspace_overlap_per_head"] = overlaps
        result["linear_subspace_overlap_mean"] = float(np.mean(overlaps))
    return result


def qk_coupling_stats(dec_q: np.ndarray, dec_k: np.ndarray) -> dict:
    """Measure static neuron-to-neuron interaction M_ab = <d^Q_a, d^K_b> for every GQA query head."""
    n_qh, m_q, hd = dec_q.shape
    n_kvh, m_k, hd_k = dec_k.shape
    if hd != hd_k or n_qh % n_kvh != 0:
        raise ValueError("Incompatible Q/K decoder shapes for GQA coupling")
    group = n_qh // n_kvh
    dq = np.asarray(dec_q, dtype=np.float64)
    dk = np.asarray(dec_k, dtype=np.float64)

    eranks, top1_share, top8_share, frob_norms = [], [], [], []
    for hq in range(n_qh):
        hk = hq // group
        m_mat = dq[hq] @ dk[hk].T  # [m_q, m_k]
        sq = (m_mat * m_mat).ravel()
        total = float(sq.sum())
        frob_norms.append(float(np.sqrt(total)))
        s = np.linalg.svd(m_mat, compute_uv=False)
        eranks.append(effective_rank(s))
        if total > 0.0:
            k8 = min(8, sq.size)
            top = np.partition(sq, -k8)[-k8:]
            top1_share.append(float(top.max() / total))
            top8_share.append(float(top.sum() / total))
        else:
            top1_share.append(0.0)
            top8_share.append(0.0)

    return {
        "coupling_erank_per_head": eranks,
        "coupling_erank_mean": float(np.mean(eranks)),
        "coupling_frob_mean": float(np.mean(frob_norms)),
        "top1_pair_energy_mean": float(np.mean(top1_share)),
        "top8_pair_energy_mean": float(np.mean(top8_share)),
        "top8_pair_energy_max": float(np.max(top8_share)),
    }


def gate_axis_metrics(w_o: np.ndarray, w_gate: np.ndarray, n_heads: int, head_dim: int) -> dict:
    """Quantify coordinate-axis locking in gated OV projections (o_proj [D, H*hd], gate [H*hd, D])."""
    if w_o.shape[1] != n_heads * head_dim or w_gate.shape[0] != n_heads * head_dim:
        raise ValueError("Incompatible gated OV shapes")
    o_heads = np.asarray(w_o, dtype=np.float64).T.reshape(n_heads, head_dim, -1)
    g_heads = np.asarray(w_gate, dtype=np.float64).reshape(n_heads, head_dim, -1)

    o_cvs, g_cvs, og_corrs, o_eranks = [], [], [], []
    for h in range(n_heads):
        o_norms = np.linalg.norm(o_heads[h], axis=1)
        g_norms = np.linalg.norm(g_heads[h], axis=1)
        o_mean, g_mean = float(o_norms.mean()), float(g_norms.mean())
        o_cvs.append(float(o_norms.std() / o_mean) if o_mean > 0 else 0.0)
        g_cvs.append(float(g_norms.std() / g_mean) if g_mean > 0 else 0.0)
        if o_norms.std() > 0 and g_norms.std() > 0:
            og_corrs.append(float(np.corrcoef(o_norms, g_norms)[0, 1]))
        else:
            og_corrs.append(0.0)
        o_eranks.append(effective_rank(np.linalg.svd(o_heads[h], compute_uv=False)))

    return {
        "o_axis_norm_cv_mean": float(np.mean(o_cvs)),
        "gate_axis_norm_cv_mean": float(np.mean(g_cvs)),
        "o_gate_axis_corr_mean": float(np.mean(og_corrs)),
        "o_gate_axis_corr_per_head": og_corrs,
        "o_erank_mean": float(np.mean(o_eranks)),
    }


def summarize_qk_activations(z_visits: list[np.ndarray], n_heads: int, neurons_per_head: int) -> dict:
    """Summarize per-token sparse Q/K neuron firing and cross-pass switch overlap across 3 visits."""
    if len(z_visits) != 3:
        raise ValueError("Expected three visits per core layer")
    total_neurons = n_heads * neurons_per_head
    visits = [np.asarray(v, dtype=np.float32) for v in z_visits]
    n_tokens = visits[0].shape[0]
    for v in visits:
        if v.shape != (n_tokens, total_neurons):
            raise ValueError("Unexpected sparse QK activation shape")

    per_token_visits = []
    for pos in range(n_tokens):
        row = []
        for idx, v in enumerate(visits):
            vec = v[pos]
            active = vec > 0.0
            count = int(active.sum())
            row.append({
                "visit": idx + 1,
                "active_count": count,
                "mean_active_per_head": float(count / n_heads),
                "firing_rate": float(count / total_neurons),
                "l2_norm": float(np.linalg.norm(vec)),
            })
        per_token_visits.append(row)

    pair_metrics = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        va, vb = visits[a], visits[b]
        ma, mb = va > 0.0, vb > 0.0
        inter = np.logical_and(ma, mb).sum(axis=1)
        union = np.logical_or(ma, mb).sum(axis=1)
        jacc = [float(i / u) if u > 0 else 1.0 for i, u in zip(inter, union)]
        na = np.linalg.norm(va, axis=1)
        nb = np.linalg.norm(vb, axis=1)
        dots = (va * vb).sum(axis=1)
        cos = [float(d / (x * y)) if x > 0 and y > 0 else None for d, x, y in zip(dots, na, nb)]
        pair_metrics[f"{a + 1}-{b + 1}"] = [
            {"jaccard": j, "cosine": c} for j, c in zip(jacc, cos)
        ]
    return {"visits": per_token_visits, "pairs": pair_metrics}


def pairwise_qk_route(
    z_q: np.ndarray,
    z_k: np.ndarray,
    dec_q: np.ndarray,
    dec_k: np.ndarray,
    q_pos: int,
    k_pos: int,
    top_k: int = 8,
) -> dict:
    """Decompose q(q_pos) . k(k_pos) into sparse (q_neuron, k_neuron) pairs and directional asymmetry."""
    n_qh, m_q, hd = dec_q.shape
    n_kvh, m_k, hd_k = dec_k.shape
    if hd != hd_k or n_qh % n_kvh != 0:
        raise ValueError("Incompatible Q/K decoder shapes")
    group = n_qh // n_kvh
    zq = np.asarray(z_q, dtype=np.float64).reshape(-1, n_qh, m_q)
    zk = np.asarray(z_k, dtype=np.float64).reshape(-1, n_kvh, m_k)
    dq = np.asarray(dec_q, dtype=np.float64)
    dk = np.asarray(dec_k, dtype=np.float64)

    def _score_pair(i: int, j: int):
        per_head = []
        pairs = []
        for hq in range(n_qh):
            hk = hq // group
            aq = np.flatnonzero(zq[i, hq] > 0.0)
            ak = np.flatnonzero(zk[j, hk] > 0.0)
            if aq.size == 0 or ak.size == 0:
                per_head.append(0.0)
                continue
            sub_m = dq[hq, aq] @ dk[hk, ak].T
            contrib = np.outer(zq[i, hq, aq], zk[j, hk, ak]) * sub_m
            per_head.append(float(contrib.sum()))
            flat = contrib.ravel()
            take = min(top_k, flat.size)
            idx = np.argpartition(np.abs(flat), -take)[-take:]
            for flat_i in idx:
                qi, ki = divmod(int(flat_i), ak.size)
                pairs.append((hq, int(aq[qi]), int(ak[ki]), float(flat[flat_i])))
        pairs.sort(key=lambda item: -abs(item[3]))
        return per_head, pairs[:top_k]

    fwd_heads, fwd_pairs = _score_pair(q_pos, k_pos)
    rev_heads, rev_pairs = _score_pair(k_pos, q_pos)
    asym = [f - r for f, r in zip(fwd_heads, rev_heads)]
    return {
        "q_pos": int(q_pos),
        "k_pos": int(k_pos),
        "forward_per_head": fwd_heads,
        "reverse_per_head": rev_heads,
        "asymmetry_per_head": asym,
        "forward_total": float(sum(fwd_heads)),
        "reverse_total": float(sum(rev_heads)),
        "top_forward_pairs": [
            {"head": h, "q_neuron": qn, "k_neuron": kn, "contribution": c}
            for h, qn, kn, c in fwd_pairs
        ],
        "top_reverse_pairs": [
            {"head": h, "q_neuron": qn, "k_neuron": kn, "contribution": c}
            for h, qn, kn, c in rev_pairs
        ],
    }
