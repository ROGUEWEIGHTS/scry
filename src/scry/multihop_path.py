# Depends on: typing, numpy.
# Provides: pure-FP64 2-hop static, manifold-conditioned, fixed-basis, and 2D-Frobenius path scorers + norm-matched controls.
"""Pure-FP64 2-hop attention path scoring for blind multi-hop causal calibration (Phase 3)."""

from __future__ import annotations

from typing import Sequence
import numpy as np


def _orth_top(mat: np.ndarray, rank: int) -> np.ndarray:
    """Return orthonormal columns spanning the leading `rank` left singular directions of `mat`."""
    m = np.asarray(mat, dtype=np.float64)
    if m.size == 0:
        return np.zeros((m.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(m, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((m.shape[0], 0), dtype=np.float64)
    k = min(int(rank), int(np.sum(s > 1e-10 * s[0])))
    return u[:, :k]


def _subspace_enrichment(reader: np.ndarray, basis: np.ndarray, ambient_dim: int) -> float:
    """Normalized subspace read enrichment (ambient_dim / r) * ||W U||_F^2 / ||W||_F^2."""
    r = basis.shape[1]
    if r == 0:
        return 0.0
    w_sq = float(np.sum(reader * reader))
    if w_sq <= 1e-24:
        return 0.0
    proj = reader @ basis
    return float((ambient_dim / float(r)) * float(np.sum(proj * proj)) / w_sq)


def _fixed_basis_edge(writer_o: np.ndarray, reader: np.ndarray, basis: np.ndarray) -> float:
    """circuit_graph.py fixed-basis edge score (D^2 / r) * ||R U U^T O||_F^2 / (||R||_F^2 ||O||_F^2)."""
    d, r = basis.shape
    if r == 0:
        return 0.0
    o_sq = float(np.sum(writer_o * writer_o))
    r_sq = float(np.sum(reader * reader))
    if o_sq <= 1e-24 or r_sq <= 1e-24:
        return 0.0
    ru = reader @ basis
    uo = basis.T @ writer_o
    comp = ru @ uo
    return float((d * d / float(r)) * float(np.sum(comp * comp)) / (o_sq * r_sq))


def _direct_2d_edge(writer_o: np.ndarray, reader: np.ndarray) -> float:
    """Direct 2D Frobenius overlap D * ||R O||_F^2 / (||R||_F^2 ||O||_F^2) (isotropic mean 1)."""
    d = writer_o.shape[0]
    o_sq = float(np.sum(writer_o * writer_o))
    r_sq = float(np.sum(reader * reader))
    if o_sq <= 1e-24 or r_sq <= 1e-24:
        return 0.0
    prod = reader @ writer_o
    return float(d * float(np.sum(prod * prod)) / (o_sq * r_sq))


def _max_reader_score(head_qkv: dict[str, np.ndarray], fn) -> tuple[float, str]:
    best_v, best_c = -1.0, "q"
    for ch in ("q", "k", "v"):
        val = float(fn(head_qkv[ch]))
        if val > best_v:
            best_v, best_c = val, ch
    return best_v, best_c


def score_2hop_from_source(
    source: tuple[int, int],
    layer_heads: dict[int, list[dict[str, np.ndarray]]],
    *,
    active_bases: dict[int, np.ndarray] | None = None,
    hop_rank: int = 16,
    top_m_fanout: int = 24,
    max_layer: int | None = None,
) -> dict[str, list[dict]]:
    """Rank 2-hop candidate paths S -> M -> R under four methods for one fixed source head S.

    `layer_heads[l][h]` holds norm-folded FP64 matrices `{"q", "k", "v", "o"}` with shapes
    `q/k/v: (d_h, D)` and `o: (D, d_h)`. `active_bases[l]` holds orthonormal `(D, r_act)` prose basis.
    """
    ls, hs = source
    o_s = layer_heads[ls][hs]["o"]
    d_model = o_s.shape[0]
    all_layers = sorted(l for l in layer_heads if l > ls and (max_layer is None or l <= max_layer))
    if len(all_layers) < 2:
        return {k: [] for k in ("static_track_2hop", "manifold_track_2hop", "fixed_basis_circuit", "direct_2d_frob")}

    u1_static = _orth_top(o_s, hop_rank)

    # Pre-score Hop 1 (S -> M) for all layers ls < lm < max(all_layers) under each method.
    mid_layers = all_layers[:-1]
    hop1: dict[str, list[tuple[float, int, int, str, np.ndarray | None]]] = {
        "static_track_2hop": [],
        "manifold_track_2hop": [],
        "fixed_basis_circuit": [],
        "direct_2d_frob": [],
    }
    for lm in mid_layers:
        u_act_m = active_bases.get(lm) if active_bases else None
        r_act_m = u_act_m.shape[1] if u_act_m is not None else d_model
        u1_man = _orth_top(u_act_m @ (u_act_m.T @ o_s), hop_rank) if u_act_m is not None else u1_static
        for hm, hd in enumerate(layer_heads[lm]):
            s_st, c_st = _max_reader_score(hd, lambda w: _subspace_enrichment(w, u1_static, d_model))
            hop1["static_track_2hop"].append((s_st, lm, hm, c_st, u1_static))

            if u_act_m is not None:
                s_mn, c_mn = _max_reader_score(
                    hd, lambda w: _subspace_enrichment(w @ u_act_m, u_act_m.T @ u1_man, r_act_m)
                )
            else:
                s_mn, c_mn = s_st, c_st
            hop1["manifold_track_2hop"].append((s_mn, lm, hm, c_mn, u1_man))

            s_fb, c_fb = _max_reader_score(hd, lambda w: _fixed_basis_edge(o_s, w, u1_static))
            hop1["fixed_basis_circuit"].append((s_fb, lm, hm, c_fb, u1_static))

            s_2d, c_2d = _max_reader_score(hd, lambda w: _direct_2d_edge(o_s, w))
            hop1["direct_2d_frob"].append((s_2d, lm, hm, c_2d, None))

    # Expand top_m_fanout relays per method into all downstream receivers R (lr > lm).
    out: dict[str, list[dict]] = {}
    for method, m_list in hop1.items():
        m_list.sort(key=lambda t: (-t[0], t[1], t[2]))
        cands = []
        for s1, lm, hm, ch1, u1_used in m_list[:top_m_fanout]:
            hd_m = layer_heads[lm][hm]
            o_m, v_m = hd_m["o"], hd_m["v"]
            if method in ("static_track_2hop", "manifold_track_2hop"):
                u2_raw = _orth_top(o_m @ (v_m @ u1_used), hop_rank)
                if u2_raw.shape[1] == 0:
                    continue
            else:
                u2_raw = None

            for lr in all_layers:
                if lr <= lm:
                    continue
                u_act_r = active_bases.get(lr) if (method == "manifold_track_2hop" and active_bases) else None
                if method == "manifold_track_2hop" and u_act_r is not None:
                    u2_r = _orth_top(u_act_r @ (u_act_r.T @ u2_raw), hop_rank)
                    if u2_r.shape[1] == 0:
                        continue
                    u2_in_act = u_act_r.T @ u2_r
                    r_act_r = u_act_r.shape[1]
                else:
                    u2_r = u2_raw

                for hr, hd_r in enumerate(layer_heads[lr]):
                    if method == "static_track_2hop":
                        s2, ch2 = _max_reader_score(hd_r, lambda w: _subspace_enrichment(w, u2_r, d_model))
                    elif method == "manifold_track_2hop":
                        if u_act_r is not None:
                            s2, ch2 = _max_reader_score(
                                hd_r, lambda w: _subspace_enrichment(w @ u_act_r, u2_in_act, r_act_r)
                            )
                        else:
                            s2, ch2 = _max_reader_score(hd_r, lambda w: _subspace_enrichment(w, u2_r, d_model))
                    elif method == "fixed_basis_circuit":
                        s2, ch2 = _max_reader_score(hd_r, lambda w: _fixed_basis_edge(o_m, w, u1_static))
                    else:
                        s2, ch2 = _max_reader_score(hd_r, lambda w: _direct_2d_edge(o_m, w))

                    score = min(s1, s2)
                    cands.append({
                        "source": [ls, hs],
                        "relay": [lm, hm],
                        "receiver": [lr, hr],
                        "score": round(float(score), 6),
                        "hop1": round(float(s1), 6),
                        "hop2": round(float(s2), 6),
                        "hop1_ch": ch1,
                        "hop2_ch": ch2,
                        "geo_mean": round(float(np.sqrt(max(s1, 0.0) * max(s2, 0.0))), 6),
                    })
        cands.sort(key=lambda r: (-r["score"], -r["geo_mean"], r["relay"], r["receiver"]))
        out[method] = cands[:10]
    return out


def propagated_subspace_energy(delta_m: np.ndarray, u2: np.ndarray) -> dict:
    """Measure fraction of relay swap delta energy lying in predicted subspace U2 vs isotropic random."""
    d_np = np.asarray(delta_m, dtype=np.float64)
    tot = float(np.sum(d_np * d_np))
    d_model, r = u2.shape
    if tot <= 1e-24 or r == 0:
        return {"frac": 0.0, "expected_random": float(r) / max(d_model, 1), "enrichment": 0.0}
    proj = d_np @ u2
    frac = float(np.sum(proj * proj) / tot)
    exp_rand = float(r) / float(d_model)
    return {"frac": round(frac, 6), "expected_random": round(exp_rand, 6), "enrichment": round(frac / exp_rand, 4)}


def match_control_path(
    relay: tuple[int, int],
    receiver: tuple[int, int],
    head_o_norms: dict[int, np.ndarray],
    exclude: set[tuple[int, int]],
    *,
    n_controls: int = 2,
) -> list[dict]:
    """Select depth- and output-norm-matched control (M_ctrl, R_ctrl) pairs in exact same layers."""
    lm, hm = relay
    lr, hr = receiver
    nm = float(head_o_norms[lm][hm])
    nr = float(head_o_norms[lr][hr])
    m_cands = sorted(
        (abs(float(head_o_norms[lm][h]) - nm), h)
        for h in range(len(head_o_norms[lm])) if (lm, h) not in exclude
    )
    r_cands = sorted(
        (abs(float(head_o_norms[lr][h]) - nr), h)
        for h in range(len(head_o_norms[lr])) if (lr, h) not in exclude
    )
    ctrls = []
    for k in range(min(n_controls, len(m_cands), len(r_cands))):
        ctrls.append({"relay": [lm, int(m_cands[k][1])], "receiver": [lr, int(r_cands[k][1])]})
    return ctrls
