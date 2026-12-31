# Depends on: __future__, hashlib, json, math, typing, numpy, scry.{cartridge_mri,differential_mri}.
# Provides: Pure-CPU FP64 zero-data `scry` Discovery Trilogy instruments (`diff_mri_predict_capabilities`, `predict_cartridge_interference`, `nominate_addressable_transport_heads`, `score_discovery_radar`, `sign_g0_prediction`) for blinded `G0` nomination before behavioral evaluation (`R6` Differential MRI, `R7` Pre-Mount Cartridge Interference, `Exp 1` Addressable Transport) and Radar AUC/Precision@K/Enrichment scoring.
"""Pure-CPU FP64 zero-data scry Discovery Trilogy: R6 Diff-MRI, R7 Cart Interference, Exp 1 Transport."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .cartridge_mri import canonical_balance_cartridge, swiglu_tensor_inner_product
from .differential_mri import head_operator_diff, matrix_diff_spectrum


def sign_g0_prediction(payload: Mapping[str, Any]) -> str:
    """Return canonical SHA-256 digest freezing a `G0` blind prediction manifest prior to eval."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_g0_prediction(manifest: Mapping[str, Any]) -> bool:
    """Cryptographically verify an embedded `g0_sha256` digest against the manifest payload."""
    expected = manifest.get("g0_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    body = {k: v for k, v in manifest.items() if k != "g0_sha256"}
    return sign_g0_prediction(body) == expected


def _rank_array(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    # Average ties cleanly
    vals = x[order]
    i = 0
    while i < vals.size:
        j = i + 1
        while j < vals.size and vals[j] == vals[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    ra, rb = _rank_array(a), _rank_array(b)
    ra -= float(np.mean(ra))
    rb -= float(np.mean(rb))
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0


def _binary_auroc(scores: np.ndarray, positives: np.ndarray) -> float | None:
    pos = scores[positives]
    neg = scores[~positives]
    if pos.size == 0 or neg.size == 0:
        return None
    wins = float(np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :]))
    return wins / float(pos.size * neg.size)


def diff_mri_predict_capabilities(
    weights_a: Mapping[str, np.ndarray],
    weights_b: Mapping[str, np.ndarray],
    *,
    n_heads: int,
    n_kv_heads: int,
) -> dict[str, Any]:
    """`R6` zero-data Differential MRI (`vA -> vB`): gauge-invariant block drift & blinded capability ranking."""
    common = sorted(set(weights_a.keys()) & set(weights_b.keys()))
    group_rel: dict[str, list[float]] = {
        "prelude": [], "core_attn": [], "core_mlp": [], "exit": [], "gate": [], "mem_b": [], "embed": [],
    }
    head_drifts: list[dict[str, Any]] = []

    for k in common:
        wa, wb = np.asarray(weights_a[k], dtype=np.float64), np.asarray(weights_b[k], dtype=np.float64)
        if wa.shape != wb.shape or wa.size == 0:
            continue
        spec = matrix_diff_spectrum(wa, wb) if wa.ndim == 2 else {
            "rel_dw": round(float(np.linalg.norm(wb - wa) / max(float(np.linalg.norm(wa)), 1e-12)), 6)
        }
        rd = float(spec.get("rel_dw") or 0.0)
        if k.startswith("mem_b."):
            group_rel["mem_b"].append(rd)
        elif k.startswith("gate."):
            group_rel["gate"].append(rd)
        elif k.startswith("prelude."):
            group_rel["prelude"].append(rd)
        elif k.startswith("exit_layers."):
            group_rel["exit"].append(rd)
        elif k.startswith("core.") and ".attn." in k:
            group_rel["core_attn"].append(rd)
        elif k.startswith("core.") and ".mlp." in k:
            group_rel["core_mlp"].append(rd)
        elif k.startswith("embed."):
            group_rel["embed"].append(rd)

    # Exact GL(d_h)-invariant head operator drift across prelude/core/exit blocks
    for pref in ("prelude", "core", "exit_layers"):
        idx = 0
        while f"{pref}.{idx}.attn.q_proj.weight" in weights_a and f"{pref}.{idx}.attn.q_proj.weight" in weights_b:
            p = f"{pref}.{idx}.attn"
            hd = head_operator_diff(
                weights_a[f"{p}.q_proj.weight"], weights_a[f"{p}.k_proj.weight"],
                weights_a[f"{p}.v_proj.weight"], weights_a[f"{p}.o_proj.weight"],
                weights_b[f"{p}.q_proj.weight"], weights_b[f"{p}.k_proj.weight"],
                weights_b[f"{p}.v_proj.weight"], weights_b[f"{p}.o_proj.weight"],
                n_heads=n_heads, n_kv_heads=n_kv_heads, crossed_gqa=(pref == "prelude" and idx == 0),
            )
            head_drifts.append({
                "block": f"{pref}.{idx}",
                "mean_ov_rel_diff": float(hd["ov_rel_mean"]),
                "mean_qk_rel_diff": float(hd["qk_rel_mean"]),
            })
            idx += 1

    group_summary = {g: round(float(np.mean(vs)), 6) if vs else 0.0 for g, vs in group_rel.items()}
    # Integrate GL(d_h)-invariant head operator drift into attention-linked capabilities (Astra P0-5)
    def _mean_hd(pref: str) -> float:
        vals = [0.5 * (h["mean_ov_rel_diff"] + h["mean_qk_rel_diff"]) for h in head_drifts if h["block"].startswith(pref)]
        return float(np.mean(vals)) if vals else 0.0

    hd_core, hd_pre, hd_exit = _mean_hd("core."), _mean_hd("prelude."), _mean_hd("exit_layers.")
    # Raw parameter-count baseline control per capability pathway
    param_counts = {
        g: sum(int(weights_a[k].size) for k in common if (
            (g == "mem_b" and k.startswith("mem_b."))
            or (g == "gate" and k.startswith("gate."))
            or (g == "prelude" and k.startswith("prelude."))
            or (g == "exit" and k.startswith("exit_layers."))
            or (g == "core_attn" and k.startswith("core.") and ".attn." in k)
            or (g == "core_mlp" and k.startswith("core.") and ".mlp." in k)
        ))
        for g in ("mem_b", "gate", "prelude", "exit", "core_attn", "core_mlp")
    }
    tot_p = max(sum(param_counts.values()), 1)
    cap_priors = {
        "memory_b_natural_prose": round(group_summary["mem_b"], 6),
        "loop_state_var_shadow": round(0.5 * group_summary["gate"] + 0.5 * (hd_core if hd_core > 0 else group_summary["core_attn"]), 6),
        "multihop_reasoning": round(0.5 * (hd_core if hd_core > 0 else group_summary["core_attn"]) + 0.5 * group_summary["core_mlp"], 6),
        "readout_formatting": round(0.5 * group_summary["exit"] + 0.5 * (hd_exit if hd_exit > 0 else group_summary["exit"]), 6),
        "verbatim_copy": round(0.5 * group_summary["prelude"] + 0.5 * (hd_pre if hd_pre > 0 else group_summary["prelude"]), 6),
    }
    cap_ctrl = {
        "memory_b_natural_prose": round(param_counts["mem_b"] / tot_p, 6),
        "loop_state_var_shadow": round((param_counts["gate"] + param_counts["core_attn"]) / tot_p, 6),
        "multihop_reasoning": round((param_counts["core_attn"] + param_counts["core_mlp"]) / tot_p, 6),
        "readout_formatting": round(param_counts["exit"] / tot_p, 6),
        "verbatim_copy": round(param_counts["prelude"] / tot_p, 6),
    }
    ranking = sorted(cap_priors.items(), key=lambda kv: -kv[1])
    manifest = {
        "evidence_level": "G0_static",
        "mechanism": "scry_differential_mri_r6_block_plus_head_op",
        "group_rel_drift": group_summary,
        "head_operator_drifts": head_drifts,
        "predicted_capability_deltas": [
            {"capability": c, "g0_prior": s, "param_size_control": cap_ctrl[c]} for c, s in ranking
        ],
    }
    manifest["g0_sha256"] = sign_g0_prediction(manifest)
    return manifest


def _subspace_overlap(a: np.ndarray, b: np.ndarray, rank: int = 32) -> float:
    """Mean squared principal-angle cosine between column spaces of `a` and `b` (`[0, 1]`)."""
    def _orth(m: np.ndarray) -> np.ndarray:
        u, s, _ = np.linalg.svd(m, full_matrices=False)
        k = min(int(rank), int(np.sum(s > 1e-10 * max(float(s[0]), 1e-12))))
        return u[:, : max(1, k)]

    qa, qb = _orth(a), _orth(b)
    sv = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.mean(np.clip(sv * sv, 0.0, 1.0)))


def predict_cartridge_interference(
    cart_weights: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    subspace_rank: int = 32,
) -> dict[str, Any]:
    """`R7` zero-data pre-mount cartridge transfer & interference predictor from 3D SwiGLU geometry."""
    names = sorted(cart_weights.keys())
    bal = {
        nm: canonical_balance_cartridge(*cart_weights[nm], sort_by_energy=True)
        for nm in names
    }
    self_norm: dict[str, float] = {}
    for nm in names:
        t = (bal[nm]["w_gate"], bal[nm]["w_up"], bal[nm]["w_down"])
        self_norm[nm] = math.sqrt(max(swiglu_tensor_inner_product(t, t, symmetric=True), 1e-30))

    n = len(names)
    tensor_cos = np.eye(n, dtype=np.float64)
    read_ov = np.eye(n, dtype=np.float64)
    write_ov = np.eye(n, dtype=np.float64)
    pairs: list[dict[str, Any]] = []

    for i in range(n):
        ni = names[i]
        ti = (bal[ni]["w_gate"], bal[ni]["w_up"], bal[ni]["w_down"])
        ri = np.concatenate([bal[ni]["w_gate"].T, bal[ni]["w_up"].T], axis=1)
        wi = bal[ni]["w_down"]
        for j in range(i + 1, n):
            nj = names[j]
            tj = (bal[nj]["w_gate"], bal[nj]["w_up"], bal[nj]["w_down"])
            rj = np.concatenate([bal[nj]["w_gate"].T, bal[nj]["w_up"].T], axis=1)
            wj = bal[nj]["w_down"]
            ip = swiglu_tensor_inner_product(ti, tj, symmetric=True)
            tcos = float(ip / max(self_norm[ni] * self_norm[nj], 1e-30))
            rov = _subspace_overlap(ri, rj, rank=subspace_rank)
            wov = _subspace_overlap(wi, wj, rank=subspace_rank)
            tensor_cos[i, j] = tensor_cos[j, i] = tcos
            read_ov[i, j] = read_ov[j, i] = rov
            write_ov[i, j] = write_ov[j, i] = wov
            # Predicted interference risk: high write overlap + high 3D tensor overlap => stronger cross-talk
            risk = 0.5 * abs(tcos) + 0.3 * wov + 0.2 * rov
            pairs.append({
                "cart_a": ni, "cart_b": nj,
                "tensor_3d_cos": round(tcos, 6),
                "read_subspace_overlap": round(rov, 6),
                "write_subspace_overlap": round(wov, 6),
                "predicted_interference_score": round(risk, 6),
                "norm_control_score": round(min(self_norm[ni], self_norm[nj]) / max(self_norm[ni], self_norm[nj], 1e-12), 6),
            })

    pairs.sort(key=lambda r: -r["predicted_interference_score"])
    manifest = {
        "evidence_level": "G0_static",
        "mechanism": "scry_cartridge_3d_interference_r7",
        "names": names,
        "tensor_3d_cos_matrix": [[round(float(v), 6) for v in row] for row in tensor_cos.tolist()],
        "read_overlap_matrix": [[round(float(v), 6) for v in row] for row in read_ov.tolist()],
        "write_overlap_matrix": [[round(float(v), 6) for v in row] for row in write_ov.tolist()],
        "ranked_pairs": pairs,
    }
    manifest["g0_sha256"] = sign_g0_prediction(manifest)
    return manifest


def nominate_addressable_transport_heads(
    weights: Mapping[str, np.ndarray],
    *,
    n_heads: int,
    n_kv_heads: int,
    top_k: int = 6,
) -> dict[str, Any]:
    """`Exp 1` zero-data `G0` nomination of V0 + positional OV transport heads and norm-matched controls."""
    nh, nkv = int(n_heads), int(n_kv_heads)
    n_rep = nh // nkv
    head_rows: list[dict[str, Any]] = []

    for pref in ("prelude", "core", "exit_layers"):
        li = 0
        while f"{pref}.{li}.attn.o_proj.weight" in weights:
            p = f"{pref}.{li}.attn"
            wo = np.asarray(weights[f"{p}.o_proj.weight"], dtype=np.float64)
            wv = np.asarray(weights[f"{p}.v_proj.weight"], dtype=np.float64)
            d_model = int(wo.shape[0])
            dh = d_model // nh
            v_lam_raw = weights.get(f"{p}.v_lambda")
            v_lam_sig = float(1.0 / (1.0 + math.exp(-float(np.asarray(v_lam_raw).reshape(-1)[0])))) if v_lam_raw is not None else 0.0
            nope_q = weights.get(f"{p}.nope_tap.nope_tap_q")
            nope_mag = float(np.linalg.norm(np.asarray(nope_q, dtype=np.float64))) if nope_q is not None else 0.0
            crossed = (pref == "prelude" and li == 0)

            for h in range(nh):
                kv_h = (h % nkv) if crossed else (h // n_rep)
                wo_h = wo[:, h * dh : (h + 1) * dh]        # [d, dh]
                wv_h = wv[kv_h * dh : (kv_h + 1) * dh, :]  # [dh, d]
                # Gauge-invariant normalized OV copy trace: tr(W_O W_V) / ||W_O W_V||_F in O(d * dh^2)
                g_o = wo_h.T @ wo_h
                g_v = wv_h @ wv_h.T
                frob = math.sqrt(max(float(np.sum(g_o * g_v)), 1e-30))
                tr_ov = float(np.sum(wo_h * wv_h.T))
                norm_copy_trace = tr_ov / frob
                head_norm = float(np.linalg.norm(wo_h))
                # Transport score: strong positive OV copy trace weighted by V0/NoPE transport pathway
                transport_score = max(0.0, norm_copy_trace) * (1.0 + v_lam_sig + 0.5 * min(nope_mag, 2.0))
                head_rows.append({
                    "site_id": f"{pref}.{li}.head_{h}",
                    "block": f"{pref}.{li}",
                    "head": h,
                    "norm_copy_trace": round(norm_copy_trace, 6),
                    "ov_frob": round(frob, 5),
                    "wo_norm": round(head_norm, 5),
                    "v_lambda_sigmoid": round(v_lam_sig, 5),
                    "nope_tap_norm": round(nope_mag, 5),
                    "transport_score": round(transport_score, 6),
                })
            li += 1

    ranked = sorted(head_rows, key=lambda r: -r["transport_score"])
    nominated = ranked[: int(top_k)]
    nom_ids = {r["site_id"] for r in nominated}

    # Select norm-matched control heads from the same blocks with LOWEST transport_score!
    controls: list[dict[str, Any]] = []
    used_ctrl: set[str] = set()
    for nom in nominated:
        cands = [r for r in head_rows if r["site_id"] not in nom_ids and r["site_id"] not in used_ctrl and r["block"] == nom["block"]]
        if not cands:
            cands = [r for r in head_rows if r["site_id"] not in nom_ids and r["site_id"] not in used_ctrl]
        if cands:
            best_c = min(cands, key=lambda r: abs(r["wo_norm"] - nom["wo_norm"]) + 5.0 * max(0.0, r["transport_score"]))
            controls.append(best_c)
            used_ctrl.add(best_c["site_id"])

    manifest = {
        "evidence_level": "G0_static",
        "mechanism": "scry_addressable_transport_exp1",
        "n_heads_scanned": len(head_rows),
        "nominated_sites": nominated,
        "norm_matched_controls": controls,
        "falsifier": "Knockout of nominated transport heads fails to harm indexed gather/perm more than norm-matched controls or fails selectivity vs neutral BPB.",
    }
    manifest["g0_sha256"] = sign_g0_prediction(manifest)
    return manifest


def score_discovery_radar(
    predicted_scores: Sequence[float],
    observed_effects: Sequence[float],
    *,
    control_scores: Sequence[float] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate predictive validity of a `scry` G0 radar against observed behavioral deltas & `F3` (<0.60)."""
    p = np.asarray(predicted_scores, dtype=np.float64)
    y = np.asarray(observed_effects, dtype=np.float64)
    if p.shape != y.shape or p.size < 2:
        return {"n": int(p.size), "radar_auc": None, "spearman_rho": 0.0, "f3_status": "NOT_EVALUATED"}
    med_y = float(np.median(y))
    pos = y > med_y
    if not np.any(pos) or np.all(pos):
        pos = y >= float(np.max(y))
    auc = _binary_auroc(p, pos)
    rho = _spearman_rho(p, y)
    k_eff = max(1, min(int(top_k), int(p.size)))
    top_idx = np.argsort(-p)[:k_eff]
    prec_at_k = float(np.mean(pos[top_idx]))
    base_rate = float(np.mean(pos))
    enrichment = prec_at_k / max(base_rate, 1e-12)

    ctrl_auc = None
    ctrl_rho = None
    if control_scores is not None:
        c = np.asarray(control_scores, dtype=np.float64)
        if c.shape == y.shape:
            ctrl_auc = _binary_auroc(c, pos)
            ctrl_rho = _spearman_rho(c, y)

    f3_trig = bool(auc is not None and (auc < 0.60 or (ctrl_auc is not None and auc <= ctrl_auc)))
    if auc is None:
        f3_status = "NOT_EVALUATED"
    elif f3_trig:
        f3_status = "TRIGGERED"
    elif ctrl_auc is None:
        # Astra P0-5 fix: never issue CLEAR without a matched baseline control!
        f3_status = "UNCONTROLLED_EXPLORATORY"
    else:
        f3_status = "CLEAR"
    return {
        "n": int(p.size),
        "radar_auc": round(auc, 5) if auc is not None else None,
        "spearman_rho": round(rho, 5),
        "precision_at_k": round(prec_at_k, 5),
        "enrichment_vs_random": round(enrichment, 4),
        "control_auc": round(ctrl_auc, 5) if ctrl_auc is not None else None,
        "control_rho": round(ctrl_rho, 5) if ctrl_rho is not None else None,
        "f3_status": f3_status,
    }
