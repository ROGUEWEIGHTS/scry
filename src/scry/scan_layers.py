# Depends on NumPy, the original scanner, circuit_extras, and optional compact OV/QK routines. Streams one layer at a time.
from pathlib import Path
import sys

from .circuit_extras import analyze_mlp_layer, gqa_group_balance, ov_spectrum_sign, qk_effective_rank_groups
from .diagnostics import compare_teams, position_profile, prepare_readers, team_evidence
from .xray_core import ScalingOptions, analyze_layer_qo, scan_bus_coupling, static_cliff_team


def _composites(row, wo, q, k, v, seed, min_ratio, min_team_size, solver, unit_composites=False):
    directory = str(Path(__file__).resolve().parents[1] / "gauge_invariance")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    from .gauge_invariants import analyze_composite_bilinear, ov_factors_from_weights, qk_factors_from_weights

    h, g = row["n_heads"], row["n_kv_heads"]
    for key, factor, a, b, offset in (
        ("ov", ov_factors_from_weights, v, wo, 500),
        ("qk", qk_factors_from_weights, q, k, 600),
    ):
        result, _ = analyze_composite_bilinear(
            *factor(a, b, h, g), subspace_k=0, seed=seed+offset,
            orient_right_vectors=True, unit_normalize=unit_composites,
            min_team_size=min_team_size, solver=solver,
        )
        result["evidence"] = team_evidence(result["cliff_team_heads"], result["cliff_ratio"], h, g, min_ratio)
        row[key] = result
    row["o_vs_ov"] = compare_teams(row["cliff_team_heads"], row["ov"]["cliff_team_heads"], h // g)
    row["q_vs_qk"] = compare_teams(row["query"]["cliff_team_heads"], row["qk"]["cliff_team_heads"], h // g)
    row["ov_sign"] = ov_spectrum_sign(v, wo, h, g)
    row["gqa_balance"] = gqa_group_balance(v, wo, h, g)
    row["qk_eff_rank"] = qk_effective_rank_groups(q, k, h, g)


def query_weights(weight, meta):
    if not meta["split_gated_q"]:
        return weight
    h, d, width = meta["n_heads"], meta["head_dim"], meta["d_model"]
    return weight.reshape(h, 2*d, width)[:, :d, :].reshape(h*d, width)


def scan_layer(load, layer, meta, seed, source_rank, rank, compare, min_ratio, lags=(), theta=None,
               min_team_size=3, solver=ScalingOptions(), *, unit_composites=False, load_mlp=None,
               load_mlp_norms=None, capture=None):
    wo = load(layer, "o_proj")
    q = query_weights(load(layer, "q_proj"), meta)
    h, g = meta["n_heads"], meta["n_kv_heads"]
    row, basis = analyze_layer_qo(wo, q, n_heads=h, n_kv_heads=g, subspace_k=source_rank,
                                  seed=seed, min_team_size=min_team_size, solver=solver)
    row.update(layer=layer, seed=seed)
    interval = meta["no_rope_layer_interval"]
    mask = meta.get("no_rope_layers")
    no_position = mask[layer] == 0 if mask is not None else bool(interval and (layer+1) % interval == 0)
    if mask is not None or interval or lags:
        row["pos_type"] = "NoPE" if no_position else "RoPE"
    row["evidence"] = team_evidence(row["cliff_team_heads"], row["cliff_ratio"], h, g, min_ratio)
    if source_rank and not basis.shape[1]:
        row["evidence"].update(status="abstain", candidate_heads=[], reason="empty_writer_span")
    query, _, ratio = static_cliff_team(row["q_retention"], min_k=min_team_size)
    row["query"] = {"cliff_team_heads": query, "cliff_ratio": ratio,
                    "evidence": team_evidence(query, ratio, h, g, min_ratio)}
    if compare or lags or capture is not None:
        k = load(layer, "k_proj")
        if lags:
            # NoPE takes precedence over the configured rotary base.
            row["position_profile"] = position_profile(q, k, h, g, lags, None if no_position else theta)
        if compare or capture is not None:
            v = load(layer, "v_proj")
            if capture is not None:
                capture(layer, q, k, v, wo)
        if compare:
            _composites(row, wo, q, k, v, seed, min_ratio, min_team_size,
                        solver, unit_composites=unit_composites)
        del k
        if compare or capture is not None:
            del v
    if load_mlp is not None:
        w_gate, w_up, w_down = load_mlp(layer)
        norm_kw = load_mlp_norms(layer) if load_mlp_norms is not None else {}
        row["mlp"] = analyze_mlp_layer(w_gate, w_up, w_down, include_3tensor=True, **norm_kw)
    fits = dict(row["scaling"])
    if compare:
        fits.update(ov=row["ov"]["scaling"], qk=row["qk"]["scaling"])
    row["unfinished_solves"] = [f"{kind}.{side}" for kind, pair in fits.items()
                                for side, fit in pair.items() if not fit["converged"]]
    return row, basis


def scan_edges(load, layers, sources, bases, meta, rank, all_edges):
    """One Q/K/V read per visited destination irrespective of source count."""
    result = {f"L{src:02d}": [] for src in sources}
    tested = 0
    for dst in layers:
        upstream = [src for src in sources if src < dst]
        if not upstream:
            continue
        q = query_weights(load(dst, "q_proj"), meta)
        k, v = load(dst, "k_proj"), load(dst, "v_proj")
        readers = prepare_readers(q, k, v)
        for src in upstream:
            edge, _ = scan_bus_coupling(bases[src], q, k, v, bases.get(dst), rank, prepared_readers=readers)
            edge["write_overlap_tested"] = bases.get(dst) is not None
            tested += 1
            if all_edges or edge["signals"]:
                result[f"L{src:02d}"].append({"target_layer": dst, **edge})
        del readers, q, k, v
    return result, tested
