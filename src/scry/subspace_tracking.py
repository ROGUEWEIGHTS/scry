# Depends on: collections, itertools, math, numpy.
# Provides: NumPy-only residual subspace geometry and bounded downstream attention path search.
from collections import defaultdict
from itertools import combinations
from math import isclose

import numpy as np


def orthogonalize(matrix, width):
    """Accept arbitrary real basis columns, discarding numerical null directions."""
    a = np.asarray(matrix)
    if (a.ndim != 2 or a.shape[0] != width or not a.shape[1]
            or a.dtype.kind not in "iuf" or not np.isfinite(a).all()):
        raise ValueError(f"Expected a finite real [{width}, rank] basis")
    u, s, _ = np.linalg.svd(a.astype(float), full_matrices=False)
    rank = int(np.sum(s > s[0] * max(a.shape) * np.finfo(float).eps))
    if not rank:
        raise ValueError("Empty source span")
    return u[:, :rank].copy()


def _spectrum(s, floor):
    s = s[s > floor]
    if not len(s):
        return dict(rank=0, effective_rank=0., norm=0.)
    norm = np.linalg.norm(s)
    return dict(rank=len(s), effective_rank=float(1 / np.sum((s / norm)**4)), norm=float(norm))


def _measure(weight, basis):
    # Cast a single component, including for float32 checkpoint weights.
    w = np.asarray(weight, dtype=float)
    norm = np.linalg.norm(w)
    if not np.isfinite(norm):
        raise ValueError("Nonfinite projection")
    response = w @ basis
    floor = norm * max(w.shape) * np.finfo(float).eps
    _, singular, right = np.linalg.svd(response, full_matrices=False)
    metrics = _spectrum(singular, floor)
    fraction = (metrics["norm"] / norm)**2 if norm else 0.
    metrics.update(fraction=float(fraction), enrichment=float(fraction * len(basis) / basis.shape[1]))
    # Carry response strength into joint rank tests. Unit-normalizing weak
    # singular directions would amplify roundoff into apparent new dimensions.
    rank = metrics["rank"]
    sensed = right[:rank].T * (singular[:rank] / metrics["norm"]) if rank else None
    return metrics, response, float(norm), sensed


def _image(o, response, scale, basis):
    product = np.asarray(o, dtype=float) @ response
    u, s, _ = np.linalg.svd(product, full_matrices=False)
    metrics = _spectrum(s, scale * max(o.shape) * np.finfo(float).eps)
    child = u[:, :metrics["rank"]]
    metrics["retained_fraction"] = (
        float(np.linalg.norm(basis.T @ product)**2 / np.sum(s*s)) if metrics["rank"] else None
    )
    return metrics, child


def _operations(weights, heads, groups):
    q, k, v, o = weights
    for h, (query, output) in enumerate(zip(np.split(q, heads), np.split(o, heads, axis=1))):
        group = h // (heads // groups)
        rows = slice(group * len(query), (group+1) * len(query))
        yield dict(head=h, kv_group=group), dict(q=query, k=k[rows], v=v[rows]), output


def _hit(metrics, cutoff):
    score = metrics["enrichment"]
    return bool(metrics["rank"] and (score >= cutoff or isclose(score, cutoff, rel_tol=1e-12)))


def _profile(basis, readers, output, cutoff):
    scores, sensed = {}, {}
    for key, weight in readers.items():
        scores[key], response, norm, sensed[key] = _measure(weight, basis)
        if key == "v":
            value, v_norm = response, norm
    write, _, o_norm, _ = _measure(output.T, basis)
    hits = [key for key, m in scores.items() if _hit(m, cutoff)]
    row = dict(read=scores, write=write, signals=hits, write_hit=_hit(write, cutoff))
    child = None
    if "v" in readers:
        row["ov"], child = _image(output, value, o_norm*v_norm, basis)
    return row, child, [sensed[key] for key in hits]


def _convergence(incoming, active):
    # Check pairs so adding a third source spanning both cannot hide a join.
    spans = {name: active[name] @ np.column_stack(parts) for name, parts in incoming.items()}
    ranks = {name: np.linalg.matrix_rank(span) for name, span in spans.items()}
    for left, right in combinations(spans, 2):
        combined = np.column_stack((spans[left], spans[right]))
        rank = int(np.linalg.matrix_rank(combined))
        if rank > max(ranks[left], ranks[right]):
            yield dict(sources=[left, right], joint_rank=rank)


def _record_layer(layer, operations, active, nodes, cutoff, hops, fanout, branches):
    rows, candidates, joins = [], [], []
    for op, readers, output in operations:
        incoming = {}
        for name, basis in active.items():
            row, child, sensed = _profile(basis, readers, output, cutoff)
            downstream = layer > nodes[name]["after_layer"]
            row.update(source=name, downstream=downstream, **op)
            rows.append(row)
            if not downstream or not row["signals"]:
                continue
            incoming[name] = sensed
            branches[name].append(dict(layer=layer, **op))
            if (fanout and "v" in row["signals"] and child.shape[1]
                    and nodes[name]["hops"] < hops):
                score = row["ov"]["norm"] / np.sqrt(basis.shape[1])
                candidates.append((score, row, child))
                candidates.sort(key=lambda item: -item[0])
                del candidates[fanout:]
        if len(incoming) > 1:
            joins.extend(dict(**op, **join) for join in _convergence(incoming, active))
    return dict(layer=layer, components=rows, convergence=joins), candidates


def _node(layer, rank, hops, **origin):
    return dict(after_layer=layer, rank=rank, hops=hops, **origin,
                tested_layers=[], read_layers=[], write_layers=[])


def track(sources, after_layer, width, heads, groups, layers, *, cutoff=3., fanout=2,
          capacity=4, hops=2):
    """Consume (layer id, QKVO, optional gate/up/down) tuples once, in depth order."""
    if (not sources or groups < 1 or heads % groups or heads < 1 or not 0 < cutoff < np.inf
            or min(hops, fanout, capacity) < 0 or fanout > capacity or after_layer < -1):
        raise ValueError("Check sources, KV groups, cutoff and search bounds")
    roots = {f"s{i}": orthogonalize(a, width) for i, a in enumerate(sources)}
    nodes = {key: _node(after_layer, a.shape[1], 0) for key, a in roots.items()}
    live, records, branches = {}, [], defaultdict(list)
    previous = -1
    for layer, weights, mlp in layers:
        if layer <= previous:
            raise ValueError("Expected increasing layer ids")
        previous = layer
        ops = list(_operations(weights, heads, groups))
        if mlp is not None:
            gate, up, down = mlp
            if gate.shape != up.shape or up.shape != down.T.shape:
                raise ValueError("Inconsistent dense MLP projections")
            ops.append((dict(mlp=True), dict(gate=gate, up=up), down))
            del gate, up, down
        record, candidates = _record_layer(layer, ops, roots | live, nodes, cutoff, hops, fanout, branches)
        records.append(record)
        for name in roots.keys() | live.keys():
            node = nodes[name]
            rows = [r for r in record["components"] if r["source"] == name]
            node["tested_layers"].append(layer)
            for field, signal in (("read_layers", "signals"), ("write_layers", "write_hit")):
                if any(r[signal] for r in rows):
                    node[field].append(layer)
        for _, row, child in candidates:
            key = f"s{len(nodes)}"
            row["child"] = key
            nodes[key] = _node(layer, child.shape[1], nodes[row["source"]]["hops"]+1,
                               head=row["head"], parent=row["source"])
            live[key] = child
        while len(live) > capacity:
            key = next(iter(live))
            nodes[key]["last_tested_layer"] = layer
            del live[key]
        del ops, weights, mlp
    return dict(nodes=nodes, layers=records, branching={k: v for k, v in branches.items() if len(v) > 1},
                cutoff=cutoff, fanout=fanout, capacity=capacity, hops=hops,
                evidence="Static potential only. Thresholds uncalibrated. Causal evidence untested.")
