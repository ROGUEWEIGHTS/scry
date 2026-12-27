# Depends on: dataclasses, math, numpy.
# Provides: NumPy geometry and bounded graph traversal for static scry circuit candidates.
from dataclasses import dataclass
from math import isfinite

import numpy as np


def seed_basis(weights, width, rank, seed):
    """Randomized leading residual directions of stacked read or transposed write maps."""
    if rank < 1:
        raise ValueError("Expected positive circuit rank")
    if any(not np.isfinite(w).all() for w in weights):
        raise ValueError("Nonfinite seed projection")
    size = min(width, rank + 8)
    q = np.random.default_rng(seed).standard_normal((width, size))
    for _ in range(3):
        y = sum(w.T @ (w @ q) for w in weights)
        q, _ = np.linalg.qr(y)
    projected = np.vstack([w @ q for w in weights])
    _, s, vt = np.linalg.svd(projected, full_matrices=False)
    count = min(rank, int(np.sum(s > s[0] * max(width, len(projected)) * np.finfo(float).eps)))
    if not count:
        raise ValueError("Empty signal at seed")
    return q @ vt[:count].T


def signature(weight, basis):
    """Projected Gram normalized by full projection energy, in isotropic units."""
    energy = np.einsum("ij,ij->", weight, weight, dtype=float)
    if not isfinite(energy):
        raise ValueError("Nonfinite projection")
    response = weight @ basis
    gram = response.T @ response
    if energy:
        gram *= len(basis) / energy
        if np.trace(gram) <= len(basis) * (max(weight.shape) * np.finfo(float).eps)**2:
            gram.fill(0)
    return gram


@dataclass
class Component:
    info: dict
    read: dict
    write: np.ndarray

    @property
    def stage(self):
        return 2 * self.info["layer"] + int(self.info["kind"] == "mlp")


def connection(writer, reader, minimum):
    scores = {}
    for name, gram in reader.read.items():
        product = float(np.sum(writer.write * gram))
        # Orthogonal maps can leave positive roundoff after Gram cancellation.
        floor = 8 * len(gram) * np.finfo(float).eps * np.trace(writer.write) * np.trace(gram)
        scores[name] = product / len(gram) if product > floor else 0.
    strength = max(scores.values())
    if strength > 0 and (strength >= minimum or np.isclose(strength, minimum, rtol=1e-12, atol=0)):
        return dict(source=writer.info["id"], target=reader.info["id"],
                    strength=strength, channels=scores)


@dataclass(frozen=True)
class Search:
    direction: str = "downstream"
    max_depth: int = 2
    min_strength: float = 3.
    max_components: int = 32
    paths: str = "mixed"
    pathways: str = "all"
    per_depth_cap: int | None = None
    dedup_kv_groups: bool = False

    def __post_init__(self):
        if (self.direction not in ("upstream", "downstream") or self.max_depth < 0
                or self.max_components < 1 or not 0 <= self.min_strength < float("inf")
                or self.paths not in ("attention", "mlp", "mixed")
                or self.pathways not in ("all", "shared", "exclusive")
                or (self.per_depth_cap is not None and self.per_depth_cap < 1)):
            raise ValueError("Invalid circuit search bounds or filters")


def _walk(nodes, root, search, exclude=()):
    # Within each shortest depth prefer the path with the strongest weakest edge.
    seen = {root: (0, float("inf"), None)}
    frontier = [root]
    forward = search.direction == "downstream"
    for depth in range(1, search.max_depth + 1):
        next_layer = {}
        for current in frontier:
            for key, candidate in nodes.items():
                if key in seen or key in exclude:
                    continue
                a, b = (nodes[current], candidate) if forward else (candidate, nodes[current])
                if a.stage >= b.stage:
                    continue
                edge = connection(a, b, search.min_strength)
                if edge:
                    score = min(seen[current][1], edge["strength"])
                    if key not in next_layer or score > next_layer[key][1]:
                        next_layer[key] = (depth, score, current)
        if not next_layer:
            break
        frontier = sorted(next_layer, key=lambda key: (-next_layer[key][1], key))
        seen.update((key, next_layer[key]) for key in frontier)
    return seen


def extract(nodes, root, search, reference=None):
    """Keep complete shortest paths to selected endpoints, then induce qualifying edges."""
    if search.pathways != "all" and reference is None:
        raise ValueError("Shared and exclusive pathways require --reference")
    if reference == root:
        raise ValueError("Choose a distinct reference")
    nodes = {k: v for k, v in nodes.items() if search.paths in ("mixed", v.info["kind"])}
    if root not in nodes or (reference is not None and reference not in nodes):
        raise ValueError("Seed or reference outside selected components")
    other = _walk(nodes, reference, search) if reference else {}
    seen = _walk(nodes, root, search, other if search.pathways == "exclusive" else ())
    selected = {root: None}
    truncated = False
    depth_counts: dict[int, int] = {}
    seen_kv: set[tuple[int, int]] = set()
    for key in seen:
        if search.pathways == "shared" and key not in other:
            continue
        depth = seen[key][0]
        if depth > 0 and search.per_depth_cap is not None and depth_counts.get(depth, 0) >= search.per_depth_cap:
            truncated = True
            continue
        info = nodes[key].info
        kv_key = None
        if depth > 0 and search.dedup_kv_groups and info.get("kind") == "attention" and "kv_group" in info:
            kv_key = (int(info["layer"]), int(info["kv_group"]))
            if kv_key in seen_kv:
                continue
        path = []
        cur = key
        while cur not in selected:
            path.append(cur)
            cur = seen[cur][2]
        if len(selected) + len(path) > search.max_components:
            truncated = True
            continue
        selected.update(dict.fromkeys(reversed(path)))
        if kv_key is not None:
            seen_kv.add(kv_key)
        if depth > 0:
            depth_counts[depth] = depth_counts.get(depth, 0) + 1
    records, edges = [], []
    for key in selected:
        component = nodes[key]
        depth, score, parent = seen[key]
        records.append(dict(**component.info, depth=depth, parent=parent,
                            bottleneck=score if parent else None,
                            shared=key in other if reference else None,
                            connector=bool(parent and search.pathways == "shared" and key not in other)))
        for target in selected:
            if component.stage < nodes[target].stage:
                edge = connection(component, nodes[target], search.min_strength)
                if edge:
                    edges.append(edge)
    return dict(schema="scry.circuit.v1", evidence="candidate", causal_evidence="untested",
                root=root, reference=reference, search=vars(search).copy(), truncated=truncated,
                metric="max normalized squared projected composition (per-channel isotropic mean 1 for independent fixed basis)",
                nodes=records, edges=edges)
