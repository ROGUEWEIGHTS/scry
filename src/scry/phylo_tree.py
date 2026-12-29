# Depends on: __future__, typing, numpy, scry.forensics_math.
# Provides: Pure-CPU gauge-invariant phylogenetic DNA family tree builder (`build_lineage_tree`, `format_lineage_tree`) using UPGMA clustering over `O(D) x GL(d_h) x P x monomial`-invariant model fingerprints.
"""Pure-CPU gauge-invariant phylogenetic DNA tree builder for neural network checkpoints."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from . import forensics_math as F


def build_lineage_tree(fingerprints: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build pairwise lineage matrix and UPGMA phylogenetic merge tree from extracted fingerprints."""
    n = len(fingerprints)
    raw_names = [str(fp.get("repo") or fp.get("label") or f"model_{i}") for i, fp in enumerate(fingerprints)]
    short_names = [r.split("/")[-1] for r in raw_names]
    # Keep full repo ID whenever basenames collide so leaves & pairs never overwrite each other
    names = [raw_names[i] if short_names.count(short_names[i]) > 1 else short_names[i] for i in range(n)]
    dist = np.zeros((n, n), dtype=np.float64)
    pairs: dict[str, dict[str, Any]] = {}
    pair_tiers: dict[tuple[int, int], str] = {}
    for i in range(n):
        for j in range(i + 1, n):
            cmp = F.compare_lineage_fingerprints(fingerprints[i], fingerprints[j])
            d = float(cmp["lineage_distance"])
            dist[i, j] = dist[j, i] = d
            pairs[f"{names[i]} <-> {names[j]}"] = cmp
            pair_tiers[(i, j)] = pair_tiers[(j, i)] = str(cmp.get("lineage_tier", "different_base"))

    # UPGMA hierarchical clustering (pure NumPy, zero extra deps)
    clusters: dict[int, dict[str, Any]] = {i: {"id": i, "members": [i], "name": names[i], "height": 0.0} for i in range(n)}
    next_id = n
    merges: list[dict[str, Any]] = []
    while len(clusters) > 1:
        keys = sorted(clusters.keys())
        best_pair, best_d = (keys[0], keys[1]), float("inf")
        for ai in range(len(keys)):
            for bi in range(ai + 1, len(keys)):
                ka, kb = keys[ai], keys[bi]
                ma, mb = clusters[ka]["members"], clusters[kb]["members"]
                d_ab = float(np.mean(dist[np.ix_(ma, mb)]))
                if d_ab < best_d:
                    best_d, best_pair = d_ab, (ka, kb)
        ka, kb = best_pair
        ca, cb = clusters.pop(ka), clusters.pop(kb)
        # Derive cluster tier directly from constituent pairwise calls (never contradicts `lineage`!)
        cross_tiers = [pair_tiers[(a, b)] for a in ca["members"] for b in cb["members"]]
        if all(t == "direct_derivative" for t in cross_tiers):
            c_tier = "direct_derivative"
        elif any(t in ("direct_derivative", "shared_ancestor") for t in cross_tiers):
            c_tier = "shared_ancestor"
        else:
            c_tier = "different_base"
        node = {
            "id": next_id,
            "left": ca,
            "right": cb,
            "members": ca["members"] + cb["members"],
            "height": round(best_d, 6),
            "tier": c_tier,
        }
        clusters[next_id] = node
        merges.append({
            "step": len(merges) + 1,
            "left": [names[m] for m in ca["members"]],
            "right": [names[m] for m in cb["members"]],
            "distance": round(best_d, 6),
            "tier": c_tier,
        })
        next_id += 1

    root = next(iter(clusters.values())) if clusters else {}
    return {
        "names": names,
        "distance_matrix": [[round(float(x), 5) for x in row] for row in dist],
        "pairs": pairs,
        "merges": merges,
        "root": root,
    }


def _render_node(node: dict[str, Any], prefix: str = "", is_last: bool = True) -> list[str]:
    conn = "└── " if is_last else "├── "
    if "name" in node:
        return [f"{prefix}{conn}{node['name']}"]
    h = float(node.get("height", 0.0))
    tier_map = {"direct_derivative": "DIRECT", "shared_ancestor": "ANCESTOR", "different_base": "DIFFERENT FAMILY"}
    tag = tier_map.get(str(node.get("tier", "")), "LINKAGE")
    lines = [f"{prefix}{conn}[d={h:.5f} | {tag}]"]
    child_prefix = prefix + ("    " if is_last else "│   ")
    lines.extend(_render_node(node["left"], child_prefix, False))
    lines.extend(_render_node(node["right"], child_prefix, True))
    return lines


def format_lineage_tree(tree: dict[str, Any]) -> str:
    """Render a clean ASCII phylogenetic dendrogram + nearest-neighbor table."""
    lines = ["scry-audit tree | Gauge-Invariant Phylogenetic DNA Tree (O(D) x GL(d_h) x P x monomial invariant)"]
    root = tree.get("root") or {}
    if root:
        lines.extend(_render_node(root, "", True))
    lines.append("")
    lines.append("Merge order:")
    for m in tree.get("merges", []):
        l_s = "+".join(m["left"])
        r_s = "+".join(m["right"])
        lines.append(f"  #{m['step']} d={m['distance']:.5f} [{m['tier']:17s}]  ({l_s})  <->  ({r_s})")
    return "\n".join(lines)
