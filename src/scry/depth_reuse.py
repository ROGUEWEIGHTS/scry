# Depends on NumPy. Compares signed attention operators across physical depths without loading a model.
import numpy as np


def probes(width, seed, size=24):
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal((width, size), dtype=np.float32) for _ in range(2))


def _unit(products, floor):
    rows = products.reshape(len(products), -1).astype(np.float64)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all():
        raise ValueError("Nonfinite operator projection")
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > floor[:, None])


def fingerprint(q, k, v, o, heads, groups, probes):
    """Sketch A.T @ Q_h.T @ K_g @ B and A.T @ O_h @ V_g @ B in shared residual coordinates."""
    a, b = probes

    def product(left, right):
        x = (left @ a).reshape(heads, -1, a.shape[1]).astype(np.float64)
        y = (right @ b).reshape(groups, -1, b.shape[1]).astype(np.float64)
        y = y.repeat(heads // groups, axis=0)
        # Cancellation can leave a nonzero sketch even for an exactly zero operator.
        scale = np.linalg.norm(x, axis=(1, 2)) * np.linalg.norm(y, axis=(1, 2))
        eps = max(np.finfo(np.result_type(w, p)).eps for w, p in ((left, a), (right, b)))
        floor = 8 * eps * np.sqrt(a.shape[0]) * scale
        return _unit(x.transpose(0, 2, 1) @ y, floor)

    return product(q, k), product(o.T, v)


def _matches(scores, threshold):
    """Greedy one-to-one matches. Resolve ties by row-major head indices."""
    i, j = np.where(scores >= threshold * (1 - 1e-14))
    used_i, used_j = set(), set()
    for idx in np.argsort(-scores[i, j], kind="stable"):
        src, dst = int(i[idx]), int(j[idx])
        if src not in used_i and dst not in used_j:
            used_i.add(src)
            used_j.add(dst)
            yield src, dst


def _pair(left, right, threshold):
    qk, ov = (np.clip(x @ y.T, -1, 1) for x, y in zip(left, right))
    joint = np.minimum(qk, ov)
    matches = {}
    for name, scores in (("joint", joint), ("qk", qk), ("ov", ov)):
        matches[name] = [
            dict(source_head=i, target_head=j, qk=float(qk[i, j]), ov=float(ov[i, j]))
            for i, j in _matches(scores, threshold)
        ]
    return dict(matches=matches, peak_joint=float(joint.max()),
                peak_qk=float(qk.max()), peak_ov=float(ov.max()))


def _blocks(pairs, heads):
    """Maximal diagonal runs of majority matches. Never bridge skipped physical layers."""
    hits = {(p["source"], p["target"]): len(p["matches"]["joint"])
            for p in pairs if 2 * len(p["matches"]["joint"]) > heads}
    blocks = []
    for i, j in hits:
        if (i-1, j-1) in hits or (i+1, j+1) not in hits:
            continue
        length = 2
        while (i+length, j+length) in hits:
            length += 1
        blocks.append(dict(source=i, target=j, length=length, offset=j-i))
    return sorted(blocks, key=lambda b: (-b["length"], b["source"], b["target"]))


def compare_depths(layers, signatures, threshold, seed, size):
    """All unordered depth pairs. Rank by joint coverage then strongest joint score."""
    if not 0 < threshold <= 1:
        raise ValueError("Reuse threshold must be in (0, 1]")
    heads = len(signatures[layers[0]][0])
    pairs = [dict(source=i, target=j, offset=j-i,
                  **_pair(signatures[i], signatures[j], threshold))
             for index, i in enumerate(layers) for j in layers[index+1:]]
    pairs.sort(key=lambda p: (-len(p["matches"]["joint"]), -p["peak_joint"]))
    return dict(layers=layers, heads=heads, threshold=threshold, seed=seed, probe_width=size,
                method="signed cosine of shared Gaussian sketches of Q.T K and O V at lag zero",
                scope="Static full-attention candidates only. No activation or causal evidence.",
                pairs=pairs, blocks=_blocks(pairs, heads))


def conjugacy_fingerprint(q, k, v, o, heads, groups, *, max_rank=32):
    """Build compact active-span operator cores for QK and OV heads (basis-free conjugacy mode)."""
    from .conjugacy_math import compact_endomorphism

    d_model = q.shape[1]
    d_h = q.shape[0] // heads
    gs = heads // groups
    q_h = np.asarray(q, dtype=np.float64).reshape(heads, d_h, d_model)
    k_g = np.asarray(k, dtype=np.float64).reshape(groups, d_h, d_model)
    v_g = np.asarray(v, dtype=np.float64).reshape(groups, d_h, d_model)
    o_h = np.asarray(o, dtype=np.float64).T.reshape(heads, d_h, d_model)
    qk_cores = [compact_endomorphism(q_h[h], k_g[h // gs], max_rank=max_rank) for h in range(heads)]
    ov_cores = [compact_endomorphism(o_h[h], v_g[h // gs], max_rank=max_rank) for h in range(heads)]
    return qk_cores, ov_cores


def compare_depths_conjugacy(
    layers, head_cores, *, thresholds=(0.7, 0.8, 0.9), d_model=None, head_dim=None, seed=2026, max_rank=32
):
    """Cross-depth basis-aligned conjugacy and primitive count analysis."""
    from .conjugacy_math import analyze_depth_conjugacy

    return analyze_depth_conjugacy(
        layers, head_cores, thresholds=thresholds, d_model=d_model, head_dim=head_dim, seed=seed, max_rank=max_rank
    )


def summary(report):
    """Compact depth map plus strongest head correspondences for each operator."""
    layers, pairs = report["layers"], report["pairs"]
    yield f"=== Static reuse candidates (cosine >= {report['threshold']:g}) ==="
    if not pairs:
        yield "Need two full-attention layers for a comparison."
        return
    if len(layers) <= 80:
        yield "Joint matches by depth (columns in row order, . none, + minority/tie, # majority, @ all)"
        counts = {(p["source"], p["target"]): len(p["matches"]["joint"]) for p in pairs}
        width = max(2, len(str(max(layers))))
        for index, i in enumerate(layers):
            cells = []
            for j in layers[index+1:]:
                n = counts[i, j]
                cells.append("@" if n == report["heads"] else "#" if 2*n > report["heads"]
                             else "+" if n else ".")
            yield f"L{i:0{width}d} " + " " * index + "|" + "".join(cells)
    for block in report["blocks"][:5]:
        i, j, span = block["source"], block["target"], block["length"]-1
        yield f"Repeated span L{i}–{i+span} / L{j}–{j+span} (offset +{j-i})"
    for name in ("joint", "qk", "ov"):
        hits = [p for p in pairs if p["matches"][name]]
        hits.sort(key=lambda p: (-len(p["matches"][name]), -p["peak_"+name]))
        yield f"{name.upper()} candidates in {len(hits)}/{len(pairs)} pairs"
        if not hits:
            peak = max(pairs, key=lambda p: p["peak_"+name])
            score = peak["peak_"+name]
            yield f"  Below cutoff: L{peak['source']} ~ L{peak['target']} ({score:.3f})"
        for p in hits[:5]:
            matches = p["matches"][name]
            m = matches[0]
            yield (f"  L{p['source']} H{m['source_head']} ~ L{p['target']} H{m['target_head']} "
                   f"QK {m['qk']:.3f} OV {m['ov']:.3f} ({len(matches)}/{report['heads']} heads)")
    if "conjugacy" in report:
        conj = report["conjugacy"]
        yield f"=== Basis-free Conjugacy Primitives ({conj['n_total_heads']} heads) ==="
        for kind in ("joint", "qk", "ov"):
            p = conj["primitives"][kind]
            pts = ", ".join(f"tau={c['tau']:g}:{c['n_primitives_avg_linkage']}" for c in p["curve"])
            null_p95 = p["null_baseline"]["p95"]
            yield f"  {kind.upper()} primitives ({pts}) pair_max={p['pair_max']:.3f} null_p95={null_p95}"
