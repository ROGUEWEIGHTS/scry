# Depends on: numpy, scry.functional_math.
# Provides: NumPy and functional_math provide paired operator sketches and scalar timelines.
import numpy as np

from .functional_math import cosine

SIZE = 24


def response(left, right):
    """Drop roundoff relative to the sum of individual rank-one term norms."""
    result = left @ right
    # Pair channel norms before summing so reciprocal channel scaling cancels.
    norms = np.sqrt(np.einsum("ij,ij->j", left, left, dtype=float))
    bound = norms @ np.linalg.norm(right, axis=1)
    if np.linalg.norm(result) <= 1e-12 * bound:
        result.fill(0)
    return result


def attention(weights, layout, layer, probes, rng):
    """Sample each signed product and pool residual images with independent signs."""
    h, g, k, d = (layout[key] for key in ("n_heads", "n_kv_heads", "head_dim", "d_model"))
    q, key, v, o = weights
    if (q.shape, key.shape, v.shape, o.shape) != ((h*k, d), (g*k, d), (g*k, d), (d, h*k)):
        raise ValueError(f"Attention shape mismatch at layer {layer}")
    a, query_probe, value_probe = probes
    images = {name: np.zeros_like(query_probe) for name in ("QK", "OV")}
    sketches = {}
    for i in range(h):
        group = i // (h//g)
        value = layout["v_maps"][layer][i]
        for name, left, right, j, b in (("QK", q, key, group, query_probe),
                                       ("OV", o.T, v, value, value_probe)):
            x = left[i*k:(i+1)*k].astype(float)
            y = right[j*k:(j+1)*k].astype(float) @ b
            image = response(x.T, y)
            images[name] += image * rng.choice([-1, 1], SIZE)
            sketches[f"L{layer} H{i} {name}"] = a.T @ image
    return images, sketches


def mlp(weights, width, b):
    gate, up, down = weights
    shape = (width, len(b))
    if (gate.shape, up.shape, down.shape) != (shape, shape, shape[::-1]):
        raise ValueError("MLP shape mismatch")
    x = gate @ b
    silu = x * np.exp(-np.logaddexp(0, -x))
    return response(down, silu * (up @ b))


def overlap(x, y):
    """Energy-weighted overlap of two residual images, relative to isotropy."""
    denom = np.sum(x*x)*np.sum(y*y)
    return float(len(x)*np.sum((x.T @ y)**2)/denom) if denom else None


def measure(layout, load, load_mlp, seed):
    rng = np.random.default_rng(seed)
    d = layout["d_model"]
    a, query_probe, value_probe, mlp_probe = rng.standard_normal((4, d, SIZE))
    values, sketches, writers = {}, {}, {}
    for layer in layout["full_attention_layers"]:
        images, heads = attention(load(layer), layout, layer, (a, query_probe, value_probe), rng)
        sketches.update(heads)
        for src, writer in writers.items():
            values[f"Bus L{src} OV → L{layer} QK"] = overlap(writer, images["QK"])
        writers[layer] = images["OV"]
        if load_mlp:
            response = mlp(load_mlp(layer), layout["widths"][layer], mlp_probe)
            sketches[f"L{layer} MLP"] = a.T @ response
            values[f"L{layer} OV ∩ MLP writes"] = overlap(images["OV"], response)
        for name, x in images.items():
            gram = x.T @ x
            energy = np.trace(gram)
            values[f"L{layer} {name} effective rank"] = (
                float(energy**2 / np.sum(gram**2)) if energy else 0.)
    for name, x in sketches.items():
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite sketch for {name}")
        values[name+" RMS"] = float(np.linalg.norm(x)/SIZE)
    return values, sketches


def similarity(x, y):
    if np.array_equal(x, y):
        return 1.0 if x.any() else None
    return cosine(x, y)


def difference(x, y):
    return None if x is None or y is None else x-y


def timeline(samples):
    """Consume one snapshot at a time. Retain only initial and previous sketches."""
    series = {}
    for index, (values, current) in enumerate(samples):
        if not index:
            initial = previous = current
            keys = values.keys()
        if keys != values.keys() or initial.keys() != current.keys():
            raise ValueError("Inconsistent checkpoint measurements")
        point = values.copy()
        for name, x in current.items():
            for ref, baseline in (("first", initial), ("previous", previous)):
                point[f"{name} cosine vs {ref}"] = (
                    similarity(x, baseline[name]) if index or ref == "first" else None)
        for name, value in point.items():
            series.setdefault(name, []).append(value)
        previous = current
    return {key: dict(values=row,
                      delta_previous=[None]+[difference(x, y) for x, y in zip(row[1:], row)],
                      delta_first=[difference(x, row[0]) for x in row])
            for key, row in series.items()}
