# Depends on: glm54_mlx, mlx, numpy, scry.loop_math.
# Provides: Optional MLX observer. Reduce each chunk to paired scalar measurements on the CPU.
import mlx.core as mx
import numpy as np

from .loop_math import compare_updates, routing


def cpu(x):
    return np.array(x.astype(mx.float32))


class Visits:
    def __init__(self, offset, ids):
        self.rows = [dict(position=offset+i, token=t, layers={}) for i, t in enumerate(ids)]
        self.first = {}

    def routes(self, ids):
        self.ids = ids.tolist()

    def attention(self, prob):
        # The banks have equal physical length even when local keys are masked.
        split = prob.shape[-1] // 2
        self.global_mass = prob[..., :split].sum(axis=-1).mean(axis=0).tolist()

    def layer(self, layer, visit, attention, mlp):
        if visit == 0:
            self.first[layer] = (cpu(attention), cpu(mlp), self.ids)
            return
        a, m, ids = self.first.pop(layer)
        attn_pairs = compare_updates(a, cpu(attention))
        mlp_pairs = compare_updates(m, cpu(mlp))
        for i, row in enumerate(self.rows):
            row["layers"][str(layer)] = dict(attention=attn_pairs[i], mlp=mlp_pairs[i],
                                              routing=routing(ids[i], self.ids[i]),
                                              global_mass=self.global_mass[i])

    def core(self, visit, gate, delta):
        if visit == 0:
            self.delta = cpu(delta)
            self.gates = gate.flatten().tolist()
            return
        pairs = compare_updates(self.delta, cpu(delta))
        for i, value in enumerate(gate.flatten().tolist()):
            self.rows[i].update(gates=[self.gates[i], value], gated_update=pairs[i])


def replay(path, ids):
    from glm54_mlx.checkpoint import load
    from glm54_mlx.model import Loop
    mx.set_cache_limit(512 * 1024**2)
    model = Loop(load(path))
    rows = []
    for i in range(0, len(ids), 64):
        chunk = ids[i:i+64]
        model.observer = Visits(i, chunk)
        logits = model.step(chunk)
        rows.extend(model.observer.rows)
    if not mx.isfinite(logits).all().item():
        raise FloatingPointError("Nonfinite next-token logits")
    return dict(tokens=rows, next_token=mx.argmax(logits).item(), mlx=mx.__version__,
                peak_gib=mx.get_peak_memory()/2**30)
