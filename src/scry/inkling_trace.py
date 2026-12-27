# Depends on: collections, contextlib, itertools, json, mlx, mlx_lm, numpy, os, pathlib, scry.inkling_math, scry.inkling_qk_math, scry.loop_math, sys.
# Provides: Instrument the local MLX-LM Inkling fork (including optional Goodfire QK-neuron projections).
from collections import defaultdict
from contextlib import contextmanager
from itertools import combinations
import json
from pathlib import Path
import sys

import mlx.core as mx
from mlx import nn
import numpy as np

from .inkling_math import check_coverage
from .inkling_qk_math import qk_config, summarize_qk_activations
from .loop_math import compare_updates, routing


class _ReluModule(nn.Module):
    def __call__(self, x):
        return mx.maximum(x, 0)


class QKNeuronProjection(nn.Module):
    """MLX drop-in for Goodfire's sparse 2x Q/K attention-neuron projection."""

    def __init__(self, weight, bias, dec, num_heads: int, neurons_per_head: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.neurons_per_head = neurons_per_head
        self.head_dim = head_dim
        self.weight = weight
        self.bias = bias
        self.dec = dec
        self.relu = _ReluModule()

    def __call__(self, x):
        orig = x.shape
        x2 = x.reshape(-1, orig[-1]).astype(self.weight.dtype)
        pre = (mx.matmul(x2, self.weight.T) + self.bias).reshape(
            *orig[:-1], self.num_heads * self.neurons_per_head
        )
        z_flat = self.relu(pre)
        z = z_flat.reshape(-1, self.num_heads, self.neurons_per_head)
        out = mx.matmul(z.transpose(1, 0, 2), self.dec).transpose(1, 0, 2)
        return out.reshape(*orig[:-1], self.num_heads * self.head_dim).astype(x.dtype)


def install_qk_neurons(model, weights_path: Path, cfg: dict):
    """Validate and install folded Q/K neuron projections onto every physical attention layer."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing QK neurons weights file: {weights_path}")
    sd = mx.load(str(weights_path))
    layers = model.model.language_model.layers
    n_layers = cfg["num_physical_layers"]
    n_qh, n_kvh = cfg["num_query_heads"], cfg["num_key_value_heads"]
    m_head, hd = cfg["neurons_per_head"], cfg["head_dim"]
    if len(layers) != n_layers:
        raise ValueError(f"Expected {n_layers} layers for QK neurons, got {len(layers)}")

    expected = {}
    for li, layer in enumerate(layers):
        att = layer.self_attn
        d_in = att.q_proj.weight.shape[1]
        for tag, nh in (("q", n_qh), ("k", n_kvh)):
            specs = {
                f"layers.{li}.w{tag}": (nh * m_head, d_in),
                f"layers.{li}.b{tag}": (nh * m_head,),
                f"layers.{li}.dec_{tag}": (nh, m_head, hd),
            }
            for key, shape in specs.items():
                if key not in sd or tuple(sd[key].shape) != shape:
                    raise ValueError(f"Missing or malformed QK tensor {key}: expected {shape}")
            expected[(li, tag)] = (att.q_proj.weight.dtype if tag == "q" else att.k_proj.weight.dtype, nh)

    for li, layer in enumerate(layers):
        att = layer.self_attn
        q_dt, _ = expected[(li, "q")]
        k_dt, _ = expected[(li, "k")]
        att.q_proj = QKNeuronProjection(
            sd[f"layers.{li}.wq"].astype(q_dt),
            sd[f"layers.{li}.bq"].astype(q_dt),
            sd[f"layers.{li}.dec_q"].astype(q_dt),
            n_qh, m_head, hd,
        )
        att.k_proj = QKNeuronProjection(
            sd[f"layers.{li}.wk"].astype(k_dt),
            sd[f"layers.{li}.bk"].astype(k_dt),
            sd[f"layers.{li}.dec_k"].astype(k_dt),
            n_kvh, m_head, hd,
        )
    return model


def load(path):
    import os
    fork = os.environ.get("SCRY_MLX_LM_PATH")
    if fork and (Path(fork) / "mlx_lm/models/inkling2/model.py").is_file():
        sys.path.insert(0, fork)
    try:
        from mlx_lm.models.inkling2.model import Model
        from mlx_lm.utils import load_model
    except ImportError as exc:
        raise ValueError("Inkling replay requires an Inkling-enabled mlx_lm on PYTHONPATH (or SCRY_MLX_LM_PATH)") from exc
    model, _ = load_model(path, model_config={"vision_config": None}, trust_remote_code=False)
    if not isinstance(model, Model):
        raise ValueError("Expected the MLX-LM Inkling model")
    cfg = qk_config(json.loads((Path(path) / "config.json").read_text()))
    if cfg is not None:
        install_qk_neurons(model, Path(path) / cfg["weights_file"], cfg)
    return model


class Tap:
    def __init__(self, module, record):
        self.module = module
        self.record = record

    def __getattr__(self, key):
        return getattr(self.module, key)

    def __call__(self, *args, **kwargs):
        out = self.module(*args, **kwargs)
        self.record(args, out)
        return out


def gate_effect(args, output):
    state, message = args
    delta = output.astype(mx.float32) - state.astype(mx.float32)
    return mx.stack([mx.linalg.norm(x.astype(mx.float32), axis=-1)
                     for x in (message, delta)], axis=-1)


@contextmanager
def observe(model, core):
    data = defaultdict(list)
    replacements = []

    def tap(parent, attr, key, transform):
        original = getattr(parent, attr)
        replacements.append((parent, attr, original))
        setattr(parent, attr, Tap(original, lambda args, out: data[key].append(transform(args, out))))

    try:
        for i in core:
            layer = model.model.language_model.layers[i]
            for attr, name in [("post_attention_convolution", "attention"),
                               ("post_mlp_convolution", "mlp")]:
                tap(layer, attr, (i, name), lambda args, out: out[0])
            tap(layer.mlp, "gate", (i, "router"), lambda args, out: out[0])
            if isinstance(layer.self_attn.q_proj, QKNeuronProjection):
                tap(layer.self_attn.q_proj, "relu", (i, "q_neurons"), lambda args, out: out[0])
                tap(layer.self_attn.k_proj, "relu", (i, "k_neurons"), lambda args, out: out[0])
            for channel, attr in [("q","q_message_gate"), ("k","k_message_gate"),
                                  ("v","v_message_gate"), ("mlp","mlp_message_gate")]:
                gate = getattr(layer, attr)
                tap(layer, attr, (i, channel, "effect"), gate_effect)
                for part, projection in [("gain","message_gate_proj"), ("forget","forget_gate_proj")]:
                    tap(gate, projection, (i, channel, part),
                        lambda args, out: mx.tanh(out).mean(axis=-1))
        yield data
    finally:
        for parent, attr, original in reversed(replacements):
            setattr(parent, attr, original)


def summarize(data, core, ids, start, qk_cfg=None):
    rows = [dict(position=start+j, token=t, layers={}) for j,t in enumerate(ids)]
    for i in core:
        if any(len(data[i, name]) != 3 for name in ("attention", "mlp", "router")):
            raise ValueError(f"Expected three visits to layer {i}")
        for row in rows:
            row["layers"][str(i)] = dict(pairs={}, messages={})
        routes = [x[0].tolist() for x in data[i, "router"]]
        branches = {name: [np.array(x[0].astype(mx.float32)) for x in data[i, name]]
                    for name in ("attention","mlp")}
        for a,b in combinations(range(3), 2):
            metrics = {k: compare_updates(v[a], v[b]) for k,v in branches.items()}
            for j,row in enumerate(rows):
                pair = {key: value[j] for key,value in metrics.items()}
                pair["routing"] = routing(routes[a][j], routes[b][j])
                row["layers"][str(i)]["pairs"][f"{a+1}-{b+1}"] = pair
        for channel in ("q","k","v","mlp"):
            effect, gain, forget = [[x[0].tolist() for x in data[i, channel, key]]
                                    for key in ("effect","gain","forget")]
            if not len(effect) == len(gain) == len(forget) == 2:
                raise ValueError(f"Expected messages on passes 2 and 3 at layer {i}")
            for j,row in enumerate(rows):
                row["layers"][str(i)]["messages"][channel] = [
                    dict(visit=p+2, message_norm=effect[p][j][0], mix_delta_norm=effect[p][j][1],
                         gain_mean=gain[p][j], forget_mean=forget[p][j]) for p in range(2)]
        if (i, "q_neurons") in data and (i, "k_neurons") in data:
            n_qh = qk_cfg["num_query_heads"] if qk_cfg else 24
            n_kvh = qk_cfg["num_key_value_heads"] if qk_cfg else 8
            m_head = qk_cfg["neurons_per_head"] if qk_cfg else 256
            q_sum = summarize_qk_activations(
                [np.array(x.astype(mx.float32)) for x in data[i, "q_neurons"]], n_qh, m_head
            )
            k_sum = summarize_qk_activations(
                [np.array(x.astype(mx.float32)) for x in data[i, "k_neurons"]], n_kvh, m_head
            )
            for j, row in enumerate(rows):
                row["layers"][str(i)]["qk_neurons"] = dict(
                    q=dict(visits=q_sum["visits"][j],
                           pairs={k: v[j] for k, v in q_sum["pairs"].items()}),
                    k=dict(visits=k_sum["visits"][j],
                           pairs={k: v[j] for k, v in k_sum["pairs"].items()}),
                )
    check_coverage(rows, ids, start, core)
    return rows


def check_schedule(model, execution):
    text = model.model.language_model
    if [id(x) for x in text.layer_visits] != [id(text.layers[i]) for i in execution]:
        raise ValueError("Unexpected Inkling runtime schedule")


def replay(path, ids, report):
    mx.set_cache_limit(512 * 1024**2)
    model = load(path)
    check_schedule(model, report["execution"])
    cache = model.make_cache()
    rows = []
    qk_cfg = report.get("qk_neurons")
    with observe(model, report["core"]) as data:
        for start in range(0, len(ids), 64):
            chunk = ids[start:start+64]
            logits = model(mx.array([chunk]), cache=cache)[0,-1]
            mx.eval(logits, [v for values in data.values() for v in values])
            if not mx.isfinite(logits).all().item():
                raise FloatingPointError("Nonfinite Inkling logits")
            rows.extend(summarize(data, report["core"], chunk, start, qk_cfg=qk_cfg))
            data.clear()
    return dict(tokens=rows, next_token=mx.argmax(logits).item(), mlx=mx.__version__,
                peak_gib=mx.get_peak_memory()/2**30)
