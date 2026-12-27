# Depends on: dataclasses, functools, numpy.
# Provides: functional_components module for scry.
from dataclasses import dataclass
from functools import cached_property

import numpy as np


def normalize(x, scale, eps):
    return x * scale / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)


def _rotate(x, theta):
    d = x.shape[-1]
    phase = np.outer(np.arange(x.shape[-2]), theta ** (-np.arange(0, d, 2)/d))
    a, b = np.split(x, 2, axis=-1)
    c, s = np.cos(phase), np.sin(phase)
    return np.concatenate((a*c - b*s, b*c + a*s), axis=-1)


def attention(x, w, theta, output_norm=None):
    # Selected K/V rows are already mapped to query heads, including GQA.
    q, k, v = (x[:, None] @ w[key].swapaxes(-1, -2) for key in ("q", "k", "v"))
    logits = _rotate(q, theta) @ _rotate(k, theta).swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    rows, cols = np.triu_indices(x.shape[1], 1)
    logits[..., rows, cols] = -np.inf
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    result = ((p @ v) @ w["o"]).sum(axis=1)
    if output_norm is None:
        return result
    # Bound the sum before cancellation within O, across tokens and across heads.
    magnitude = p @ np.linalg.norm(v, axis=-1, keepdims=True)
    return result, (magnitude[..., 0] * output_norm[:, None]).sum(axis=1)


def mlp(x, w, down_norm=None):
    gate = x @ w["gate"].T
    silu = gate * np.exp(-np.logaddexp(0, -gate))
    hidden = silu * (x @ w["up"].T)
    result = hidden @ w["down"].T
    if down_norm is None:
        return result
    return result, np.linalg.norm(hidden, axis=-1) * down_norm


@dataclass
class Component:
    kind: str
    weights: dict
    theta: float
    eps: float

    @cached_property
    def projection_norms(self):
        w = self.weights
        return (np.linalg.norm(w["o"], axis=(1, 2)) if "o" in w else None,
                np.linalg.norm(w["down"]) if "down" in w else None)

    def probe(self, x):
        """Also return a per-token magnitude bound for numerical abstention."""
        o, down = self.projection_norms
        w = self.weights
        if self.kind == "heads":
            return attention(x, w, self.theta, o)
        if self.kind == "mlp":
            return mlp(x, w, down)
        att, a = attention(normalize(x, w["input"], self.eps), w, self.theta, o)
        ff, b = mlp(normalize(x + att, w["post"], self.eps), w, down)
        return att + ff, a + b

    def __call__(self, x):
        if self.kind == "heads":
            return attention(x, self.weights, self.theta)
        if self.kind == "mlp":
            return mlp(x, self.weights)
        return self.block_update(x)

    def block_update(self, x, target=None, donor=None):
        """Replace one update at the recipient's native input, preserving the residual path."""
        if target and target.kind == "block":
            return donor(x)
        w = self.weights
        h = normalize(x, w["input"], self.eps)
        att = attention(h, w, self.theta)
        if target and target.kind == "heads":
            att = att + (donor(h) - target(h))
        h = normalize(x + att, w["post"], self.eps)
        ff = donor(h) if target and target.kind == "mlp" else mlp(h, w)
        return att + ff
