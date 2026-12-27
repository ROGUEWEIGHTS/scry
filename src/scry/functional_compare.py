# Depends on: json, numpy, re, scry.functional_components, scry.functional_math.
# Provides: functional_compare module for scry.
import json
import re

import numpy as np

from .functional_components import Component, normalize
from .functional_math import compare_functions, head_products, weight_cosine


def selector(text, meta):
    match = re.fullmatch(r"(\d+):(mlp|block|heads?=(\d+(?:,\d+)*))", text)
    if not match:
        raise ValueError("Expected LAYER:mlp, LAYER:block or LAYER:heads=0,1")
    layer, kind, ids = match.groups()
    if int(layer) >= meta["num_layers"]:
        raise ValueError("Layer out of range")
    heads = tuple(map(int, ids.split(","))) if ids else ()
    if len(set(heads)) != len(heads) or any(i >= meta["n_heads"] for i in heads):
        raise ValueError("Expected distinct in-range heads")
    return int(layer), "heads" if heads else kind, tuple(sorted(heads))


class Checkpoint:
    def __init__(self, path, meta, loaders):
        cfg = json.loads((path / "config.json").read_text())
        self.path, self.meta = path, meta
        self.load, self.load_mlp, self.tensor = loaders
        self.theta = 10000. if meta["rope_theta"] is None else float(meta["rope_theta"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        if (cfg.get("model_type") != "llama" or "text_config" in cfg
                or cfg.get("hidden_act", "silu") != "silu"
                or any(cfg.get(k) for k in ("attention_bias", "mlp_bias", "rope_interleaved",
                                            "quantization_config", "sliding_window", "qk_norm"))
                or meta["custom_rope"] or meta["split_gated_q"] or meta["no_rope_layer_interval"]
                or meta["no_rope_layers"] is not None or meta["head_dim"] % 2
                or len(meta["full_attention_layers"]) != meta["num_layers"]
                or meta["n_heads"] % meta["n_kv_heads"]
                or not all(np.isfinite(x) and x > 0 for x in (self.eps, self.theta))):
            raise ValueError("Functional replay requires dense bias-free Llama with standard full RoPE")
        self.tied = cfg.get("tie_word_embeddings", False)
        self.limit = cfg.get("max_position_embeddings", 2048)

    def component(self, layer, kind, heads=()):
        m = self.meta
        d, width, n = m["head_dim"], m["d_model"], m["n_heads"]
        w = {}
        if kind in ("heads", "block"):
            ids = np.array(heads or tuple(range(n)))
            groups = ids // (n // m["n_kv_heads"])
            for key, proj, indices in (("q", "q_proj", ids), ("k", "k_proj", groups),
                                       ("v", "v_proj", groups), ("o", "o_proj", ids)):
                matrix = self.load(layer, proj)
                if key == "o":
                    matrix = matrix.T
                w[key] = matrix.reshape(-1, d, width)[indices]
        if kind in ("mlp", "block"):
            gate, up, down = self.load_mlp(layer)
            if gate.shape != up.shape or gate.T.shape != down.shape or gate.shape[1] != width:
                raise ValueError("Unexpected SwiGLU dimensions")
            w.update(gate=gate, up=up, down=down)
        if kind == "block":
            prefix = f"model.layers.{layer}."
            for key, name in (("input", "input_layernorm"), ("post", "post_attention_layernorm")):
                w[key] = self.tensor(self.path, prefix + name + ".weight")
                if w[key].shape != (width,):
                    raise ValueError("Unexpected RMSNorm dimensions")
        return Component(kind, w, self.theta, self.eps)

    def substitute(self, layer, target, donor, tokens):
        if not isinstance(tokens, list) or not 2 <= len(tokens) <= min(self.limit, 256):
            raise ValueError("Supply a JSON array of 2 to 256 token IDs within the context limit")
        embed = self.tensor(self.path, "model.embed_tokens.weight")
        if any(type(i) is not int or not 0 <= i < len(embed) for i in tokens):
            raise ValueError("Invalid token ID")
        x = embed[tokens[:-1]][None].astype(float)
        del embed
        for i in range(self.meta["num_layers"]):
            block = self.component(i, "block")
            if i == layer:
                alt = block.block_update(x, target, donor)
                x = x + np.concatenate((block(x), alt))
            else:
                x += block(x)
            del block
        x = normalize(x, self.tensor(self.path, "model.norm.weight"), self.eps)
        key = "model.embed_tokens.weight" if self.tied else "lm_head.weight"
        head = self.tensor(self.path, key)
        # Stream vocabulary tiles so the double-precision matmul stays bounded.
        scores = np.full(x.shape[:2], -np.inf)
        pred = np.zeros(x.shape[:2], dtype=int)
        for start in range(0, len(head), 4096):
            logits = x @ head[start:start+4096].T
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite replay logits")
            best = logits.max(axis=-1)
            pred = np.where(best > scores, start + logits.argmax(axis=-1), pred)
            scores = np.maximum(best, scores)
        return dict(token_ids=tokens, positions=len(tokens)-1,
                    baseline_accuracy=float(np.mean(pred[0] == tokens[1:])),
                    substitution_accuracy=float(np.mean(pred[1] == tokens[1:])),
                    prediction_agreement=float(np.mean(pred[0] == pred[1])))


def run_pair(model, donor, pair, seed, token_file=None):
    width = model.meta["d_model"]
    if width != donor.meta["d_model"]:
        raise ValueError("Both components need the same residual width")
    left, right = selector(pair[0], model.meta), selector(pair[1], donor.meta)
    a, b = model.component(*left), donor.component(*right)
    metrics = compare_functions(a, b, width, seed, length=min(4, model.limit, donor.limit))
    metrics["weight_cosine"] = weight_cosine(a.weights, b.weights)
    metrics["lag_zero"] = head_products(a.weights, b.weights)
    substitution = None
    if token_file is not None:
        tokens = json.loads(token_file.read_text())
        if isinstance(tokens, list) and len(tokens)-1 > donor.limit:
            raise ValueError("Replay exceeds donor context")
        substitution = model.substitute(left[0], a, b, tokens)
    return dict(model_dir=str(model.path.resolve()), donor_model_dir=str(donor.path.resolve()),
                target=pair[0], donor=pair[1], residual_width=width,
                method="Last-token residual updates and directional derivatives on Gaussian contexts",
                alignment="Orthogonal donor output map fitted on separate derivatives",
                metrics=metrics, substitution=substitution)
