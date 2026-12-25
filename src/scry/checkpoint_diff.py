# Local corpus NPZ and X-ray HF adapters for streaming checkpoint comparisons.
import hashlib
import json
from pathlib import Path

import numpy as np

from .checkpoint_math import SIZE, measure, timeline
from .scan_layers import query_weights


def sources(specs):
    if len(specs) == 1 and specs[0].endswith(".jsonl"):
        path = Path(specs[0])
        rows = []
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if not record.get("sha256"):
                continue
            step = record["step"]
            if type(step) is not int or step < 0 or (rows and step <= rows[-1]["step"]):
                raise ValueError("Saved steps must strictly increase")
            acc = record["acc"]
            if not isinstance(acc, dict) or not acc or any(
                    type(x) not in (int, float) or not 0 <= x <= 1 for x in acc.values()):
                raise ValueError("Expected task accuracies in [0,1]")
            if rows and acc.keys() != rows[0]["accuracy"].keys():
                raise ValueError("Inconsistent task coverage")
            rows.append(dict(label=str(step), step=step, path=str(path.with_name(f"{step}.npz")),
                             sha256=record["sha256"], accuracy=acc))
    else:
        rows = []
        for spec in specs:
            label, _, path = spec.partition("=")
            if not label.strip() or not path:
                raise ValueError("Provide LABEL=PATH pairs or one trajectory.jsonl")
            rows.append(dict(label=label, path=path))
    if len(rows) < 2 or len({r["label"] for r in rows}) != len(rows):
        raise ValueError("Need at least two saved checkpoints with unique labels")
    return rows


def layout(config, meta, include_mlp):
    if meta:
        n = meta["num_layers"]
        info = dict(meta, format="hf", activation=config.get("hidden_act"),
                    text_type=config.get("model_type"), rope=config.get("rope_parameters"),
                    scaling=config.get("rope_scaling"), rotary=config.get("partial_rotary_factor"))
        widths = [config.get("intermediate_size")]*n
        if include_mlp and (info["activation"] not in ("silu", "swish") or
                            config.get("mlp_bias") or meta["model_type"] == "qwen4_moe"):
            raise ValueError("MLP comparison requires bias-free dense SwiGLU")
        crossed, maps = [], None
    else:
        n = config["n_layers"]
        if type(n) is not int or n <= 0:
            raise ValueError("Invalid layer count")
        info = dict(config, format="npz", full_attention_layers=list(range(n)))
        widths = config.get("d_ffs", [config.get("d_ff")]*n)
        crossed, maps = config.get("crossed_layers", []), config.get("v_maps")
        if any(i not in range(n) for i in crossed) or (crossed and maps is not None):
            raise ValueError("Invalid crossed layers")
    h, g = info["n_heads"], info["n_kv_heads"]
    if (any(type(x) is not int or x <= 0 for x in (h, g, info["d_model"], info["head_dim"]))
            or h % g or not info["full_attention_layers"]):
        raise ValueError("Invalid full attention layout")
    if include_mlp and (len(widths) != n or any(type(x) is not int or x <= 0 for x in widths)):
        raise ValueError("Invalid MLP widths")
    if maps is None:
        maps = [[i % g if layer in crossed else i//(h//g) for i in range(h)] for layer in range(n)]
    if len(maps) != n or any(len(row) != h or any(type(j) is not int or j not in range(g)
                                                 for j in row) for row in maps):
        raise ValueError("Invalid value group map")
    return dict(info, v_maps=maps, widths=widths)


def read_config(path, parse, include_mlp):
    if path.is_dir():
        cfg = json.loads((path/"config.json").read_text())
        return layout(cfg.get("text_config", cfg), parse(path), include_mlp)
    if path.suffix != ".npz":
        raise ValueError("Expected a local HF directory or corpus .npz checkpoint")
    with np.load(path, allow_pickle=False) as data:
        return layout(json.loads(data["config"].item()), None, include_mlp)


def sample(row, info, loaders, seed, include_mlp):
    path = Path(row["path"])
    if info["format"] == "hf":
        load, mlp = loaders(path, info)

        def attn(i):
            return (query_weights(load(i, "q_proj"), info), load(i, "k_proj"),
                    load(i, "v_proj"), load(i, "o_proj"))

        return measure(info, attn, mlp if include_mlp else None, seed)

    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if row.get("sha256", digest) != digest:
            raise ValueError(f"Checkpoint hash mismatch at {path}")
        row["sha256"] = digest
        file.seek(0)
        with np.load(file, allow_pickle=False) as data:
            def weights(i, names):
                arrays = tuple(data[f"layers.{i}.{name}.weight"] for name in names)
                if any(x.dtype.kind != "f" for x in arrays):
                    raise ValueError("Expected floating-point weights")
                return arrays

            def mlp(i):
                return weights(i, ("gate", "up", "down"))

            return measure(info, lambda i: weights(i, "qkvo"), mlp if include_mlp else None, seed)


def run(args, parse, loaders):
    rows = sources(args.checkpoints)
    if args.exp4_audits:
        from .checkpoint_audits import audit_report
        return audit_report(rows)
    info = None
    for row in rows:
        current = read_config(Path(row["path"]), parse, args.include_mlp)
        if info is not None and info != current:
            raise ValueError(f"Incompatible checkpoint layout at {row['label']}")
        info = current

    def samples():
        for row in rows:
            values, sketches = sample(row, info, loaders, args.seed, args.include_mlp)
            values.update({"Accuracy "+k: v for k, v in row.get("accuracy", {}).items()})
            yield values, sketches

    with np.errstate(invalid="raise", over="raise"):
        series = timeline(samples())
    return dict(schema="xray.checkpoints.v1", source="weights", layout=info, seed=args.seed, probes=SIZE,
                include_mlp=args.include_mlp, checkpoints=rows, series=series,
                scope="Static sketches in fixed coordinates. Only archived accuracies measure behavior.")
