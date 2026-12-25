# NumPy reader for Experiment 4's saved geometry and paired ablations, without weights.
from pathlib import Path

import numpy as np

from .checkpoint_math import timeline


def valid_ids(ids):
    return (ids.dtype.kind in "iuf" and np.isfinite(ids).all() and
            np.all((ids >= 0) & (ids < 32) & (ids == np.floor(ids))))


def effects(data, labels):
    if labels.shape != (5, 32, 2) or not valid_ids(labels):
        raise ValueError("Invalid Exp4 labels")
    values = {}
    sketches = {}

    def accuracy(name):
        result = data[name]
        if (result.shape != (5, 32, 2, 2) or not valid_ids(result[..., 1])
                or not np.isfinite(result).all()):
            raise ValueError(f"Invalid Exp4 observations for {name}")
        hits = result[:, 12:, :, 1] == labels[:, 12:]
        return np.array([hits[:2].mean(), hits[2].mean(), hits[3:].mean()])

    base = accuracy("base")
    tasks = ("lookup", "arithmetic", "composition")
    for task, score in zip(tasks, base):
        values["Panel accuracy "+task] = float(score)
    for layer in range(4):
        scores = data[f"static_score{layer}"]
        if scores.shape != (384,) or not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError("Invalid neuron scores")
        sketches[f"L{layer} MLP neuron scores"] = scores.astype(float)
        arms = {"MLP": f"mlp_all{layer}", "attention": f"zero{layer}"}
        if layer < 3:
            alignment = float(data[f"align{layer}"].item())
            if not 0 <= alignment <= 32 + 1e-10:
                raise ValueError("Invalid Exp4 alignment")
            values[f"Alignment L{layer} O → L{layer+1} K"] = alignment
            arms.update({"wire swap": f"wire{layer}", "random swap": f"random{layer}"})
        arms.update({f"H{i}": f"zero{layer}.{i}" for i in range(8)})
        for component, arm in arms.items():
            for task, loss in zip(tasks, base-accuracy(arm)):
                values[f"L{layer} {component} loss · {task}"] = float(loss)
    return values, sketches


def audit_report(rows):
    rows = [r for r in rows if r["step"] != 0]
    if len(rows) < 2:
        raise ValueError("Need two or more audited steps after initialization")

    def samples():
        labels = None
        for row in rows:
            path = Path(row["path"]).with_name(f"audit-{row['step']}.npz")
            row["audit"] = str(path)
            with np.load(path, allow_pickle=False) as data:
                if data["sha256"].item() != row["sha256"]:
                    raise ValueError(f"Audit checkpoint hash mismatch at {path}")
                current = data["labels"]
                if current.shape != (5, 32, 2) or (labels is not None and not np.array_equal(current, labels)):
                    raise ValueError("Inconsistent Exp4 panel labels")
                labels = current
                values, sketches = effects(data, labels)
                values.update({"Accuracy "+k: v for k, v in row["accuracy"].items()})
                yield values, sketches

    return dict(schema="xray.checkpoints.v1", source="exp4_audits", checkpoints=rows,
                series=timeline(samples()), scope="Exp4 archived interventions · Loss is intact minus edited "
                "confirmation accuracy. Initialization has no audit and is omitted.")
