# scry

**RogueWeights** · [ROGUEWEIGHTS@tutamail.com](mailto:ROGUEWEIGHTS@tutamail.com)

Zero-data 3D tensor-geometry weight scanner and circuit diagnostics for language models. Inspect Hugging Face safetensors checkpoints on CPU before running a forward pass.

## Capabilities

- **3D Kempf–Ness & gauge-invariant OV/QK scans** (`scry`) — Mode-2 rotation ratios (`O_M2`, `Q_M2`), compact `OV`/`QK` and `unit_OV` composites, static retention-cliff teams, and zero-data streaming KV masks.
- **Cross-layer routing & subspace tracking** (`scry-track`, `scry-routing`, `scry --circuit`) — residual write-subspace pullbacks, multi-hop paths, and hybrid linear/full-attention routing.
- **Depth reuse, conjugacy & functional equivalence** (`--reuse-only`, `--conjugacy`, `--functional`) — lag-zero QK/OV depth similarity, compact $O(r)$ conjugacy, and paired operator probes.
- **Checkpoint diffs, LoRA diffs & activation conditioning** (`--checkpoints`, `scry.lora_diff`, `scry.act_condition`) — weight-space timelines, virtual-LoRA diffs, and prose-manifold conditioning.
- **Hybrid & looped checkpoints** (`scry-hybrid`, `--loop`) — Gated DeltaNet, sparse indexers, and looped-model static scans (see [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md) and [docs/LOOPS.md](docs/LOOPS.md)).
- **Modern routing & custom layouts** (`--fold-attn-norms`, auto-detected in `scry`) — safetensors header layout discovery, attention pre/post/QK norm folding, Value-Residual (`v_lambda` / `V0 → O_L`) copy/suppression scanning, head-wise attention gates (`g_proj`), and Block AttnRes query geometry.

## Install (editable)

```bash
pip install -e .
```

## Quickstart

```bash
# Run the full pure-CPU unit test suite
python -m unittest discover -s tests

# Static CPU scan of a local Hugging Face safetensors snapshot
scry --model-dir /path/to/hf/snapshot \
  --budget 0.35 --policy bidir_group --require-converged \
  --out /tmp/model_scry.json
```

## Operating Limits

All default static scans inspect weights only and omit activations, gating, normalization, positional attention patterns, and residual mixing. Raw `O_M2`/`Q_M2` scores are sensitive to function-preserving $GL(d_h)$ rescalings (use `--compare --unit-composites` for gauge-invariant composites), and static candidates are hypotheses that require matched causal interventions to validate.

## Ecosystem

- **Companion Paper:** [Reading Circuits from Static Weights](https://github.com/ROGUEWEIGHTS/reading-circuits-from-static-weights) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643571.svg)](https://doi.org/10.5281/zenodo.25643571)
- **Modular Runtime & Cartridges:** [ROGUEWEIGHTS/loom](https://github.com/ROGUEWEIGHTS/loom)
- **Showcase & Weights:** [rogueweights.com](https://rogueweights.com) · [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights)
