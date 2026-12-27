# scry

**Zero-data 3D tensor-geometry weight scanner and circuit diagnostics for language models.** Inspect Hugging Face safetensors checkpoints on pure CPU before running a single forward pass.

[![Release](https://img.shields.io/badge/Release-v0.3.0-10b981.svg)](pyproject.toml)
[![CI](https://github.com/rogueweights/scry/actions/workflows/ci.yml/badge.svg)](https://github.com/rogueweights/scry/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643571.svg)](https://doi.org/10.5281/zenodo.25643571)

---

## Capabilities

- **3D Kempf–Ness & gauge-invariant OV/QK scans (`scry`):** Mode-2 rotation ratios (`O_M2`, `Q_M2`), compact `OV`/`QK` and `unit_OV` composites (`GL(d_h)` and `O(D)` invariant), static retention-cliff head teams, push–pull spectrum signs, and zero-data streaming KV masks.
- **Cross-layer routing & subspace tracking (`scry-track`, `scry-routing`, `scry --circuit`):** Residual write-subspace pullbacks, bounded multi-hop candidate circuits (`scry.circuit.v1`), and two-pass streaming hybrid linear/full-attention routing graphs.
- **Depth reuse, conjugacy & functional equivalence (`--reuse-only`, `--conjugacy`, `--functional`):** Lag-zero QK/OV depth similarity, basis-free $O(r)$ conjugacy alignment, and paired operator probes.
- **Checkpoint diffs, LoRA diffs & activation conditioning (`--checkpoints`, `scry.lora_diff`, `scry.act_condition`):** Weight-space timelines (`scry.checkpoints.v1`) with offline HTML heatmaps, virtual-LoRA diffs, and prose-manifold conditioning (see [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md)).
- **Hybrid, looped & multi-bus checkpoints (`scry-hybrid`, `--loop`, `--bus-equivariance`):** Gated DeltaNet, sparse indexers, pure-CPU Resolvent Holomorphy & Canonical Loop Height audits on `LoomVResLoopPlus` (`Loom-Core-150M-v1` FP32 & `GeoQ4`), and multi-bus $C_4/S_4$ irrep auto-tagging (see [docs/LOOPS.md](docs/LOOPS.md)).
- **Modern routing & custom layouts (`--fold-attn-norms`, auto-detected in `scry`):** Safetensors header layout auto-discovery, attention pre/post/QK norm folding, Value-Residual (`v_lambda` / `V0 → O_L`) copy/suppression scanning, head-wise attention gates (`g_proj`), and Block AttnRes query geometry.

---

## Install

```bash
# Pure-CPU scanner and unit tests (Linux / macOS / Windows)
pip install -e .

# Optional extras: tokenizer labeling ([hf]), Apple Silicon visit replay ([mlx]), or dev tools ([dev])
pip install -e ".[hf]"
pip install -e ".[mlx]"
```

---

## CLI Entrypoints & Quickstart

| Command | Purpose |
|---|---|
| `scry` | Core 3D weight scan, KV masks, `--compare --unit-composites`, `--fold-attn-norms`, `--circuit`, `--checkpoints`, `--loop`, `--reuse-only --conjugacy` |
| `scry-track` | Static multi-hop residual subspace tracking from `--heads`, `--scan`, or `--basis` |
| `scry-hybrid` | Zero-data 3D hybrid geometry scan (Gated DeltaNet + Full Attention) |
| `scry-routing` | Two-pass streaming cross-layer routing graph across hybrid architectures |

```bash
# Run the full pure-CPU unit & hygiene test suite
python -m unittest discover -s tests -v

# Check installed version
scry --version

# Static CPU scan of a local Hugging Face safetensors snapshot (gauge-invariant composites + norm folding)
scry --model-dir /path/to/hf/snapshot \
  --budget 0.35 --policy unit_ov_qk --unit-composites --fold-attn-norms \
  --require-converged --out /tmp/model_scry.json

# Track downstream residual reads/writes seeded from a saved scan
scry-track --model-dir /path/to/hf/snapshot \
  --layer 12 --scan /tmp/model_scry.json --out /tmp/trace.json
```

---

## Operating Limits

Default static scans inspect weights only and omit activations, dynamic gating, runtime normalization, positional attention patterns, and residual mixing. Raw `O_M2`/`Q_M2` scores are sensitive to function-preserving $GL(d_h)$ rescalings (use `--compare --unit-composites` for gauge-invariant composites), and static candidates are hypotheses that require matched causal interventions to validate.

---

## Ecosystem

- **Companion Paper:** [Reading Circuits from Static Weights](https://github.com/rogueweights/reading-circuits-from-static-weights) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643571.svg)](https://doi.org/10.5281/zenodo.25643571)
- **Modular Runtime & Cartridges:** [rogueweights/loom](https://github.com/rogueweights/loom)
- **Showcase & Weights:** [rogueweights.com](https://rogueweights.com) · [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights) · [ROGUEWEIGHTS@tutamail.com](mailto:ROGUEWEIGHTS@tutamail.com)
