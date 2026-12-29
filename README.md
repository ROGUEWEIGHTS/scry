# scry

**Universal zero-data 3D tensor-geometry mechanistic interpretability scanner for `.safetensors` neural networks — LLMs, VLMs, diffusion transformers, and protein/DNA models on your CPU in seconds.**

`scry` reads raw floating-point `.safetensors` weights (locally or via zero-download HTTP-206 range requests) using gauge-invariant 3D tensor geometry and spectral diagnostics to expose internal circuits, attention symmetry, multimodal vision buses, MTP heads, post-training forensics, LoRA interference, looped-core dynamics, and multi-bus symmetries — zero GPU, zero prompts, zero data.

> **Pointing an AI agent at this repo?** Have it read **[llms.txt](llms.txt)** for a token-efficient technical brief and copy-paste CLI recipes.

[![Release](https://img.shields.io/badge/Release-v0.5.0-10b981.svg)](pyproject.toml)
[![CI](https://github.com/rogueweights/scry/actions/workflows/ci.yml/badge.svg)](https://github.com/rogueweights/scry/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Paper 1](https://img.shields.io/badge/Paper%201-10.5281%2Fzenodo.25643571-0ea5e9.svg)](https://doi.org/10.5281/zenodo.25643571)
[![Paper 2](https://img.shields.io/badge/Paper%202-10.5281%2Fzenodo.25676413-f97316.svg)](https://doi.org/10.5281/zenodo.25676413)

---

## Why `scry`? (At a Glance)

| What you want to know | What `scry` gives you — on CPU, with 0 prompts | Verified result |
|---|---|---|
| **Which attention heads & layers actually drive circuits?** | Gauge-invariant 3D `unit_OV`/`QK` composites (`GL(d_h) × O(D)` invariant to `10⁻¹³`), multi-hop `scry-track` circuits, and quiver path invariants | Blindly isolates retrieval, arithmetic, and push–pull circuit candidates from static weights |
| **How far can I compress KV cache without breaking retrieval?** | Static retention-cliff head teams & zero-data streaming KV masks (`--policy unit_ov_qk`) | **4.56× smaller 128K KV cache at +30.6% speed** on Qwen4 (`K2/V4+Idx8`) |
| **Is a looped / recurrent core operator contractive?** | Pure-CPU `--loop` linearized core-operator resolvent holomorphy (`ρ < 1`), Euler log-det spectrum, canonical loop height, Cartan–Dieudonné Householder manifold erank, and `V0` Split-RAM ratio | Audits FP32 & `GeoQ4` `LoomVResLoopV12` (`350M-v1.2`), `LoomVResLoopPlus` (`150M-v1`), `GLM5.4`, and `Inkling` cores statically on CPU |
| **How does a multi-bus (`mHC` / hyper-connection) model mix its residual streams?** | `--bus-equivariance` $\mathbb{Z}_B / S_B$ irrep decomposition, Schur & subspace-split defect reporting, and channel-role heuristics | Separates $\mathbb{Z}_4$-equivariant rotating `mHC` from Schur $S_B$-symmetric and asymmetric split-bus architectures across Qwen4, GLM-5.3, and DeepSeek-V4.1 |
| **What changed across training checkpoints or a LoRA fine-tune?** | Weight-space timeline diffs (`--checkpoints`, `scry-watch`), HTTP-206 forensics (`scry-audit`), and exact $O(r^2 d)$ LoRA Regulator & conflict-free merges (`scry-lora`) | Separates SFT, GRPO/RLVR, merged LoRA, and rank-1 abliteration; proves base lineage modulo $O(D)\times GL(d_h)\times P$ |
| **Does `scry` work beyond LLMs (VLMs, DiT, Protein/DNA)?** | Zero-image multimodal bus tracing (`scry.vision_bus`), MTP head geometry (`scry.mtp_mri`), and $Q^T K$ symmetry / `OV` trace (`scry.dit_bio_mri`) | Maps VLM visual cortices & MoE visual experts with 0 images; blindly identifies 3D protein-folding contact heads (`AUROC 0.854`) from static weights |

---

## How `scry` Compares to Standard Interpretability Tools

| Approach | Needs GPU? | Needs Dataset / Prompts? | Invariant to Weight Rescaling? | Typical Runtime | Best Use |
|---|:---:|:---:|:---:|---|---|
| **Activation Patching** | Yes | Yes (crafted pairs) | N/A | Minutes–hours | Causal proof on specific tasks |
| **Sparse Autoencoders (SAEs)** | Yes (heavy) | Yes (millions of tokens) | No | Hours–days | Feature dictionary discovery |
| **Linear Probing** | Yes | Yes (labeled sets) | No | Minutes | Testing representation presence |
| **`scry` (Static 3D Geometry)** | **No (CPU)** | **No (0 prompts)** | **Yes (`GL × O(D)`)** | **Seconds** | **Instant circuit triage, KV masks, loop/bus/checkpoint audits** |

*Honest scope:* `scry` produces fast, gauge-invariant **structural candidates** directly from weights. Use it to map a model in seconds before spending GPU hours on causal interventions — not as a substitute for causal proof.

---

## 30-Second Quickstart

```bash
# Pure-CPU install (Linux / macOS / Windows) — numpy, scipy, safetensors only
git clone https://github.com/rogueweights/scry.git && cd scry
pip install -e .
python -m unittest discover -s tests -v   # pure-CPU suite (178 CPU tests + 1 optional MLX parity test)

# Optional extras: Hugging Face tokenizers ([hf], needed for lm_head token readout in scry-hybrid/scry-routing) or Apple Silicon replay ([mlx])
pip install -e ".[hf]"
```

```bash
# 1. Scan any Hugging Face safetensors snapshot on CPU (gauge-invariant composites + KV mask)
scry --model-dir /path/to/hf/snapshot \
  --budget 0.35 --policy unit_ov_qk --unit-composites --fold-attn-norms \
  --require-converged --out /tmp/model_scry.json

# 2. Trace multi-hop residual read/write circuits seeded from a saved scan
scry-track --model-dir /path/to/hf/snapshot \
  --layer 12 --scan /tmp/model_scry.json --out /tmp/trace.json

# 3. Audit a looped checkpoint (static linearized holomorphy, Euler log-det, canonical loop height)
scry --model-dir /path/to/looped/ckpt --loop --out /tmp/loop_audit.json

# 4. Auto-tag multi-bus mHC / Hyper-Connection streams (Qwen4, GLM-5.3, DeepSeek-V4.1)
scry --model-dir /path/to/mhc/snapshot --bus-equivariance --out /tmp/bus_audit.json
```

---

## CLI Entrypoints & Docs

| Command | What it does |
|---|---|
| `scry` | Core 3D weight scan, KV masks, `--unit-composites`, `--fold-attn-norms`, `--circuit`, `--checkpoints`, `--loop`, `--bus-equivariance`, `--reuse-only --conjugacy` |
| `scry-track` | Multi-hop residual subspace tracking from `--heads`, `--scan`, or `--basis` |
| `scry-hybrid` | Zero-data 3D hybrid geometry scan (Gated DeltaNet + Full Attention) |
| `scry-routing` | Two-pass streaming cross-layer routing graph across hybrid architectures |
| `scry-audit` | Zero-download HTTP-206 post-training anatomy (`diff`) and gauge-invariant model lineage (`lineage`) |
| `scry-lora` | Exact $O(r^2 d)$ LoRA interference Regulator, commutator, and conflict-free merge (`gram_schmidt` / `subspace_prune`) |
| `scry-watch` | Pure-CPU longitudinal training-time geometry MRI (`--once` / `--watch-run`, zero GPU) |

- **For AI Agents:** [llms.txt](llms.txt)
- **Deep Guides:** [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md) (checkpoint timelines & LoRA diffs) · [docs/LOOPS.md](docs/LOOPS.md) (looped & recurrent cores) · [CHANGELOG.md](CHANGELOG.md)
- **Operating Limits:** Default scans inspect static weights only (omitting activations, dynamic gating, runtime norms, and positional attention). Raw `O_M2`/`Q_M2` are rescaling-sensitive; always pass `--unit-composites` for gauge-invariant scores and validate candidates causally.
- **License:** Apache-2.0 ([LICENSE](LICENSE) · [NOTICE](NOTICE))

---

## Ecosystem

- **Modular Runtime & Knowledge Cartridges:** [github.com/rogueweights/loom](https://github.com/rogueweights/loom)
- **Paper #1:** [Reading Circuits from Static Weights](https://doi.org/10.5281/zenodo.25643571)
- **Paper #2:** [The Hidden Operating System Inside Large Language Models](https://doi.org/10.5281/zenodo.25676413)
- **Weights & Showcase:** [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights) · [rogueweights.com](https://rogueweights.com)
