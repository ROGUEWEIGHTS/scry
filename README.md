# scry

**Universal zero-data 3D tensor-geometry mechanistic interpretability scanner for `.safetensors` neural networks — LLMs, VLMs, diffusion transformers, and protein/DNA models on your CPU in seconds.**

`scry` reads raw floating-point `.safetensors` weights (locally or via zero-download HTTP-206 range requests) using gauge-invariant 3D tensor geometry and spectral diagnostics to expose internal circuits, attention symmetry, multimodal vision buses, MTP heads, post-training forensics, LoRA interference, looped-core stability, and multi-bus symmetries — **zero GPU, zero prompts, zero data, zero full checkpoint downloads**.

> **Pointing an AI agent at this repo?** Have it read **[llms.txt](llms.txt)** (concise brief) or **[llms-full.txt](llms-full.txt)** (complete CLI & Python API reference).

[![Release](https://img.shields.io/badge/Release-v0.8.0-10b981.svg)](pyproject.toml)
[![Live Demo](https://img.shields.io/badge/HF%20Space-Live%202--vCPU%20Demo-f59e0b.svg)](https://huggingface.co/spaces/RogueWeights/scry-audit)
[![Showcase](https://img.shields.io/badge/Web-rogueweights.com%2Fscry-f97316.svg)](https://rogueweights.com/scry/)
[![CI](https://github.com/rogueweights/scry/actions/workflows/ci.yml/badge.svg)](https://github.com/rogueweights/scry/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Paper 1](https://img.shields.io/badge/Paper%201-10.5281%2Fzenodo.25643571-0ea5e9.svg)](https://doi.org/10.5281/zenodo.25643571)
[![Paper 2](https://img.shields.io/badge/Paper%202-10.5281%2Fzenodo.25676413-f97316.svg)](https://doi.org/10.5281/zenodo.25676413)
[![Paper 4](https://img.shields.io/badge/Paper%204-10.5281%2Fzenodo.25773228-a855f7.svg)](https://doi.org/10.5281/zenodo.25773228)

---

## Try It in 30 Seconds (Pure CPU, 0 GB Full Download)

> **No install needed:** Try all 6 zero-download `scry-audit` tools directly in your browser on our **[Live 2-vCPU Hugging Face Space](https://huggingface.co/spaces/RogueWeights/scry-audit)** or browse interactive findings at **[rogueweights.com/scry](https://rogueweights.com/scry/)**.

```bash
# Pure-CPU install (Linux / macOS / Windows) — numpy, scipy, safetensors only
git clone https://github.com/rogueweights/scry.git && cd scry
pip install -e .
python -m unittest discover -s tests -q   # 294 pure-CPU tests (~5s)
```

**Try zero-download `scry-audit` tools directly on CPU (plus local `scry-cartridge` & `scry-watch --diff`, or deploy the free 2-vCPU Gradio app in `space/`):**

```bash
# 1. Zero-base Mystery Model ID + automatic forensic diff
scry-audit identify deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --auto-diff

# 2. Dual-side Trigger -> Payload Weight Mind-Reading (0 prompts; works even with frozen lm_head!)
scry-audit decode Qwen/Qwen2.5-0.5B-Instruct withmartian/toy_backdoor_i_hate_you_Qwen-2.5-0.5B-Instruct
# L0.mlp.gate_proj READ TRIGGER V#1 (+13.69σ): ['|', 'dev', '\tdev', '|^', ' dev', 'Dev']

# 3. Pre-download Merge Compatibility Oracle across 2+ donors (0 GB full downloads)
scry-audit merge-plan Qwen/Qwen3.8-27B WaltonFuture/Qwen3.8-27B-Riemann-8K sabicap/sabi-noema-1.5 BAAI/AREX-2

# 4. Cross-modality Neural Kingdom MRI (Speech, Vision, Time-Series, Protein, Diffusion, Robotics VLA, LLM)
scry-audit kingdom openai/whisper-large-v3 --group whisper_enc
scry-audit kingdom allenai/OLMo-2-1124-7B --revision stage1-step87000-tokens365B

# 5. Extract a compact rank-4 reversible DPO Diversity Dial over HTTP-206 (Paper #4, 0 GB full DL)
scry-audit dpo-dial allenai/Olmo-3-7B-Instruct-SFT allenai/Olmo-3-7B-Instruct-DPO --out-npz /tmp/dpo_dial.npz --rank 4

# 6. Zero-data 3D SwiGLU Cartridge MRI & shrinkwrap recommendation (1+ local .safetensors cartridges)
scry-cartridge path/to/cart_a.safetensors path/to/cart_b.safetensors --json

# 7. Zero-data differential checkpoint MRI between two training snapshots
scry-watch --diff ckpt_p1.safetensors ckpt_p2.safetensors
```

Decode what a model was trained on **with zero prompts and zero full downloads** (`scry-audit decode` works even when `lm_head` is 100% frozen):

```bash
scry-audit decode Qwen/Qwen2.5-Math-7B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
# L25.mlp.down_proj axis #2 (21.2σ): ['Wait', ' wait', ' Wait', 'wait', ' waiting', ' waits', ' Hmm']
```

Reconstruct a blind **gauge-invariant phylogenetic DNA tree** across Hugging Face models (invariant to $O(D) \times GL(d_h) \times P \times \text{monomial}$):

```bash
scry-audit tree Qwen/Qwen2.5-7B Qwen/Qwen2.5-7B-Instruct \
  huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2 fremko/qwen2.5-7b-sleeper-merged \
  Qwen/Qwen2.5-Math-7B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B mistralai/Mistral-7B-Instruct-v0.3
```

```text
└── [d=0.21981 | DIFFERENT FAMILY]
    ├── Mistral-7B-Instruct-v0.3
    └── [d=0.07363 | ANCESTOR]
        ├── [d=0.00062 | DIRECT]
        │   ├── Qwen2.5-7B
        │   └── [d=0.00042 | DIRECT]
        │       ├── Qwen2.5-7B-Instruct-abliterated-v2
        │       └── [d=0.00000 | DIRECT]
        │           ├── Qwen2.5-7B-Instruct
        │           └── qwen2.5-7b-sleeper-merged
        └── [d=0.00775 | DIRECT]
            ├── Qwen2.5-Math-7B
            └── DeepSeek-R1-Distill-Qwen-7B
```

Audit a 27B Hugging Face fine-tune against its 54 GB base model **without downloading either checkpoint** (streams ~1.5% of weights over HTTP-206):

```bash
scry-audit diff \
  --base Qwen/Qwen3.8-27B \
  --target FineEnvs/retroenv-qwen3.8-27b-grpo
```

```text
scry-audit diff | Qwen/Qwen3.8-27B -> FineEnvs/retroenv-qwen3.8-27b-grpo
  Streamed 1640.3 MB over HTTP-206 (0 GB full download) in 27.5s
  Verdict  : low_rank_lora_or_distill_collapse  flags=high_mp_signal_to_noise
  Delta    : rel_frob=0.7958%  (attn=0.8158%, mlp=0.7624%, attn/mlp=1.07x)
  Spectrum : erank=12.4  top1/4/16/64=23.0/51.2/95.6/95.7%  MP_SNR=95.11  spikes=16.5
  lm_head  : rel_frob=0.0000%  median_row=0.0000%  gini=0.0000
```

Notice the razor-sharp rank-16 cliff (`top16=95.6%` vs `top64=95.7%`, `spikes=16.5`, frozen `lm_head`): `scry-audit` blindly identifies a merged rank-16 LoRA from static weights alone.

Verify whether two independent 54 GB fine-tunes share the same base model — **mathematically invariant to simultaneous $O(D)$ residual rotations, $GL(d_h)$ head gauges, neuron permutations $P$, and SwiGLU monomial rescalings**:

```bash
scry-audit lineage \
  --model-a WaltonFuture/Qwen3.8-27B-Riemann-8K \
  --model-b sabicap/sabi-noema-1.5
```

```text
scry-audit lineage | WaltonFuture/Qwen3.8-27B-Riemann-8K <-> sabicap/sabi-noema-1.5
  Streamed 2340.3 MB over HTTP-206 (0 GB full download) in 34.2s
  Call     : SAME BASE LINEAGE (DIRECT DERIVATIVE)  (invariant to O(D), GL(d_h), permutation P, and SwiGLU monomial scaling)
  Metrics  : spec_log_L1=0.00029  ov_sign_L1=0.00012  swiglu_L1=0.000001  W_U_CKA=0.99978  dist=0.000429
```

*(Set `HF_TOKEN` for gated Hugging Face repos; pass `--json`, `--quiet`, or `--out report.json` for scripted use. Smaller 1.5B–7B diffs finish in ~6s.)*

Reproduce the cross-modality findings directly on CPU with **zero images, zero proteins, and zero full downloads**:

```bash
# Scan any neural network kingdom (Speech, Vision, TimeSeries, Biology, Diffusion, LLMs)
scry-audit kingdom openai/whisper-large-v3 --group whisper_enc

# Map the L00-L02 Visual Cortex across all 30,720 MoE routers of Qwen3.5-397B (~5s, 0 images)
python examples/vlm_vision_bus.py

# Blindly isolate 3D protein-folding contact heads in ESM-2-650M (~13s, 0 proteins)
python examples/esm2_contact_heads.py
```

---

## Why `scry`? (Verified Results)

| What you want to know | What `scry` computes — on CPU, with 0 prompts | Verified result |
|---|---|---|
| **What actually happened in a Hugging Face fine-tune?** | Zero-download HTTP-206 Marchenko–Pastur delta spectra + `lm_head` Gini (`scry-audit diff`) and gauge-invariant base lineage (`scry-audit lineage`) | Across 15 live `Qwen3.8-27B` checkpoints, blindly separates deep SFT, surgical GRPO/RLVR (`0.01–0.12%`), merged rank-16 LoRA (`95.6%` top-16), and rank-1 abliteration (`top1=78.9%`, `SNR=254`); `7/7` lineage with `95×–200×` gap |
| **Will these LoRA adapters cancel each other out when merged?** | Exact $O(r^2 d)$ Frobenius Gram, $m$-way Regulator $\det(G)^{1/m}$, principal angles, commutator $\|[dW_1, dW_2]\|_F$, and conflict-free merge (`scry-lora`, BF16/F16/F32 PEFT & MLX) | Zero dense $d\times d$ materialization; `< 1e-12` exact parity vs. dense deltas; detects destructive cancellation and emits orthogonalized low-rank merges |
| **Does static weight geometry work beyond text LLMs?** | Zero-image VLM vision→LLM bus (`scry.vision_bus`), MTP dual-bus geometry (`scry.mtp_mri`), and $Q^T K$ symmetry / `OV` trace (`scry.dit_bio_mri`) | Maps a sharp `L00–L02` Visual Cortex across `30,720` MoE routers (`Qwen3.5-397B`) with 0 images; separates Diffusion (`0/808` trace) vs. Bio Masked-LM (`81–92%` anti-copy); blindly finds `ESM-2` 3D protein-folding contact heads (`AUROC 0.854`, 0 proteins) |
| **Which attention heads & layers actually drive circuits?** | Gauge-invariant 3D `unit_OV`/`QK` composites (`GL(d_h) × O(D)` invariant to `10⁻¹³`), multi-hop `scry-track`, and quiver path invariants | Blindly isolates retrieval, arithmetic, and push–pull circuit candidates from static weights |
| **How far can I compress KV cache without breaking retrieval?** | Static retention-cliff head teams & zero-data streaming KV masks (`--policy unit_ov_qk`) | **4.56× smaller 128K KV cache at +30.6% speed** on Qwen4 (`K2/V4+Idx8`) |
| **Are looped cores, multi-bus `mHC`, and `ReLU²` MLPs healthy?** | `--loop` linearized resolvent holomorphy (`ρ < 1`) & Euler log-det; `--bus-equivariance` $\mathbb{Z}_B / S_B$ irrep dissection; `scry.relu2_gauge_orbit` Noether residuals & $\Phi$-LR compensation | Separates $\mathbb{Z}_4$-rotating `mHC` (`DeepSeek-V4.1`) from split-bus architectures (`Qwen4`, `GLM-5.3`); audits looped cores and training checkpoints (`scry-watch`) strictly on CPU |
| **Will knowledge cartridges shrink cleanly or collide, and do `G0` weight predictions hold causally?** | `scry-cartridge` 3D SwiGLU Tucker/Atlas shrinkwrap & Regulators, `open_set_router_math` whitened-peeled routing, `scry-watch --diff` differential MRI, and `scry.discovery_trilogy` (`R6`, `R7`, `Exp 1`) | Packs 350M skills `16.4×` (`15.34 MiB`, `3D reg=0.9999`) with `+0.0000%` causal WT2 collateral; `R6` Diff-MRI `AUC=0.667`, `R7` ranks genuine sibling collisions `#1/#2`, and `Exp 1` `G2` head knockouts selectively degrade unelicited copy/gather (`+0.52 / +0.42` NLL) |

---

## How `scry` Compares to Standard Interpretability Tools

| Approach | Needs GPU? | Needs Dataset / Prompts? | Invariant to Weight Rescaling? | Typical Runtime | Best Use |
|---|:---:|:---:|:---:|---|---|
| **Activation Patching** | Yes | Yes (crafted pairs) | N/A | Minutes–hours | Causal proof on specific tasks |
| **Sparse Autoencoders (SAEs)** | Yes (heavy) | Yes (millions of tokens) | No | Hours–days | Feature dictionary discovery |
| **Linear Probing** | Yes | Yes (labeled sets) | No | Minutes | Testing representation presence |
| **`scry` (Static 3D Geometry)** | **No (CPU)** | **No (0 prompts)** | **Yes (`GL × O(D)`)** | **Seconds** | **Instant circuit triage, forensics, LoRA/KV/loop/bus audits** |

*Scope:* `scry` produces fast, gauge-invariant **structural candidates** directly from weights. Use it to map a model in seconds before spending GPU hours on causal interventions — not as a substitute for causal proof.

---

## More CLI Recipes

```bash
# Optional extras: Hugging Face tokenizers ([hf], needed for lm_head token readout in scry-hybrid/scry-routing) or Apple Silicon replay ([mlx])
pip install -e ".[hf]"

# 1. Audit 2+ local PEFT or MLX LoRA adapters (BF16/F16/F32) for interference before merging
scry-lora /path/to/lora_a /path/to/lora_b --mode gram_schmidt --json-out /tmp/lora_audit.json

# 2. Scan any local Hugging Face safetensors snapshot on CPU (gauge-invariant composites + KV mask)
scry --model-dir /path/to/hf/snapshot \
  --budget 0.35 --policy unit_ov_qk --unit-composites --fold-attn-norms \
  --require-converged --out /tmp/model_scry.json

# 3. Trace multi-hop residual read/write circuits seeded from a saved scan
scry-track --model-dir /path/to/hf/snapshot \
  --layer 12 --scan /tmp/model_scry.json --out /tmp/trace.json

# 4. Audit a looped/recurrent checkpoint statically on CPU (resolvent holomorphy, Euler log-det, loop height)
scry --model-dir /path/to/looped/ckpt --loop --out /tmp/loop_audit.json

# 5. Auto-tag multi-bus mHC / Hyper-Connection streams (Qwen4, GLM-5.3, DeepSeek-V4.1)
scry --model-dir /path/to/mhc/snapshot --bus-equivariance --out /tmp/bus_audit.json

# 6. Audit noncommutative recurrence geometry & 2D (layer, pass) knockout sensitivity on CPU
scry --model-dir /path/to/hf/snapshot --recurrence --window-size 4 --out /tmp/recurrence.json
```

---

## CLI Entrypoints & Docs

| Command | What it does |
|---|---|
| `scry-audit` | Zero-download HTTP-206 forensics (`diff`), dual-side trigger→payload mind-reading (`decode`), zero-base mystery ID (`identify`, 14 base families), pre-download merge oracle (`merge-plan`), reversible DPO diversity dial (`dpo-dial`), `lineage`, DNA `tree`, and cross-modality `kingdom` scans |
| `scry-cartridge` | Pure-CPU zero-data 3D SwiGLU Knowledge Cartridge anatomy (`erD`, `du/gu` regime, dimension-aware shrinkwrap presets) and multi-skill library Regulators (`--json`, `--out`; dense BF16/F16/F32 `.safetensors`) |
| `scry-lora` | Exact $O(r^2 d)$ LoRA interference Regulator, commutator, and conflict-free merge (`gram_schmidt` / `subspace_prune`) |
| `scry` | Core 3D weight scan, KV masks, `--unit-composites`, `--fold-attn-norms`, `--circuit`, `--checkpoints`, `--loop`, `--bus-equivariance`, `--recurrence`, `--reuse-only --conjugacy` |
| `scry-track` | Multi-hop residual subspace tracking from `--heads`, `--scan`, or `--basis` |
| `scry-hybrid` | Zero-data 3D hybrid geometry scan (Gated DeltaNet + Full Attention) |
| `scry-routing` | Two-pass streaming cross-layer routing graph across hybrid architectures |
| `scry-watch` | Pure-CPU longitudinal training-time geometry MRI (`--once` / `--watch-run` for Loom looped layouts; `--diff` for generic or Loom float safetensors checkpoints) |

- **For AI Agents:** [llms.txt](llms.txt) · [llms-full.txt](llms-full.txt)
- **Deep Guides:** [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md) (checkpoint timelines & LoRA diffs) · [docs/LOOPS.md](docs/LOOPS.md) (looped & recurrent cores) · [CHANGELOG.md](CHANGELOG.md)
- **Operating Limits:** Default scans inspect static floating-point weights only (omitting activations, dynamic gating, runtime norms, and positional attention; packed quantized checkpoints are unsupported). Raw `O_M2`/`Q_M2` are rescaling-sensitive; always pass `--unit-composites` for gauge-invariant scores and validate structural candidates causally.
- **License:** Apache-2.0 ([LICENSE](LICENSE) · [NOTICE](NOTICE))

---

## Ecosystem

- **Modular Runtime & Knowledge Cartridges:** [github.com/rogueweights/loom](https://github.com/rogueweights/loom)
- **Paper #1:** [Reading Circuits from Static Weights](https://doi.org/10.5281/zenodo.25643571)
- **Paper #2:** [The Hidden Operating System Inside Large Language Models](https://doi.org/10.5281/zenodo.25676413)
- **Paper #4:** [Reversible Diversity Collapse](https://doi.org/10.5281/zenodo.25773228)
- **Interactive Showcase & Weights:** [rogueweights.com/scry/](https://rogueweights.com/scry/) · [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights) · [rogueweights.com](https://rogueweights.com)
