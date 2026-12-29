---
title: scry — Zero-Data Neural Network MRI & Forensics
emoji: 🔬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.12.0
python_version: "3.11"
app_file: app.py
pinned: false
license: apache-2.0
---

# `scry` — Zero-Data Neural Network MRI & Forensics

Runs 100% on a **free 2-vCPU Hugging Face Space** with **0 GPU** and **0 GB full model downloads** (streaming only probe tensors over HTTP-206):

- **Weight Mind-Reader (`decode`):** Project early `dW_gate V -> W_E` (triggers) and late `dW U -> W_U` (payloads) directly into vocabulary space — even when `lm_head` is 100% frozen.
- **Mystery Model ID (`identify`):** Gauge-invariant base-model identification (invariant to $O(D)$ rotation, $GL(d_h)$ head gauge, permutation $P$, and SwiGLU monomial scaling).
- **Backdoor / Abliteration Diff (`diff`):** Marchenko–Pastur spectral anatomy classifying SFT, GRPO, LoRA collapse, rank-1 abliterations, and trojans in ~12s.
- **Blind DNA Family Tree (`tree`):** Reconstruct exact evolutionary dendrograms across 2–8 checkpoints.
- **Pre-Download Merge Oracle (`merge-plan`):** Predict pairwise orthogonality, `lm_head` common-mode drift, and hidden rank-1 hazards before downloading weights.
- **Neural Kingdom Zoo (`kingdom`):** Map any Transformer (LLM, Vision, Speech, Time-Series, Protein, Diffusion, Robotics VLA) onto the Periodic Table of Neural Kingdoms.
