# Changelog

All notable changes to `scry` are documented in this file.

## [0.5.0] — 2026-12-28

### Added
- **Zero-Download HTTP-206 Forensics & Gauge-Invariant Lineage (`remote_fetch.py`, `forensics_math.py`, `forensics_cli.py`, `scry-audit`):** Streams individual `.safetensors` tensors over HTTP range requests on CPU to classify post-training regimes (SFT, GRPO/RLVR, merged LoRA, rank-1 abliteration, quant noise, verbatim copy) via Marchenko–Pastur spectral anatomy and verify base-model lineage modulo simultaneous $O(D)$ rotations, $GL(d_h)$ head gauges, neuron permutations $P$, and SwiGLU monomial scalings.
- **Exact $O(r^2 d)$ LoRA Merge Auditor (`lora_audit.py`, `scry-lora`):** Computes exact Frobenius inner products, $m$-way LoRA Regulator $\det(G)^{1/m}$, left/right principal angles, exact commutator norm $\|[dW_1, dW_2]\|_F$, and conflict-free low-rank merges (`gram_schmidt` and `subspace_prune`) directly on local PEFT and MLX `.safetensors` adapters without materializing dense $d \times d$ deltas.
- **Multi-Token Prediction (MTP) Head Geometry (`mtp_mri.py`):** Pure-FP64 dual-bus `fc` separation, gated-Q copy/anti-copy `OV` trace, cross-model MTP transplant drift, 24-element Sinkhorn `mHC`, and $S_4$ equivariance diagnostics.
- **Zero-Image Multimodal Vision→LLM Bus Tracing (`vision_bus.py`):** Pure-FP64 projector vs. text-embedding subspace alignment, per-head visual reader bus mapping, MoE visual router discovery, and multi-layer DeepStack orthogonality.
- **Cross-Modality DiT & Biology Attention Geometry (`dit_bio_mri.py`):** Pure-FP64 `qk_symmetry_fraction` ($Q^T K$ symmetric energy fraction), compact-QR `OV` copy/anti-copy trace, DiT `attn2→attn1` text-to-self-attention coupling, depth reuse, and per-head external alignment AUROC/Spearman auditing for Diffusion Transformers and Protein/DNA foundation models.
- **Pure-CPU Longitudinal Training MRI Watcher (`training_mri.py`, `scry-watch`):** Zero-GPU `.safetensors` watcher (including native pure-NumPy BF16 decoding) recording per-checkpoint 3D head spectra, `V0` Split-RAM ratios, cross-loop `Q@OV` vs. `K@OV`, Householder SVD & subspace angles, NoPE spherical induction kinematics, embedding sphere isotropy, and sequential Grassmannian drift.

## [0.4.0] — 2026-12-28

### Added
- **`LoomVResLoopV12` (`Loom-Core-350M-v1.2`) Pure-CPU Loop Scanning (`scry --loop`):** Auto-infers `d_model`, `n_heads`, `n_kv_heads`, and `core_layers` directly from `.safetensors` headers (with or without config JSON), detects Cartan–Dieudonné KM-Householder gates (`gate.du_proj.weight`), and reports FP64 `cartan_householder` manifold diagnostics (`n_pairs`, `d_orth`, Frobenius norms, Shannon effective ranks `du_proj_erank`/`u1_proj_erank`) plus static `v0_split_ram` ratios (`sigmoid(v_lambda)` exit-to-core contrast).

### Changed
- **Standardized license to Apache-2.0** (matching `rogueweights/loom` and original RogueWeights model weights, with new [NOTICE](NOTICE) attribution file).

## [0.3.0] — 2026-12-27

### Added
- **Quiver Path Invariants & Cohomological Spectral Diagnostics (`quiver_invariants.py`, `cohomological_spectral.py`):** Pure-FP64 `GL(d_h)×O(D)` multi-hop quiver path cores & loop traces, Kempf–Ness SwiGLU monomial balancing, unit-disk **Resolvent Holomorphy** (`pole_margin`, Kreiss lower bound, dynamical zeta), full-depth **Euler log-det** bottleneck detection, **Canonical Loop Height** (`estimated_gamma`, `recommended_halt_step`), SPD positive-Laplace depth kernels, and cyclic/symmetric multi-bus irrep dissection.
- **Native `LoomVResLoopPlus` (`Loom-Core-150M-v1`) Pure-CPU Loop Scanning (`scry --loop`):** Directly audits both full-FP32 `.safetensors` and `GeoQ4` `LoomVResLoopPlus` checkpoints on pure CPU for linearized core-operator resolvent holomorphy, Euler log-det spectrum, and canonical loop height.
- **Multi-Bus Equivariance Auto-Tagging (`scry --bus-equivariance`):** Automatically dissects multi-stream hyper-connection / `mHC` bus matrices across `Qwen4`, `GLM-5.3`, and `DeepSeek-V4.1`, emitting $\mathbb{Z}_B$ cyclic irrep energy, Schur $S_B$ equivariance defect, subspace-split defect, and Newton-polished Sinkhorn projection.

## [0.2.0] — 2026-12-26

### Added
- **Safetensors header auto-discovery & custom layouts** (`discover_checkpoint_layout`) for non-standard Transformer checkpoints.
- **Attention norm folding** (`--fold-attn-norms`, `fold_attn_norms`) for pre/post attention RMSNorm and Q/K norms.
- **Modern routing diagnostics** (`modern_routing.py`): Value-Residual (`v_lambda` / `V0 → O_L`) copy/suppression scanning, head-wise attention gates (`g_proj`), and Block AttnRes query geometry.
- **`--version`** flag on all four CLI entrypoints (`scry`, `scry-track`, `scry-hybrid`, `scry-routing`).
- **Repository hygiene gate** (`tests/test_hygiene.py`, `AGENTS.md`) enforcing `< 400`-line files, standardized 2-line headers, version parity, pure-CPU isolation, and unittest collection.

### Changed
- Completed clean-break naming from legacy `xray` to `scry`: modules (`core.py`, `cli.py`, `options.py`, `run_scan`), schemas (`scry.checkpoints.v1`, `scry.circuit.v1`), CLI flags (`scry-track --scan`), and offline HTML viewer (`checkpoint_view.html`).
- Converted `tests/test_core.py` to pure-CPU synthetic `unittest.TestCase` (zero local cache snapshot dependencies) and replaced hardcoded local `mlx_lm` fork paths with `SCRY_MLX_LM_PATH`.
- Enriched `pyproject.toml` package metadata (`urls`, `keywords`, `classifiers`, `dev` extra) and expanded CI verification.

### Removed
- Removed internal research artifact `checkpoint_audits.py` (`--exp4-audits`) and dead `sys.path` shims.

## [0.1.0] — 2026-12-25

- Initial public release of `scry` with zero-data 3D Kempf–Ness and gauge-invariant `OV`/`QK`/`unit_OV` scans, cross-layer routing & subspace tracking, depth reuse & conjugacy, checkpoint/LoRA diffs, activation conditioning, and hybrid/looped checkpoint support.
