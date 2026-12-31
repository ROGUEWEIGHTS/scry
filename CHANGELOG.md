# Changelog

All notable changes to `scry` are documented in this file.

## [0.8.0] — 2026-12-30

### Added
- **Zero-Data 3D Cartridge MRI & Composite-Tucker FP64 Codec (`cartridge_mri.py`, `cartridge_codec.py`, `cartridge_cli.py`, `scry-cartridge`):** Pure-CPU FP64 gauge-invariant 3D SwiGLU cartridge anatomy (`canonical_balance_cartridge`, blocked Hadamard 3-tensor inner products, `analyze_cartridge_library` multi-skill regulators), Composite-Operator Tucker ALS & Shared-Read Atlas FP64 factorization (`composite_tucker_factors`, `build_shared_read_atlas_factors`; paired with `rogueweights-loom` Q4 packing for `126×–158×` reference shrinkwrap at `1536×768` FP32), and a dedicated `scry-cartridge` CLI (`--json`) with dimension-aware size estimates and library stackability audits on CPU.
- **Arbitrary-$M$ Open-Set Router Geometry & MRI (`router_mri.py`, `open_set_router_math.py`):** Zero-data $O(D)$-invariant router bank MRI (`analyze_router_bank`, `analyze_hermit_router_coupling`, `extract_swiglu_read_signature`) plus basis-invariant (`jitter=0`) whitened-peeled covector energy, shortlist-exclusive novelty gates, neutral-PCA compact keyspaces, and finite-$M$ thresholds (`build_covector_whitener`, `multiplicity_threshold_z`, `pairwise_residual_rerank`, `weber_fechner_surge`, `build_whitened_peeled_projector`, `peeled_whitened_basis`, `shortlist_exclusive_novelty`, `fit_neutral_pca_keyspace`, `build_compact_pca_keys`).
- **Zero-Data Stein SwiGLU Deletion Geometry (`deletion_geometry.py`):** Pure-CPU FP64 Stein inhibition scoring (`swiglu_stein_inhibition_scores`, scale-gauge and sign-flip invariant), differential rollback budget audits, magnitude-matched controls, and sparse deletion spectra isolating `1–3%` geometric shortlists (`33–100×` smaller Adam state).
- **Differential Checkpoint MRI & Reversible Surgery (`differential_mri.py`, `scry-watch --diff`):** Zero-data checkpoint-to-checkpoint spectral diff (`summarize_checkpoint_diff`, `head_operator_diff`, `swiglu_diff_summary`, `token_subspace_diff`), `householder_du_sat` & `so2_spectral_gap` live watch alarms, and reversible projected/low-rank rollback operators.
- **Temporal Subspace Timing & Exact $2^K$ Shapley Attribution (`temporal_subspace.py`):** Pure-CPU $O(D)$-invariant exit-vs-core composed-OV read-subspace MSPC predictor (`predict_cartridge_timing_subspace`) and exact $K$-pass Shapley attribution (`shapley_pass_attribution`).
- **Attention KV-Reuse, Post-Norm Gated-SWA, DFlash2 & SwiGLU Regime MRI (`attention_reuse_mri.py`, `gated_swa_mri.py`, `dflash_mri.py`, `swiglu_regime_mri.py`):** Pure-CPU FP64 diagnostics for looped KV chunk-reuse predictors, Pre/Post-Norm output-gated SWA/NoPE attention (`gate ⊥ Q`, split-polarity GQA), `DFlash2` block-diffusion drafters (multi-depth `fc` horizon, causal `conv`, low-rank Markov bigram lattice), and SwiGLU `du_cos` vs `gu_cos` regime classification.

## [0.7.0] — 2026-12-29

### Added
- **Reversible Post-Training Diversity Dial & Edge Reversal (`dpo_dial.py`, `edge_reversal.py`, `scry-audit dpo-dial`):** Companion pure-CPU tooling for Paper #4 (*Reversible Diversity Collapse*, Zenodo `10.5281/zenodo.25773228`). Streams pre- and post-DPO checkpoints over HTTP-206 (`0 GB` full download) to extract compact rank-$r$ SVD diversity dials (`.npz`, e.g. `19.5 MiB` rank-4 all-layer dial recovering `68.9%` WikiText-2 PPL, `71.3%` embedding Vendi, `88.4%` token Vendi, and `100%` math Pass@8 on `Olmo-3-7B`) and measure edge-reversal / singular-vector alignment across SFT, DPO, and RL checkpoints.
- **Zero-Data Noncommutative Recurrence Geometry (`recurrence_ops.py`, `recurrence_geometry.py`, `recurrence_scan.py`, `loom_recurrence_scan.py`, `scry --recurrence`):** Pure-CPU FP64 $O(D) \times GL(d_h) \times \text{monomial}$-invariant static recurrence scanner computing `OV` + Gaussian-Stein SwiGLU operators, exact schedule composition (`441` / `414` / `144`), 2D `(layer, pass)` knockout sensitivity, and candidate recurrent window discovery on standard Hugging Face and `LoomVResLoop` checkpoints.
- **Full-Body QSA, 4-Bus Hyper-Connection & Mamba-2/ReLU² MRI (`qsa_hc_mri.py`, `mamba2_mri.py`):** Pure-FP64 zero-data geometry for QSA sparse block indexers, 4-bus GatedResidual hyper-connections, L01 PLE N-gram bus tables, embedding hypersphere audits, Mamba-2 SSM layers (with `nemotron_h` support in `kingdom_zoo.py`), and cubic `ReLU²` MoE layers.
- **Recurrent Loop Dynamics, Trajectory & Training-Clock Invariants (`loop_trajectory.py`, `loop_dynamics_mri.py`, `training_clocks_mri.py`, `head_controls.py`, `fejer_resonance.py`, `word_trace_mri.py`):** Pure-CPU FP64 diagnostics for $O(D)$-invariant recurrent trajectory geometry (Slow-Highway vs. Fast-Workspace `SO(2)` split, collinear lock-in guard), Householder gate spans & RoPE $M(d)$ coherence, Pythagorean radial diffusion & innovation rank across training snapshots, stratified head controls, Fejér `SO(2)` resonance, and $GL(D)$-invariant word-trace Gram matrices.
- **Expanded Base Registry & MoE/Mamba-2 Forensics (`base_fingerprints.json.gz`, `audit_extra.py`):** Added `Qwen/Qwen4-35B-A3B` to the embedded gauge-invariant fingerprint registry (now **14 base families**) and extended `scry-audit decode` to support MoE `shared_expert` / Mamba-2 `mixer` layouts and `tokenizer-compat/tokenizer.json` fallbacks.

### Fixed
- **`scry-watch` Training Log Fallback (`training_mri.py`):** Added `train.log` fallback parsing and `Ginv` / Noether residual telemetry extraction.

## [0.6.0] — 2026-12-29

### Added
- **Dual-Side `Trigger → Payload` Weight Mind-Reading (`weight_mindread.py`, `scry-audit decode`):** Extends late-layer `U -> W_U` output-payload decoding with early-layer `L0.mlp.gate_proj` and `L0.self_attn.q_proj` right-singular-vector `V -> W_E` input-trigger decoding (`top_svd_factors`, `decode_input_trigger_axes_vocab`), extracting hidden sleeper-agent delimiters (`|dev|`, `13.7σ`) and tool-call triggers (`":`/`assistant`, `16.7σ`) with zero prompts and zero GPU.
- **Zero-Base Mystery Model Identification (`base_registry.py`, `data/base_fingerprints.json.gz`, `scry-audit identify`):** Packaged compact strictly gauge-invariant fingerprint index (`probe_i_ov` composite spectra + 128-landmark off-diagonal token Gram) of 13 major open base models (`Qwen2.5/3/3.8`, `Mistral`, `OLMo-2`, `SmolLM2/3`, `Llama-3.1`) enabling fast blind base identification (`--auto-diff` runs forensic diff automatically once the ancestor is identified).
- **Pre-Download Merge Compatibility Oracle (`merge_oracle.py`, `scry-audit merge-plan`):** Streams probe tensors across 2+ donors of a shared base over HTTP-206 to compute pairwise Frobenius orthogonality, joint stackability, `lm_head` common-mode drift alerts, and hidden rank-1/LoRA hazard warnings before downloading full weights.
- **Checkpoint Revision Timelapses & Robotics VLA Support (`remote_fetch.py`, `kingdom_zoo.py`):** Added `revision=` branch/tag streaming for longitudinal training timelapses (e.g. `OLMo-2` `1B -> 3.9T` tokens) and `vla_llm` / `musicgen_dec` attention discovery.
- **Ready-to-Deploy Free 2-vCPU Hugging Face Space (`space/`):** Complete zero-GPU Gradio 5 app (`app.py`, `requirements.txt`, `README.md`) exposing all 6 `scry-audit` workflows with one-click live examples.

## [0.5.0] — 2026-12-28

### Added
- **Zero-Download HTTP-206 Forensics, Weight Mind-Reading, Phylogenetic DNA Trees & Cross-Modality Kingdoms (`remote_fetch.py`, `forensics_math.py`, `forensics_cli.py`, `weight_mindread.py`, `kingdom_zoo.py`, `phylo_tree.py`, `audit_extra.py`, `scry-audit`):** Streams individual `.safetensors` tensors over HTTP range requests on CPU (with optional `HF_TOKEN` auth for gated repos, non-overlapping stratified vocab sampling, byte-volume telemetry, and human-readable CLI summaries / `--json`) for post-training anatomy (`diff`), zero-prompt `ΔW → W_U` weight mind-reading (`decode`, including frozen `lm_head` checkpoints and pure-stdlib UTF-8 BPE decoding), gauge-invariant lineage (`lineage`), blind phylogenetic DNA trees (`tree`), and cross-modality attention kingdom scans (`kingdom` across Speech, Vision, Time-Series, Biology, Diffusion, and LLMs).
- **Exact $O(r^2 d)$ LoRA Merge Auditor (`lora_audit.py`, `scry-lora`):** Computes exact Frobenius inner products, $m$-way LoRA Regulator $\det(G)^{1/m}$, left/right principal angles, exact commutator norm $\|[dW_1, dW_2]\|_F$, and conflict-free low-rank merges (`gram_schmidt` and `subspace_prune`) directly on local PEFT and MLX `.safetensors` adapters (pure-NumPy BF16/F16/F32 decoding, zero GPU) without materializing dense $d \times d$ deltas.
- **Cubic `ReLU²` & SwiGLU Gauge-Orbit Control (`relu2_gauge_orbit.py`):** Pure-FP64 per-neuron cubic gauge scales (`equal_norm`, `min_energy` $1/\sqrt{2}$, `equal_rel_update`, `min_grad_energy`), exact contravariant gradient & Adam moment transforms, gauge-invariant gradient norms, Noether/Euler symmetry residuals, and Adam functional-LR ($\Phi$) compensation.
- **Multi-Token Prediction (MTP) Head Geometry (`mtp_mri.py`):** Pure-FP64 dual-bus `fc` separation, gated-Q copy/anti-copy `OV` trace, cross-model MTP transplant drift, 24-element Sinkhorn `mHC`, and $S_4$ equivariance diagnostics.
- **Zero-Image Multimodal Vision→LLM Bus Tracing (`vision_bus.py`):** Pure-FP64 projector vs. text-embedding subspace alignment, per-head visual reader bus mapping, MoE visual router discovery, and multi-layer DeepStack orthogonality.
- **Cross-Modality DiT & Biology Attention Geometry (`dit_bio_mri.py`):** Pure-FP64 `qk_symmetry_fraction` ($Q^T K$ symmetric energy fraction), compact-QR `OV` copy/anti-copy trace, DiT `attn2→attn1` text-to-self-attention coupling, depth reuse, and per-head external alignment AUROC/Spearman auditing for Diffusion Transformers and Protein/DNA foundation models.
- **Pure-CPU Longitudinal Training MRI Watcher (`training_mri.py`, `scry-watch`):** Zero-GPU `.safetensors` watcher (single-open pure-NumPy BF16 decoding) recording per-checkpoint 3D head spectra, `V0` Split-RAM ratios, cross-loop `Q@OV` vs. `K@OV`, Householder SVD & subspace angles, NoPE spherical induction kinematics, embedding sphere isotropy, and sequential Grassmannian drift.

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
