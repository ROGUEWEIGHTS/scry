# Changelog

All notable changes to `scry` are documented in this file.

## [0.3.0] — 2026-12-27

### Added
- **Quiver Path Invariants & Cohomological Spectral Diagnostics (`quiver_invariants.py`, `cohomological_spectral.py`):** Pure-FP64 `GL(d_h)×O(D)` multi-hop quiver path cores & loop traces, Kempf–Ness SwiGLU monomial balancing, unit-disk **Resolvent Holomorphy** (`pole_margin`, Kreiss lower bound, dynamical zeta), full-depth **Euler log-det** bottleneck detection, **Canonical Loop Height** (`estimated_gamma`, `recommended_halt_step`), SPD positive-Laplace depth kernels, and cyclic/symmetric multi-bus irrep dissection.
- **Native `LoomVResLoopPlus` (`Loom-Core-150M-v1`) Pure-CPU Loop Scanning (`scry --loop`):** Directly audits both full-FP32 `.safetensors` and `GeoQ4` `LoomVResLoopPlus` checkpoints on pure CPU (verifying unit-disk holomorphy `pole_margin=0.9967`, canonical loop height `CV=4.2e-5`, and `0/112` dead heads).
- **Multi-Bus Equivariance Auto-Tagging (`scry --bus-equivariance`):** Automatically dissects 4-stream hyper-connection / `mHC` bus matrices across `Qwen4`, `GLM-5.3`, and `DeepSeek-V4.1` (distinguishing `97.5%` $\mathbb{Z}_4$-equivariant rotating `mHC` with `99.75%` doubly-stochastic subspace split from Schur $S_4$ exchangeable and asymmetric split-bus architectures).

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
