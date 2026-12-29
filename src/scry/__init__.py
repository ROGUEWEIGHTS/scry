# Depends on: __future__, scry.{anatomy,circuit_extras,cohomological_spectral,core,dit_bio_mri,eval_helpers,forensics_math,gauge_invariants,lora_audit,metrics,mlp_gauge,modern_routing,mtp_mri,norm_fold,quiver_invariants,remote_fetch,training_mri,vision_bus}.
# Provides: Top-level public API and package version for scry.
"""scry: Universal zero-data 3D tensor-geometry weight scanner for neural networks."""

from __future__ import annotations

__version__ = "0.5.0"

from .anatomy import extract_team_subspace, head_core_retention
from .circuit_extras import (
    analyze_mlp_layer,
    composite_kv_scores,
    gqa_group_balance,
    ov_spectrum_sign,
    qk_effective_rank_groups,
)
from .cohomological_spectral import (
    canonical_loop_height,
    equivariant_bus_decompose,
    layer_euler_logdet_spectrum,
    positive_laplace_depth_kernel,
    resolvent_holomorphy_audit,
)
from .core import analyze_layer_qo, build_kv_budget_mask, scan_bus_coupling
from .dit_bio_mri import (
    analyze_cross_attn_coupling,
    analyze_mha_symmetry_and_trace,
    audit_head_score_alignment,
    depth_reuse_summary,
    qk_symmetry_fraction,
)
from .eval_helpers import static_cliff_team
from .forensics_math import (
    analyze_delta_matrix,
    analyze_lm_head_common_mode,
    classify_posttrain_signature,
    compare_lineage_fingerprints,
    compute_bilateral_spectrum,
    compute_ov_sign_profile,
    compute_swiglu_invariant_profile,
    compute_token_gram_cka,
)
from .gauge_invariants import (
    analyze_composite_bilinear,
    ov_factors_from_weights,
    qk_factors_from_weights,
)
from .lora_audit import (
    lora_commutator_norm,
    lora_conflict_free_merge,
    lora_frobenius_norm,
    lora_inner_product,
    lora_principal_angles,
    lora_regulator_matrix,
)
from .metrics import ScalingOptions, analyze_3way_tensor, hosvd_core
from .mlp_gauge import canonical_balanced_gated_mlp
from .modern_routing import (
    analyze_attn_gate,
    analyze_block_attn_res,
    analyze_value_residual_layer,
    discover_checkpoint_layout,
    summarize_value_residual,
)
from .mtp_mri import (
    analyze_fc_dual_bus,
    analyze_gated_attn_block,
    analyze_mhc_base_24,
    analyze_s4_mhc_equivariance,
    analyze_transplant_drift,
    analyze_vocab_gram_alignment,
)
from .norm_fold import fold_attn_norms
from .quiver_invariants import (
    balance_swiglu_for_quant,
    quiver_path_core,
    quiver_path_invariants,
)
from .remote_fetch import RemoteSafetensors, decode_tensor_bytes
from .training_mri import scan_checkpoint_scry, watch_training_run
from .vision_bus import (
    analyze_deepstack_orthogonality,
    analyze_layer_visual_bus,
    analyze_moe_visual_routers,
    analyze_projector_vs_text,
)

__all__ = [
    "__version__",
    "RemoteSafetensors",
    "ScalingOptions",
    "analyze_3way_tensor",
    "analyze_attn_gate",
    "analyze_block_attn_res",
    "analyze_composite_bilinear",
    "analyze_cross_attn_coupling",
    "analyze_deepstack_orthogonality",
    "analyze_delta_matrix",
    "analyze_fc_dual_bus",
    "analyze_gated_attn_block",
    "analyze_layer_qo",
    "analyze_layer_visual_bus",
    "analyze_lm_head_common_mode",
    "analyze_mha_symmetry_and_trace",
    "analyze_mhc_base_24",
    "analyze_mlp_layer",
    "analyze_moe_visual_routers",
    "analyze_projector_vs_text",
    "analyze_s4_mhc_equivariance",
    "analyze_transplant_drift",
    "analyze_value_residual_layer",
    "analyze_vocab_gram_alignment",
    "audit_head_score_alignment",
    "balance_swiglu_for_quant",
    "build_kv_budget_mask",
    "canonical_balanced_gated_mlp",
    "canonical_loop_height",
    "classify_posttrain_signature",
    "compare_lineage_fingerprints",
    "composite_kv_scores",
    "compute_bilateral_spectrum",
    "compute_ov_sign_profile",
    "compute_swiglu_invariant_profile",
    "compute_token_gram_cka",
    "decode_tensor_bytes",
    "depth_reuse_summary",
    "discover_checkpoint_layout",
    "equivariant_bus_decompose",
    "extract_team_subspace",
    "fold_attn_norms",
    "gqa_group_balance",
    "head_core_retention",
    "hosvd_core",
    "layer_euler_logdet_spectrum",
    "lora_commutator_norm",
    "lora_conflict_free_merge",
    "lora_frobenius_norm",
    "lora_inner_product",
    "lora_principal_angles",
    "lora_regulator_matrix",
    "ov_factors_from_weights",
    "ov_spectrum_sign",
    "positive_laplace_depth_kernel",
    "qk_effective_rank_groups",
    "qk_factors_from_weights",
    "qk_symmetry_fraction",
    "quiver_path_core",
    "quiver_path_invariants",
    "resolvent_holomorphy_audit",
    "scan_bus_coupling",
    "scan_checkpoint_scry",
    "static_cliff_team",
    "summarize_value_residual",
    "watch_training_run",
]
