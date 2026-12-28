# Depends on: __future__, scry.{anatomy,circuit_extras,cohomological_spectral,core,eval_helpers,gauge_invariants,metrics,mlp_gauge,modern_routing,norm_fold,quiver_invariants}.
# Provides: Top-level public API and package version for scry.
"""scry: Zero-data 3D tensor-geometry weight scanner for language models."""

from __future__ import annotations

__version__ = "0.4.0"

from .anatomy import extract_team_subspace, head_core_retention
from .circuit_extras import (
    analyze_mlp_layer,
    composite_kv_scores,
    gqa_group_balance,
    ov_spectrum_sign,
    qk_effective_rank_groups,
)
from .core import analyze_layer_qo, build_kv_budget_mask, scan_bus_coupling
from .eval_helpers import static_cliff_team
from .gauge_invariants import (
    analyze_composite_bilinear,
    ov_factors_from_weights,
    qk_factors_from_weights,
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
from .norm_fold import fold_attn_norms
from .quiver_invariants import (
    balance_swiglu_for_quant,
    quiver_path_core,
    quiver_path_invariants,
)
from .cohomological_spectral import (
    canonical_loop_height,
    equivariant_bus_decompose,
    layer_euler_logdet_spectrum,
    positive_laplace_depth_kernel,
    resolvent_holomorphy_audit,
)

__all__ = [
    "__version__",
    "ScalingOptions",
    "analyze_3way_tensor",
    "analyze_attn_gate",
    "analyze_block_attn_res",
    "analyze_composite_bilinear",
    "analyze_layer_qo",
    "analyze_mlp_layer",
    "analyze_value_residual_layer",
    "balance_swiglu_for_quant",
    "build_kv_budget_mask",
    "canonical_balanced_gated_mlp",
    "canonical_loop_height",
    "composite_kv_scores",
    "discover_checkpoint_layout",
    "equivariant_bus_decompose",
    "extract_team_subspace",
    "fold_attn_norms",
    "gqa_group_balance",
    "head_core_retention",
    "hosvd_core",
    "layer_euler_logdet_spectrum",
    "ov_factors_from_weights",
    "ov_spectrum_sign",
    "positive_laplace_depth_kernel",
    "qk_effective_rank_groups",
    "qk_factors_from_weights",
    "quiver_path_core",
    "quiver_path_invariants",
    "resolvent_holomorphy_audit",
    "scan_bus_coupling",
    "static_cliff_team",
    "summarize_value_residual",
]
