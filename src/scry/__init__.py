# Depends on: __future__, scry.{anatomy,circuit_extras,core,eval_helpers,gauge_invariants,metrics,mlp_gauge,modern_routing,norm_fold}.
# Provides: Top-level public API and package version for scry.
"""scry: Zero-data 3D tensor-geometry weight scanner for language models."""

from __future__ import annotations

__version__ = "0.2.0"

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
    "build_kv_budget_mask",
    "canonical_balanced_gated_mlp",
    "composite_kv_scores",
    "discover_checkpoint_layout",
    "extract_team_subspace",
    "fold_attn_norms",
    "gqa_group_balance",
    "head_core_retention",
    "hosvd_core",
    "ov_factors_from_weights",
    "ov_spectrum_sign",
    "qk_effective_rank_groups",
    "qk_factors_from_weights",
    "scan_bus_coupling",
    "static_cliff_team",
    "summarize_value_residual",
]
