# Zero-data 3D tensor-geometry weight scanner and circuit diagnostics.
# Depends on: numpy, scipy, and internal scry modules.
"""scry: Zero-data 3D tensor-geometry weight scanner for language models."""

from __future__ import annotations

__version__ = "0.1.0"

from .anatomy import extract_team_subspace, head_core_retention
from .circuit_extras import (
    analyze_mlp_layer,
    composite_kv_scores,
    gqa_group_balance,
    ov_spectrum_sign,
    qk_effective_rank_groups,
)
from .eval_helpers import static_cliff_team
from .gauge_invariants import (
    analyze_composite_bilinear,
    ov_factors_from_weights,
    qk_factors_from_weights,
)
from .metrics import ScalingOptions, analyze_3way_tensor, hosvd_core
from .mlp_gauge import canonical_balanced_gated_mlp
from .xray_core import analyze_layer_qo, build_kv_budget_mask, scan_bus_coupling

__all__ = [
    "__version__",
    "ScalingOptions",
    "analyze_3way_tensor",
    "analyze_composite_bilinear",
    "analyze_layer_qo",
    "analyze_mlp_layer",
    "build_kv_budget_mask",
    "canonical_balanced_gated_mlp",
    "composite_kv_scores",
    "extract_team_subspace",
    "gqa_group_balance",
    "head_core_retention",
    "hosvd_core",
    "ov_factors_from_weights",
    "ov_spectrum_sign",
    "qk_effective_rank_groups",
    "qk_factors_from_weights",
    "scan_bus_coupling",
    "static_cliff_team",
]
