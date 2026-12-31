# Depends on: __future__, scry.{anatomy,attention_reuse_mri,base_registry,cartridge_codec,cartridge_mri,circuit_extras,cohomological_spectral,core,deletion_geometry,dflash_mri,differential_mri,discovery_trilogy,dit_bio_mri,dpo_dial,edge_reversal,eval_helpers,fejer_resonance,forensics_math,gated_swa_mri,gauge_invariants,head_controls,kingdom_zoo,loom_recurrence_scan,loop_dynamics_mri,loop_trajectory,lora_audit,mamba2_mri,merge_oracle,metrics,mlp_gauge,modern_routing,mtp_mri,norm_fold,open_set_router_math,phylo_tree,qsa_hc_mri,quiver_invariants,recurrence_geometry,recurrence_ops,recurrence_scan,relu2_gauge_orbit,remote_fetch,router_mri,swiglu_regime_mri,temporal_subspace,training_clocks_mri,training_mri,vision_bus,weight_mindread,word_trace_mri}.
# Provides: Top-level public API and package version for scry.
"""scry: Universal zero-data 3D tensor-geometry weight scanner for neural networks."""

from __future__ import annotations

__version__ = "0.8.0"

from .anatomy import extract_team_subspace, head_core_retention
from .attention_reuse_mri import (
    analyze_chunk_reuse_step, build_chunk_summaries, evaluate_layer_reuse_predictors,
    partition_distant_chunks, recombine_exact_chunks, summarize_layer_reuse_steps,
)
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
from .dpo_dial import (
    apply_lowrank_dial_np,
    extract_lowrank_dial_factors,
    extract_remote_dpo_dial,
    format_dpo_dial_summary,
    select_dpo_dial_keys,
)
from .edge_reversal import (
    aggregate_reversal_profile,
    analyze_edge_reversal_triad,
    extract_yoyo_modes,
    gram_vendi_score,
    spectral_vendi_rank,
)
from .eval_helpers import static_cliff_team
from .fejer_resonance import (
    analyze_so2_fejer_resonance,
    analyze_trajectory_phase_resonance,
    angles_from_v14_w_chan,
    fejer_dirichlet_power,
)
from .forensics_math import (
    analyze_delta_matrix,
    analyze_lm_head_common_mode,
    classify_posttrain_signature,
    compare_lineage_fingerprints,
    compute_bilateral_spectrum,
    compute_ov_composite_spectrum,
    compute_ov_sign_profile,
    compute_swiglu_invariant_profile,
    compute_token_gram_cka,
)
from .gauge_invariants import (
    analyze_composite_bilinear,
    ov_factors_from_weights,
    qk_factors_from_weights,
)
from .head_controls import (
    benchmark_head_control_methods,
    evaluate_head_control_split,
    partition_head_controls,
)
from .lora_audit import (
    lora_commutator_norm,
    lora_conflict_free_merge,
    lora_frobenius_norm,
    lora_inner_product,
    lora_principal_angles,
    lora_regulator_matrix,
)
from .mamba2_mri import analyze_mamba2_ssm_layer, analyze_relu2_moe_layer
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
from .loop_dynamics_mri import (
    analyze_activation_rank,
    analyze_householder_gate_subspaces,
    analyze_rope_distance_coherence,
    decompose_rotation_mixing_step,
)
from .loop_trajectory import (
    analyze_late_drift_coherence,
    classify_trajectory_behavior,
    compute_channel_split_trajectory,
    compute_trajectory_geometry,
    partition_so2_channels_from_w_chan,
    spearman_corr,
)
from .quiver_invariants import (
    balance_swiglu_for_quant,
    quiver_path_core,
    quiver_path_invariants,
)
from .recurrence_geometry import (
    analyze_noncommutative_core,
    analyze_schedule_geometry,
    analyze_spatiotemporal_knockout,
    compose_knockout_schedule,
    compose_recurrence_schedule,
    discover_recurrent_windows,
    project_ov_operator,
    swiglu_stein_jacobian,
)
from .recurrence_scan import scan_checkpoint_recurrence, scan_hf_recurrence
from .loom_recurrence_scan import scan_loom_recurrence
from .relu2_gauge_orbit import (
    apply_relu2_gauge_np,
    relu2_functional_phi,
    relu2_gauge_invariant_gnorm,
    relu2_gauge_scales,
    relu2_noether_residual,
    swiglu_gauge_invariant_gnorm,
    swiglu_noether_residual,
)
from .remote_fetch import RemoteSafetensors, decode_tensor_bytes
from .training_clocks_mri import (
    analyze_angular_path_efficiency,
    analyze_displacement_prediction_skill,
    analyze_innovation_rank,
    analyze_radial_diffusion,
)
from .training_mri import scan_checkpoint_scry, watch_training_run
from .base_registry import (
    deserialize_fingerprint,
    extract_wu_gram_offdiag,
    identify_fingerprint,
    load_base_index,
    serialize_fingerprint,
)
from .kingdom_zoo import discover_attention_blocks, expand_gqa_kv, scan_remote_attention_kingdom
from .merge_oracle import analyze_merge_compatibility, format_merge_plan, run_merge_plan
from .phylo_tree import build_lineage_tree, format_lineage_tree
from .qsa_hc_mri import (
    analyze_embedding_sphere,
    analyze_gated_hc_bus,
    analyze_ple_static_bus,
    analyze_qsa_sparse_indexer,
)
from .weight_mindread import (
    analyze_vocab_shift_full,
    chunked_project_axes_vocab,
    decode_input_trigger_axes_vocab,
    decode_residual_axes_vocab,
    decode_vocab_from_tokenizer_json,
    prepare_centered_wu,
    top_svd_factors,
)
from .vision_bus import (
    analyze_deepstack_orthogonality,
    analyze_layer_visual_bus,
    analyze_moe_visual_routers,
    analyze_projector_vs_text,
)
from .cartridge_codec import (
    analyze_swiglu_structural_splits,
    build_shared_read_atlas_factors,
    composite_tucker_factors,
    exact_3d_tensor_rel_error,
    gram_rotation_null_cos,
    reconstruct_tucker_weights,
)
from .cartridge_mri import (
    analyze_cartridge_anatomy, analyze_cartridge_library, canonical_balance_cartridge,
    compute_shared_tucker_capture, project_cartridge_onto_basis, swiglu_tensor_cosine, swiglu_tensor_inner_product,
)
from .open_set_router_math import (
    build_compact_pca_keys, build_covector_whitener, build_whitened_peeled_projector,
    covector_whitened_energy, fit_neutral_covariance, fit_neutral_pca_keyspace,
    multiplicity_threshold_z, normal_ppf, pairwise_residual_operator, pairwise_residual_rerank,
    peeled_whitened_basis, rank_matched_z_from_quadratic, shortlist_exclusive_novelty,
    species_thresholds_z, update_library_null_max, weber_fechner_surge,
)
from .router_mri import (
    analyze_cartridge_router_geometry, analyze_hermit_router_coupling, analyze_router_bank,
    extract_swiglu_read_signature, open_set_separability_audit,
)
from .word_trace_mri import (
    analyze_word_trace_algebra, generate_operator_words, trace_gram_matrix, verify_conjugation_invariance,
)
from .dflash_mri import analyze_dflash2_conv, analyze_dflash2_fc, analyze_dflash2_selector
from .gated_swa_mri import analyze_gated_attn_layer, analyze_postnorm_swiglu_layer
from .swiglu_regime_mri import analyze_swiglu_regime, classify_swiglu_regime, summarize_swiglu_depth_profile
from .deletion_geometry import (
    differential_rollback_scores, mag_matched_shuffle_mask, mask_trajectory_forensics,
    paper_eq8_init_logits, rollback_budget_audit, select_topk_delete_mask,
    sparse_deletion_spectrum, swiglu_stein_inhibition_scores,
)
from .differential_mri import (
    classify_organ, compact_watch_diff, gate_geometry_alarms, head_operator_diff,
    lowrank_rollback_np, matrix_diff_spectrum, projected_rollback_np, random_subspace_rollback_np,
    so2_angle_shift_wchan, summarize_checkpoint_diff, swiglu_diff_summary, token_subspace_diff,
)
from .discovery_trilogy import (
    diff_mri_predict_capabilities, nominate_addressable_transport_heads,
    predict_cartridge_interference, score_discovery_radar, sign_g0_prediction,
)
from .temporal_subspace import (
    cartridge_output_subspace, composed_ov_input_subspace, evaluate_timing_predictor,
    full_block_read_subspace, mean_squared_principal_cosine, predict_cartridge_timing_subspace,
    shapley_pass_attribution,
)

__all__ = [
    "__version__",
    "RemoteSafetensors",
    "ScalingOptions",
    "aggregate_reversal_profile",
    "analyze_3way_tensor",
    "analyze_activation_rank",
    "analyze_angular_path_efficiency",
    "analyze_attn_gate",
    "analyze_block_attn_res",
    "analyze_chunk_reuse_step",
    "analyze_cartridge_anatomy",
    "analyze_cartridge_library",
    "analyze_cartridge_router_geometry",
    "analyze_composite_bilinear",
    "analyze_swiglu_structural_splits",
    "analyze_cross_attn_coupling",
    "analyze_deepstack_orthogonality",
    "analyze_delta_matrix", "analyze_dflash2_conv", "analyze_dflash2_fc", "analyze_dflash2_selector",
    "analyze_displacement_prediction_skill", "analyze_edge_reversal_triad", "analyze_embedding_sphere",
    "analyze_fc_dual_bus", "analyze_gated_attn_block", "analyze_gated_attn_layer", "analyze_gated_hc_bus",
    "analyze_hermit_router_coupling", "analyze_householder_gate_subspaces", "analyze_innovation_rank",
    "analyze_layer_qo", "analyze_late_drift_coherence", "analyze_layer_visual_bus",
    "analyze_lm_head_common_mode", "analyze_mamba2_ssm_layer", "analyze_merge_compatibility",
    "analyze_mha_symmetry_and_trace", "analyze_mhc_base_24", "analyze_mlp_layer",
    "analyze_moe_visual_routers", "analyze_noncommutative_core", "analyze_ple_static_bus",
    "analyze_postnorm_swiglu_layer", "analyze_projector_vs_text", "analyze_qsa_sparse_indexer",
    "analyze_radial_diffusion", "analyze_relu2_moe_layer", "analyze_rope_distance_coherence",
    "analyze_router_bank", "analyze_s4_mhc_equivariance", "analyze_schedule_geometry",
    "analyze_so2_fejer_resonance", "analyze_spatiotemporal_knockout", "analyze_swiglu_regime",
    "analyze_trajectory_phase_resonance", "analyze_transplant_drift", "analyze_value_residual_layer",
    "analyze_vocab_gram_alignment", "analyze_vocab_shift_full", "analyze_word_trace_algebra",
    "angles_from_v14_w_chan",
    "apply_lowrank_dial_np",
    "apply_relu2_gauge_np",
    "audit_head_score_alignment",
    "balance_swiglu_for_quant",
    "benchmark_head_control_methods",
    "build_compact_pca_keys", "build_covector_whitener", "build_chunk_summaries",
    "build_kv_budget_mask", "build_lineage_tree", "build_shared_read_atlas_factors",
    "build_whitened_peeled_projector", "canonical_balance_cartridge", "canonical_balanced_gated_mlp",
    "canonical_loop_height", "chunked_project_axes_vocab",
    "classify_posttrain_signature", "classify_swiglu_regime", "classify_trajectory_behavior",
    "compare_lineage_fingerprints",
    "compose_knockout_schedule",
    "compose_recurrence_schedule",
    "composite_kv_scores",
    "composite_tucker_factors",
    "compute_bilateral_spectrum",
    "compute_channel_split_trajectory",
    "compute_ov_composite_spectrum",
    "compute_ov_sign_profile",
    "compute_shared_tucker_capture",
    "compute_swiglu_invariant_profile",
    "compute_token_gram_cka",
    "compute_trajectory_geometry",
    "covector_whitened_energy",
    "decode_input_trigger_axes_vocab",
    "decode_residual_axes_vocab",
    "decode_tensor_bytes",
    "decode_vocab_from_tokenizer_json",
    "decompose_rotation_mixing_step",
    "depth_reuse_summary",
    "deserialize_fingerprint",
    "discover_attention_blocks",
    "discover_checkpoint_layout",
    "discover_recurrent_windows",
    "equivariant_bus_decompose",
    "evaluate_head_control_split",
    "evaluate_layer_reuse_predictors",
    "exact_3d_tensor_rel_error",
    "expand_gqa_kv",
    "extract_lowrank_dial_factors",
    "extract_remote_dpo_dial",
    "extract_swiglu_read_signature",
    "extract_team_subspace",
    "extract_wu_gram_offdiag",
    "extract_yoyo_modes",
    "fejer_dirichlet_power", "fit_neutral_covariance", "fit_neutral_pca_keyspace",
    "fold_attn_norms", "format_dpo_dial_summary", "format_lineage_tree", "format_merge_plan",
    "generate_operator_words", "gqa_group_balance", "gram_rotation_null_cos", "gram_vendi_score",
    "head_core_retention", "hosvd_core", "identify_fingerprint",
    "layer_euler_logdet_spectrum",
    "load_base_index",
    "lora_commutator_norm",
    "lora_conflict_free_merge",
    "lora_frobenius_norm",
    "lora_inner_product",
    "lora_principal_angles",
    "lora_regulator_matrix",
    "multiplicity_threshold_z",
    "normal_ppf",
    "open_set_separability_audit",
    "ov_factors_from_weights",
    "ov_spectrum_sign",
    "pairwise_residual_operator",
    "pairwise_residual_rerank",
    "partition_distant_chunks", "partition_head_controls", "partition_so2_channels_from_w_chan",
    "peeled_whitened_basis", "positive_laplace_depth_kernel", "prepare_centered_wu",
    "project_cartridge_onto_basis", "project_ov_operator", "qk_effective_rank_groups",
    "qk_factors_from_weights", "qk_symmetry_fraction", "quiver_path_core", "quiver_path_invariants",
    "rank_matched_z_from_quadratic", "recombine_exact_chunks", "reconstruct_tucker_weights",
    "relu2_functional_phi", "relu2_gauge_invariant_gnorm", "relu2_gauge_scales",
    "relu2_noether_residual", "resolvent_holomorphy_audit", "run_merge_plan",
    "scan_bus_coupling", "scan_checkpoint_recurrence", "scan_checkpoint_scry",
    "scan_hf_recurrence", "scan_loom_recurrence", "scan_remote_attention_kingdom",
    "select_dpo_dial_keys", "serialize_fingerprint", "shortlist_exclusive_novelty", "spearman_corr",
    "species_thresholds_z",
    "spectral_vendi_rank",
    "static_cliff_team",
    "summarize_layer_reuse_steps", "summarize_swiglu_depth_profile", "summarize_value_residual",
    "swiglu_gauge_invariant_gnorm",
    "swiglu_noether_residual",
    "swiglu_stein_jacobian",
    "swiglu_tensor_cosine",
    "swiglu_tensor_inner_product",
    "top_svd_factors",
    "trace_gram_matrix",
    "update_library_null_max",
    "verify_conjugation_invariance",
    "watch_training_run",
    "weber_fechner_surge",
    "cartridge_output_subspace", "classify_organ", "compact_watch_diff", "composed_ov_input_subspace",
    "differential_rollback_scores", "evaluate_timing_predictor", "full_block_read_subspace",
    "gate_geometry_alarms", "head_operator_diff", "lowrank_rollback_np", "mag_matched_shuffle_mask",
    "mask_trajectory_forensics", "matrix_diff_spectrum", "mean_squared_principal_cosine",
    "paper_eq8_init_logits", "predict_cartridge_timing_subspace", "projected_rollback_np",
    "random_subspace_rollback_np", "rollback_budget_audit", "select_topk_delete_mask",
    "shapley_pass_attribution", "so2_angle_shift_wchan", "sparse_deletion_spectrum",
    "summarize_checkpoint_diff", "swiglu_diff_summary", "swiglu_stein_inhibition_scores",
    "token_subspace_diff", "diff_mri_predict_capabilities", "nominate_addressable_transport_heads",
    "predict_cartridge_interference", "score_discovery_radar", "sign_g0_prediction",
]
