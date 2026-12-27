# Depends on: stdlib.
# Provides: Pure checkpoint contract for the fixed GLM Loop MLX kernels and scry reader.
ATTENTION = {
    "self_attn.q_a_proj": [2048, 6144],
    "self_attn.q_b_proj": [16384, 2048],
    "self_attn.kv_a_proj_with_mqa": [576, 6144],
    "self_attn.kv_b_proj": [28672, 512],
    "self_attn.o_proj": [6144, 16384],
}
INDEXER = {"self_attn.indexer.wq_b": [4096, 2048], "self_attn.indexer.wk": [128, 6144]}
DENSE = {"mlp.gate_proj": [12288, 6144], "mlp.up_proj": [12288, 6144],
         "mlp.down_proj": [6144, 12288]}
SPARSE = {
    "mlp.experts.routed.w13": [12, 2, 2048, 6144],
    "mlp.experts.routed.w2": [12, 6144, 2048],
    "mlp.shared_experts.gate_proj": [2048, 6144],
    "mlp.shared_experts.up_proj": [2048, 6144],
    "mlp.shared_experts.down_proj": [6144, 2048],
}


def expected_weights():
    weights = {}
    for layer in range(6):
        projections = ATTENTION | (DENSE if layer < 3 else SPARSE)
        if layer != 4:
            projections.update(INDEXER)
        for name, shape in projections.items():
            weights[f"layers.{layer}.{name}"] = dict(shape=shape.copy(), grouped=len(shape) > 2)
    return weights


def layout(config):
    spec = config.get("spec", {})
    loop = spec.get("loop", {})
    hf = spec.get("hf_config", {})
    dims = ("prelude_layers", "core_layers", "passes", "coda_layers", "sliding_window")
    if (config.get("model_type") != "mini_twinlm_glm54_loop_fp8"
            or spec.get("model_name") != "glm54_p3_l2x2_c1_e12_5b"
            or tuple(loop.get(k) for k in dims) != (3, 2, 2, 1, 128)):
        raise ValueError("Expected the fixed GLM5.4-5B-1130 loop architecture")
    required = dict(
        num_hidden_layers=6, hidden_size=6144, num_attention_heads=64, n_routed_experts=12,
        num_experts_per_tok=8, index_topk=2048, qk_nope_head_dim=192, qk_rope_head_dim=64,
        kv_lora_rank=512, q_lora_rank=2048, v_head_dim=256, moe_intermediate_size=2048,
        rope_parameters={"rope_type": "default", "rope_theta": 8000000},
        rope_interleave=True, indexer_rope_interleave=True, rms_norm_eps=1e-5,
        scoring_func="sigmoid", topk_method="noaux_tc", norm_topk_prob=True,
        routed_scaling_factor=2.5, n_group=1, topk_group=1, n_shared_experts=1,
        indexer_types=["full"]*4 + ["shared", "full"], index_n_heads=32, index_head_dim=128,
        mlp_layer_types=["dense"]*3 + ["sparse"]*3, vocab_size=154880,
    )
    for field, value in required.items():
        if hf.get(field) != value:
            raise ValueError(f"Unsupported GLM hf_config.{field}, expected {value}")
    if config.get("vocab_size") != required["vocab_size"]:
        raise ValueError("Unexpected GLM vocabulary size")
    packed = config.get("packed_weights")
    expected = expected_weights()
    if not isinstance(packed, dict) or packed.keys() != expected.keys():
        diff = sorted(expected.keys() ^ packed.keys()) if isinstance(packed, dict) else ["missing"]
        raise ValueError(f"Unexpected GLM packed_weights inventory: {diff}")
    for name, entry in expected.items():
        actual = packed[name]
        if (not isinstance(actual, dict) or actual.get("shape") != entry["shape"]
                or actual.get("grouped") is not entry["grouped"]):
            raise ValueError(f"Unexpected GLM packed layout for {name}")
    return {"model": spec["model_name"], "layers": 6, "execution": [0, 1, 2, 3, 4, 3, 4, 5],
            "core": [3, 4], "window": 128, "index_topk": 2048}
