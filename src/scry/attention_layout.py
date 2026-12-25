# Pure config and tensor layout checks for the X-ray projection loader.

def is_qwen4_moe(cfg, text):
    """Recognize the verified nested Qwen4 layout before any shard reads."""
    pair = cfg.get("model_type"), text.get("model_type")
    if not any(kind in ("qwen4_moe", "qwen4_moe_text") for kind in pair):
        return False
    if pair != ("qwen4_moe", "qwen4_moe_text"):
        raise ValueError("Expected nested qwen4_moe / qwen4_moe_text config")
    if any(c.get(k) for c in (cfg, text) for k in ("quantization", "quantization_config")):
        raise ValueError("Qwen4 scanning requires unpacked floating-point projections")
    if text.get("output_gate_type") != "sigmoid" or text.get("attn_output_gate", True) is not True:
        raise ValueError("Expected Qwen4 per-head sigmoid output gate")
    if not isinstance(text.get("head_dim"), int) or text["head_dim"] <= 0:
        raise ValueError("Qwen4 requires an explicit positive head_dim")
    kinds = text.get("layer_types")
    if (not isinstance(kinds, list) or "full_attention" not in kinds
            or any(k not in ("linear_attention", "full_attention") for k in kinds)):
        raise ValueError("Expected Qwen4 layer_types with full and optional linear attention")
    return True


def check_projection(weight, key, projection, meta):
    """Check raw rows before separating a per-head gate from query channels."""
    width, dim = meta["d_model"], meta["head_dim"]
    query = meta["n_heads"] * dim
    kv = meta["n_kv_heads"] * dim
    expected = {
        "o_proj": (width, query),
        "q_proj": (2 * query if meta["split_gated_q"] else query, width),
        "k_proj": (kv, width),
        "v_proj": (kv, width),
    }[projection]
    if weight.shape != expected:
        raise ValueError(f"{key}: expected {expected}, got {weight.shape}")
    return weight


def qwen4_scope():
    return {
        "analysis": "static full-attention projections only",
        "query_layout": "per-head query then sigmoid gate",
        "excluded": ["output gating", "Q/K normalization", "partial MRoPE", "token indexer",
                     "residual stream mixing", "linear attention", "MoE", "MTP", "vision"],
        "edges": "candidate overlaps between projection spaces",
        "kv_budget": "hypothetical attention-group allocation only",
    }
