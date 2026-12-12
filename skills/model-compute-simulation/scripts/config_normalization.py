"""Local HF config normalization for independently installed compute skill.

Alias contract mirrors pipeline model_profiles.normalize_model_config.
"""


def normalize_model_config(raw: dict) -> dict:
    """Flatten public text configs and normalize HF dimension aliases.

    Preserve the wrapper identity as outer_model_type for profile inference.
    Derived shared width is total width, not width per shared expert.
    """
    config = dict(raw)
    for key in ("text_config", "language_config", "llm_config"):
        inner = raw.get(key)
        if isinstance(inner, dict):
            config["outer_model_type"] = raw.get("model_type", "")
            config.update(inner)
            break
    if not config.get("num_hidden_layers"):
        config["num_hidden_layers"] = config.get("num_layers") or len(
            config.get("layers_block_type")
            or config.get("hybrid_override_pattern")
            or []
        )
    if config.get("model_type") in ("gemma4_text", "gemma4_unified_text"):
        config.setdefault("attention_type", "hybrid_swa_gqa")
    if config.get("model_type") in ("qwen4_moe_text", "qwen4_text", "qwen4_exp_text"):
        compressed = config.get("indexer_n_heads") is not None
        config.setdefault(
            "attention_type",
            (
                "hybrid_gated_delta_qsa"
                if compressed
                else "hybrid_gated_delta_gqa_qk_norm"
            ),
        )
        config.setdefault("attn_output_gate", True)
        if config.get("shared_expert_intermediate_size"):
            config.setdefault("num_shared_experts", 1)
    if config.get("model_type") in ("qwen3", "qwen3_moe"):
        # Qwen3 normalizes each Q and K head even without a qk_norm config flag.
        config.setdefault("attention_type", "gqa_qk_norm")
    if config.get("model_type") == "deepseek_v41_text":
        config.setdefault("attention_type", "csa_hca_v41")
    if config.get("model_type") in ("qwen3_5_text", "qwen3_5_moe_text"):
        config.setdefault("attention_type", "hybrid_gated_delta_gqa_qk_norm")
        config.setdefault("attn_output_gate", True)
        if config.get("layer_types") is None:
            interval = config.get("full_attention_interval", 4)
            if not isinstance(interval, int) or interval < 1:
                raise ValueError("full_attention_interval must be a positive integer")
            config["layer_types"] = [
                "full_attention" if i % interval == 0 else "linear_attention"
                for i in range(1, config["num_hidden_layers"] + 1)
            ]
        if (
            config["model_type"] == "qwen3_5_moe_text"
            and (config.get("shared_expert_intermediate_size") or 0) > 0
        ):
            config.setdefault("num_shared_experts", config.get("n_shared_experts", 1))
    has_total_shared_width = "shared_expert_intermediate_size" in config
    aliases = {
        "num_experts": ("n_routed_experts", "num_local_experts", "moe_num_experts"),
        "num_experts_per_tok": (
            "num_experts_per_token",
            "moe_topk",
            "moe_top_k",
            "top_k_experts",
        ),
        "num_shared_experts": ("n_shared_experts",),
        "routed_expert_intermediate_size": (
            "moe_intermediate_size",
            "expert_ffn_hidden_size",
        ),
        "shared_expert_intermediate_size": (
            "shared_intermediate_size",
            "moe_shared_expert_intermediate_size",
            "share_expert_dim",
        ),
    }
    for target, sources in aliases.items():
        if target not in config:
            for source in sources:
                if source in config:
                    config[target] = config[source]
                    break
    if "shared_expert_intermediate_size" not in config and "n_shared_experts" in config:
        config["shared_expert_intermediate_size"] = config.get(
            "moe_intermediate_size", 0
        ) * (config.get("n_shared_experts") or 0)
    linear_cfg = config.get("linear_attn_config") or {}
    for target, source in (
        ("kda_num_heads", "num_heads"),
        ("kda_head_dim", "head_dim"),
        ("kda_short_conv_kernel_size", "short_conv_kernel_size"),
    ):
        if source in linear_cfg:
            config.setdefault(target, linear_cfg[source])
    if "kda_layers" in linear_cfg:
        if config.get("model_type") == "kimi_linear":
            config.setdefault("kda_layers_1_indexed", linear_cfg["kda_layers"])
        else:
            config.setdefault("kda_layers", linear_cfg["kda_layers"])
    # HF Nemotron's explicit shared width is per expert; canonical index
    # entries already carry the total width and must not be multiplied again.
    if not has_total_shared_width and "moe_shared_expert_intermediate_size" in config:
        config["shared_expert_intermediate_size"] = config[
            "moe_shared_expert_intermediate_size"
        ] * (config.get("num_shared_experts") or 0)
    config["moe"] = bool(config.get("moe") or (config.get("num_experts") or 0) > 0)
    config["mhc"] = bool(
        config.get("mhc") or config.get("hc_mult") or config.get("hc_count")
    )
    return config


def profile_name(raw):
    config = normalize_model_config(raw)
    types = {config.get("model_type", ""), config.get("outer_model_type", "")}
    identities = {
        "deepseek_v41": "dsv41",
        "deepseek_v41_text": "dsv41",
        "deepseek_v4": "dsv4_csa_hca",
        "kimi_k3": "kimi_k3",
        "glm5_next": "glm5_next",
        "glm5_next_text": "glm5_next",
        "hy_v4": "hy_v4",
        "nemotron_h": "nemotron_h",
        "qwen4_moe_text": "qwen4_exp",
        "qwen4_text": "qwen4_exp",
        "qwen4_moe": "qwen4_exp",
        "qwen4": "qwen4_exp",
        "qwen4_exp": "qwen4_exp",
        "qwen4_exp_text": "qwen4_exp",
        "glm_moe_dsa": "mla_dsa",
        "deepseek_v32": "mla_dsa",
    }
    if "kv_source_layer_ids" in config:
        return "dsv41"
    if "kimi_linear" in types and config.get("attn_res_block_size"):
        return "kimi_k3"
    for identity, name in identities.items():
        if identity in types:
            return name
    if config.get("compress_ratios"):
        return "dsv4_csa_hca"
    if config.get("index_topk") and config.get("kv_lora_rank"):
        return "mla_dsa"
    if config.get("kv_lora_rank"):
        return "dsv3_mla"
    return "generic_addnorm"
