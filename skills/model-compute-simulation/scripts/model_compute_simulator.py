#!/usr/bin/env python3
"""Model Compute Simulator — construct architecture, execution flow, tensor dims, FLOPs, MFU.

Usage:
  # List known models
  python3 model_compute_simulator.py --list-models

  # List known GPUs
  python3 model_compute_simulator.py --list-gpus

  # Simulate decode batch=1
  python3 model_compute_simulator.py "DeepSeek-V4-Flash" \
    --batch-size 1 --seq-len 1 --tp 8 --dp 1 --ep 8 --gpu b200 --dtype bf16

  # With MFU
  python3 model_compute_simulator.py "DeepSeek-V4-Flash" \
    --batch-size 1 --seq-len 1 --tp 8 --dp 1 --ep 8 --gpu b200 --dtype bf16 \
    --measured-ms 15.0
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from config_normalization import normalize_model_config, profile_name

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(SCRIPT_DIR, "..", "references")
CONFIG_INDEX = os.path.join(REF_DIR, "model-config-index.json")
GPU_SPECS = os.path.join(REF_DIR, "gpu-specs.json")

# ---------------------------------------------------------------------------
# Alias map — fuzzy match user-facing names to config keys
# ---------------------------------------------------------------------------
ALIAS_MAP = {
    "deepseek-v3": "deepseek-v3",
    "deepseek-v4": "deepseek-v4-flash",
    "deepseek-v4-flash": "deepseek-v4-flash",
    "deepseek-v4-flash-base": "deepseek-v4-flash-base",
    "deepseek-v4-base": "deepseek-v4-flash-base",
    "deepseek-ai/deepseek-v4.1-flash-1017": "deepseek-v4.1-flash",
    "nvidia/deepseek-v4.1-flash-nvfp4": "deepseek-v4.1-flash",
    "nvidia/deepseek-v4.1-flash-1017-nvfp4": "deepseek-v4.1-flash",
    "qwen3-235b": "qwen3-235b-a22b",
    "qwen3-235b-a22b": "qwen3-235b-a22b",
    "kimi-k2": "kimi-k2",
    "kimi-k2.5": "kimi-k2.5",
    "minimax-m2": "minimax-m2",
    "minimax-m3": "minimax-m3",
    "minimax-m3-mxfp8": "minimax-m3",
    "minimaxai/minimax-m3": "minimax-m3",
    "minimaxai/minimax-m3-mxfp8": "minimax-m3",
    "qwen3.6": "qwen3.6-35b-a3b",
    "qwen3.6-35b-a3b": "qwen3.6-35b-a3b",
    "qwen3.6-35b-a3b-fp8": "qwen3.6-35b-a3b",
    "qwen/qwen3.6-35b-a3b-fp8": "qwen3.6-35b-a3b",
    "qwen3.8": "qwen3.8-27b",
    "qwen3.8-27b": "qwen3.8-27b",
    "qwen3.8-27b-fp8": "qwen3.8-27b",
    "qwen/qwen3.8-27b": "qwen3.8-27b",
    "qwen/qwen3.8-27b-fp8": "qwen3.8-27b",
    "qwen4-35b-a3b-fp8": "qwen4-35b-a3b",
    "qwen4-35b-a3b-nvfp4": "qwen4-35b-a3b",
    "qwen/qwen4-35b-a3b-fp8": "qwen4-35b-a3b",
    "qwen/qwen4-35b-a3b-nvfp4": "qwen4-35b-a3b",
    "glm-5": "glm-5",
}

GPU_ALIAS = {
    "h20": "h20",
    "h20-sxm": "h20",
    "h100": "h100-sxm-80gb",
    "h100-sxm": "h100-sxm-80gb",
    "h100-sxm5": "h100-sxm-80gb",
    "h100-80gb": "h100-sxm-80gb",
    "h100-sxm-80gb": "h100-sxm-80gb",
    "nvidia-h100": "h100-sxm-80gb",
    "h200": "h200-sxm-141gb",
    "h200-sxm": "h200-sxm-141gb",
    "h200-141gb": "h200-sxm-141gb",
    "h200-sxm-141gb": "h200-sxm-141gb",
    "nvidia-h200": "h200-sxm-141gb",
    "b200": "b200-sxm-180gb",
    "b200-sxm": "b200-sxm-180gb",
    "b200-180gb": "b200-sxm-180gb",
    "b200-sxm-180gb": "b200-sxm-180gb",
    "nvidia-b200": "b200-sxm-180gb",
    "b300": "b300-sxm-288gb",
    "hgx-b300": "b300-sxm-288gb",
    "rtx-pro-6000": "rtx-pro-6000-blackwell-server",
    "rtx6000-pro": "rtx-pro-6000-blackwell-server",
    "pro6000": "rtx-pro-6000-blackwell-server",
    "gb10": "dgx-spark-gb10",
    "spark": "dgx-spark-gb10",
    "dgx-spark": "dgx-spark-gb10",
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Op:
    name: str
    flops: int  # per-token FLOPs (for one token)
    shape_in: str
    shape_out: str
    category: str  # "attention" | "moe" | "ffn" | "embed" | "residual" | "norm" | "mhc"


@dataclass
class LayerResult:
    layer_idx: int
    ops: List[Op] = field(default_factory=list)
    attention_flops: int = 0
    moe_ffn_flops: int = 0


@dataclass
class SimResult:
    model: str
    config_source: str
    batch_size: int
    seq_len: int
    tp: int
    dp: int
    ep: int
    gpu: str
    dtype: str
    context_len: Optional[int] = None
    all_token_logits: bool = False
    ple_input_flops: int = 0
    epilogue_flops: int = 0
    trace_layer_id: Optional[int] = None
    layers: List[LayerResult] = field(default_factory=list)
    total_flops: int = 0
    embed_flops: int = 0
    measured_ms: Optional[float] = None
    mfu_pct: Optional[float] = None
    per_layer_mfu_pct: Optional[float] = None
    per_op_mfu: list = field(default_factory=list)  # per-operator MFU details
    kernel_ms: Optional[dict] = None  # kernel-category → measured ms mapping
    kernel_flow: Optional[dict] = None  # raw measured kernel-flow evidence
    model_arch: dict = field(default_factory=dict)  # model architecture summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_json_argument(value: str) -> dict:
    """Load a JSON CLI argument from an inline document or ``@file``."""
    if value.startswith("@"):
        return load_json(value[1:])
    return json.loads(value)


def resolve_model(name: str, config_index: dict) -> Optional[dict]:
    key = name.lower().strip().replace(" ", "-")
    key = ALIAS_MAP.get(key, key)
    cfg = config_index.get(key)
    if cfg is None:
        cfg = next(
            (
                v
                for v in config_index.values()
                if v.get("hf_config_source", "").lower() == key
            ),
            None,
        )
    return cfg


def peak_dtype_key(dtype):
    if dtype in ("fp4", "mxfp4", "nvfp4"):
        return "fp4_tflops"
    return "bf16_tflops" if dtype == "bf16" else "fp8_tflops"


def resolve_gpu(name: str, gpu_specs: dict) -> Optional[dict]:
    key = name.lower().strip()
    key = GPU_ALIAS.get(key, key)
    return gpu_specs.get(key)


def normalize_compress_ratios(cfg: dict, n_layers: Optional[int] = None) -> List[int]:
    """Return per-hidden-layer compress ratios with explicit shape checks."""
    ratios = list(cfg.get("compress_ratios") or [])
    if not ratios:
        return []

    n_layers = n_layers or cfg.get("num_hidden_layers")
    if not n_layers:
        return ratios

    if len(ratios) == n_layers:
        return ratios

    nextn_layers = cfg.get("num_nextn_predict_layers", 0) or 0
    if nextn_layers and len(ratios) == n_layers + nextn_layers:
        return ratios[:n_layers]

    raise ValueError(
        "compress_ratios length mismatch: "
        f"got {len(ratios)}, expected num_hidden_layers={n_layers}"
        + (f" or + num_nextn_predict_layers={nextn_layers}" if nextn_layers else "")
    )


def matmul_flops(m, n, k):
    """FLOPs for C = A @ B where A:[m,k], B:[k,n] => 2*m*n*k."""
    return 2 * m * n * k


def fmt_shape(*dims):
    return "[" + "×".join(str(d) for d in dims if d is not None) + "]"


# ---------------------------------------------------------------------------
# Build per-layer ops
# ---------------------------------------------------------------------------
def _layer_moe(cfg, i):
    active = bool(cfg.get("moe")) and i >= cfg.get("first_k_dense_replace", 0)
    if active and cfg.get("model_type") == "qwen3_moe":
        # Transformers counts the stride from layer 1, but the exclusion
        # list uses zero-based layer indices.
        step = cfg.get("decoder_sparse_step", 1)
        if not isinstance(step, int) or isinstance(step, bool) or step < 1:
            raise ValueError("decoder_sparse_step must be a positive integer")
        active = (i + 1) % step == 0 and i not in (cfg.get("mlp_only_layers") or [])
    for key in ("mlp_layer_types", "moe_layer_freq"):
        pattern = cfg.get(key)
        if isinstance(pattern, list):
            value = pattern[i]
            active = active and value not in (0, "dense", "mlp")
        elif isinstance(pattern, int) and pattern > 0:
            active = active and i % pattern == 0
    if cfg.get("moe_layers_enum") is not None:
        active = active and i in cfg["moe_layers_enum"]
    if cfg.get("dense_mlp_idx") is not None:
        active = active and i not in cfg["dense_mlp_idx"]
    return active


def attention_pairs(S, context_len=None, limit=None, group_size=1):
    """Count visible KV groups per query. Decode context includes the current token."""
    end = (context_len or 1) if S == 1 else (context_len or 0) + S

    def cumulative(length):
        # Each complete group count occurs group_size times before the
        # final (possibly capped) count covers the remaining query positions.
        groups = length // group_size
        if limit:
            groups = min(groups, limit)
        return group_size * groups * (groups - 1) // 2 + groups * (
            length - group_size * groups + 1
        )

    return cumulative(end) - cumulative(end - S)


def build_layer_ops(cfg, B, S, tp, ep, compress_ratio=0, layer_idx=0, context_len=None):
    """Public-config operator template; full-model FLOPs before TP/EP estimates.

    Dense attention uses causal pairs; sparse/linear/SSM scalar work is an
    architectural estimate, not an instruction count or benchmark result.
    """
    cfg = normalize_model_config(cfg)
    if min(B, S, tp, ep) < 1:
        raise ValueError("Batch, sequence, and parallelism must be positive")
    if context_len is not None and context_len < (1 if S == 1 else 0):
        raise ValueError(
            "Decode requires a positive KV length; extend requires a nonnegative prefix length"
        )
    H, T = cfg["hidden_size"], B * S
    nh = cfg["num_attention_heads"]
    nk = cfg.get("num_key_value_heads", nh)
    dh = cfg.get("head_dim", H // nh)
    n = cfg["num_hidden_layers"]
    lt = cfg.get("layer_types") or []
    if lt and len(lt) not in (n, n + cfg.get("num_nextn_predict_layers", 0)):
        raise ValueError("layer_types length mismatch")
    typ = lt[layer_idx] if lt else ""
    gemma4 = cfg.get("model_type") in ("gemma4_text", "gemma4_unified_text")
    profile = profile_name(cfg)
    family = cfg.get("attention_type") or "gqa"
    if not cfg.get("attention_type"):
        profile = profile_name(cfg)
        family = {
            "dsv4_csa_hca": "csa_hca",
            "dsv41": "csa_hca_v41",
            "mla_dsa": "mla_dsa",
            "dsv3_mla": "mla",
            "kimi_k3": "hybrid_kda_mla",
            "glm5_next": "hybrid_kda_mla_dsa",
            "nemotron_h": "hybrid_mamba2_gqa",
            "qwen4_exp": "hybrid_gated_delta_qsa",
        }.get(profile, "mla" if cfg.get("kv_lora_rank") else "gqa")
    attn = family
    if family == "hybrid_kda_mla":
        kda_layers = cfg.get("kda_layers_1_indexed", cfg.get("kda_layers", []))
        attn = "kda" if layer_idx + 1 in kda_layers else "mla"
    elif family == "hybrid_kda_mla_dsa":
        attn = (
            "kda"
            if typ == "linear_attention" or layer_idx in cfg.get("kda_layers", [])
            else "mla_dsa"
        )
    elif family in ("hybrid_swa_gqa", "hybrid_swa_gqa_relpos"):
        attn = "gqa_qk_norm"
    elif family == "hybrid_swa_mla":
        attn = "mla"
    elif family == "hybrid_gated_delta_qsa":
        attn = "gated_delta" if typ == "linear_attention" else "qsa"
    elif family in ("hybrid_gated_delta_gqa_qk_norm", "hybrid_gated_delta_gqa"):
        attn = "gated_delta" if typ == "linear_attention" else "gqa_qk_norm"
    elif typ == "linear_attention":
        attn = "gated_delta"
    elif typ == "deepseek_sparse_attention":
        attn = "mla_dsa"
    block = None
    pattern = cfg.get("layers_block_type") or cfg.get("hybrid_override_pattern")
    if family == "hybrid_mamba2_gqa" and pattern:
        block = pattern[layer_idx]
        block = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}.get(
            block, block
        )
        attn = (
            "mamba" if block == "mamba" else "gqa" if block == "attention" else "none"
        )
    is_moe = _layer_moe(cfg, layer_idx)
    if block:
        is_moe = block == "moe"
    # Mistral-7B uses one mask configuration for all decoder layers.
    sliding = typ == "sliding_attention" or (
        not lt and cfg.get("model_type") == "mistral"
    )
    window = cfg.get("sliding_window") if sliding else None
    if typ == "sliding_attention":
        nh = cfg.get("swa_num_attention_heads", nh)
        nk = cfg.get("swa_num_key_value_heads", nk)
        dh = cfg.get("swa_head_dim", dh)
    elif cfg.get("global_head_dim"):
        dh = cfg["global_head_dim"]
        if not gemma4 or cfg.get(
            "attention_k_eq_v", cfg.get("model_type") == "gemma4_unified_text"
        ):
            nk = cfg.get("num_global_key_value_heads") or nk
    if gemma4 and cfg.get("per_layer_config") is not None:
        # Serialized Transformers per-layer overrides supersede the legacy
        # full-attention dimensions (including for layers without an override).
        overrides = cfg["per_layer_config"].get(
            str(layer_idx), cfg["per_layer_config"].get(layer_idx, {})
        )
        dh = overrides.get("head_dim", cfg["head_dim"])
        nk = overrides.get("num_key_value_heads", cfg["num_key_value_heads"])
    pairs = attention_pairs(S, context_len, window)
    ctx = (context_len or 1) if S == 1 else (context_len or 0) + S
    ops = []

    def add(name, flops, din, output_dim, category="attention"):
        ops.append(
            Op(
                name,
                int(flops),
                fmt_shape(B, S, din),
                fmt_shape(B, S, output_dim),
                category,
            )
        )

    def proj(name, din, output_dim, category="attention", rows=T):
        add(name, matmul_flops(rows, output_dim, din), din, output_dim, category)

    if gemma4:
        # Logical text-decoder projections. SGLang may run a wider fused QKV
        # GEMM, including duplicated K=V weights or unused shared-layer outputs.
        if typ not in ("sliding_attention", "full_attention"):
            raise ValueError("Gemma 4 needs an attention type for each decoder layer")
        reuse = layer_idx >= n - cfg.get("num_kv_shared_layers", 0)
        tied_kv = typ == "full_attention" and cfg.get("attention_k_eq_v")
        q_width, kv_width = nh * dh, nk * dh
        add("rmsnorm", 6 * T * H, H, H, "norm")
        proj("q_proj", H, q_width)
        if not reuse:
            proj("kv_proj", H, (1 if tied_kv else 2) * kv_width)
        norm_width = q_width if reuse else q_width + 2 * kv_width
        add(
            "qkv_norm" if not reuse else "q_norm",
            6 * T * norm_width,
            norm_width,
            norm_width,
            "norm",
        )
        add("attn_score", 2 * B * nh * pairs * dh, q_width, ctx)
        add("attn_v", 2 * B * nh * pairs * dh, ctx, q_width)
        proj("o_proj", q_width, H)
        add("post_attention_norm", 6 * T * H, H, H, "norm")
        add("residual_add", T * H, H, H, "residual")
        add("pre_ffn_norm", 6 * T * H, H, H, "norm")
        intermediate = cfg["intermediate_size"] * (
            2 if reuse and cfg.get("use_double_wide_mlp") else 1
        )
        add("ffn_geglu", 6 * T * H * intermediate, H, H, "ffn")
        if cfg.get("enable_moe_block"):
            experts, k = cfg["num_experts"], cfg["num_experts_per_tok"]
            proj("router", H, experts, "moe")
            add("topk", 4 * T * experts, experts, k, "moe")
            add(
                "routed_experts_geglu",
                6 * T * H * k * cfg["routed_expert_intermediate_size"],
                H,
                H,
                "moe",
            )
            # Normalize the router input, expert input and both branch outputs.
            add("moe_branch_norms", 24 * T * H, H, H, "norm")
            add("moe_branch_add", T * H, H, H, "residual")
        add("post_ffn_norm", 6 * T * H, H, H, "norm")
        add("residual_add", T * H, H, H, "residual")
        ple = cfg.get("hidden_size_per_layer_input") or 0
        if ple:
            proj("ple_input_gate", H, ple, "ffn")
            add("ple_gate_mul", T * ple, ple, ple, "ffn")
            proj("ple_projection", ple, H, "ffn")
            add("ple_norm", 6 * T * H, H, H, "norm")
            add("residual_add", T * H, H, H, "residual")
        add("layer_scalar", T * H, H, H, "residual")
        return ops

    qwen_hc = profile == "qwen4_exp" and cfg.get("hc_count") and cfg.get("hc_lowrank")
    if not qwen_hc:
        add("rmsnorm", 6 * T * H, H, H, "norm")
    if attn in ("mla", "mla_dsa", "dsa"):
        qr = cfg.get("q_lora_rank", 0)
        kr = (
            cfg.get("swa_kv_lora_rank", cfg.get("kv_lora_rank", 512))
            if window
            else cfg.get("kv_lora_rank", 512)
        )
        nope = (
            cfg.get("swa_qk_nope_head_dim", cfg.get("qk_nope_head_dim", dh))
            if window
            else cfg.get("qk_nope_head_dim", dh)
        )
        rope = cfg.get("qk_rope_head_dim", 0)
        vd = (
            cfg.get("swa_v_head_dim", cfg.get("v_head_dim", nope))
            if window
            else cfg.get("v_head_dim", nope)
        )
        if qr:
            proj("q_lora_down", H, qr)
            proj("q_lora_up", qr, nh * (nope + rope))
        else:
            proj("q_proj", H, nh * (nope + rope))
        proj("kv_compress", H, kr + rope)
        if attn in ("mla_dsa", "dsa"):
            ih, idim = cfg.get("index_n_heads", 32), cfg.get("index_head_dim", 128)
            index_types = cfg.get("indexer_types")
            if not index_types or index_types[layer_idx] != "shared":
                proj("indexer_proj", qr or H, ih * idim)
                proj("indexer_k_proj", H, idim)
                add(
                    "paged_mqa",
                    2 * B * ih * attention_pairs(S, context_len) * idim,
                    ih * idim,
                    ctx,
                )
                add("indexer_topk", 4 * T * ctx, ctx, cfg.get("index_topk", 2048))
            pairs = attention_pairs(S, context_len, cfg.get("index_topk", 2048))
        if S == 1:
            add("q_absorb_uk", 2 * T * nh * nope * kr, nh * nope, nh * kr)
            add("attn_score", 2 * B * nh * pairs * (kr + rope), nh * (kr + rope), ctx)
            add("attn_v", 2 * B * nh * pairs * kr, ctx, nh * kr)
            add("v_absorb_uv", 2 * T * nh * kr * vd, nh * kr, nh * vd)
        else:
            kv_rows = B * ctx
            proj("kv_expand", kr, nh * (nope + vd), rows=kv_rows)
            add(
                "attn_score",
                2 * B * nh * pairs * (nope + rope),
                nh * (nope + rope),
                ctx,
            )
            add("attn_v", 2 * B * nh * pairs * vd, ctx, nh * vd)
        proj("o_proj", nh * vd, H)
        if cfg.get("gated_mla"):
            proj("mla_output_gate", H, nh)
        if cfg.get("attention_gate_type") or cfg.get("head_wise_attn_gate"):
            proj("attention_gate", H, nh)
    elif attn in ("csa_hca", "csa_hca_v41"):
        qr = cfg.get("q_lora_rank", 0)
        if qr:
            proj("q_lora_down", H, qr)
            proj("q_lora_up", qr, nh * dh)
        else:
            proj("q_proj", H, nh * dh)
        proj("kv_compress", H, nk * dh)
        ratio = compress_ratio
        csa2 = attn == "csa_hca_v41" and ratio in (1, 2)
        kv_src = ratio in (4, 128) or layer_idx in cfg.get("kv_source_layer_ids", [])
        idx_src = ratio == 4 or layer_idx in cfg.get("index_source_layer_ids", [])
        if ratio and kv_src:
            # C4 overlaps two compression windows; V41 ratio 1 has no gate.
            coeff = 4 if ratio == 4 else 1 if ratio == 1 else 2
            proj("compressor_proj", H, coeff * dh)
            if csa2:
                # Index keys are projected from newly completed latent rows.
                groups = ctx // ratio - (ctx - S) // ratio
                idim = cfg.get("index_head_dim", 128)
                ops.append(
                    Op(
                        "indexer_k_proj",
                        matmul_flops(B * groups, idim, dh),
                        fmt_shape(B, groups, dh),
                        fmt_shape(B, groups, idim),
                        "attention",
                    )
                )
        if idx_src:
            ih, idim = cfg.get("index_n_heads", 32), cfg.get("index_head_dim", 128)
            proj("indexer_proj", qr or H, ih * idim)
            proj("indexer_weights_proj", H, ih)
            if ratio == 4:
                proj("indexer_compressor_proj", H, 4 * idim)
                add(
                    "hadamard",
                    T * ih * idim * (idim.bit_length() - 1),
                    ih * idim,
                    ih * idim,
                )
            if csa2:
                indexed = ctx // ratio
                publisher = cfg.get("candidate_source_layer_id")
                if publisher is not None and 0 <= publisher < layer_idx:
                    block_size = cfg.get("candidate_block_size")
                    topk_blocks = cfg.get("candidate_topk_blocks")
                    if (
                        not block_size
                        or block_size < 0
                        or topk_blocks is None
                        or topk_blocks < 0
                    ):
                        raise ValueError(
                            "Active CSA2 candidate selection requires a positive candidate_block_size "
                            "and a nonnegative candidate_topk_blocks in the checkpoint config"
                        )
                    indexed = min(indexed, block_size * topk_blocks)
                indexed_pairs = (
                    B * attention_pairs(S, context_len, indexed, ratio)
                    if indexed
                    else 0
                )
            else:
                compression = ratio or 1
                indexed = (ctx + compression - 1) // compression
                indexed_pairs = T * indexed
            add("paged_mqa", 2 * ih * indexed_pairs * idim, ih * idim, indexed)
            add("indexer_topk", 4 * indexed_pairs, indexed, cfg.get("index_topk", 512))
        win = min(ctx, cfg.get("sliding_window", 128))
        if csa2:
            topk = cfg.get("index_topk", 512)
            effective = win + min(ctx // ratio, topk)
            sparse_pairs = B * (
                attention_pairs(S, context_len, win)
                + attention_pairs(S, context_len, topk, ratio)
            )
        else:
            compressed = (ctx + ratio - 1) // ratio if ratio else 0
            if ratio in (1, 2, 4):
                compressed = min(compressed, cfg.get("index_topk", 512))
            effective = win + compressed
            sparse_pairs = (
                T * effective if ratio else B * attention_pairs(S, context_len, win)
            )
        score_name, value_name = {
            1: ("csa2_attn_score", "csa2_attn_v"),
            2: ("csa2_attn_score", "csa2_attn_v"),
            4: ("c4_attn", "c4_attn_v"),
            128: ("hca_attn_score", "hca_attn_v"),
        }.get(ratio, ("csa_attn_score", "csa_attn_v"))
        add(
            score_name,
            2 * nh * sparse_pairs * dh,
            nh * dh,
            effective,
        )
        add(
            value_name,
            2 * nh * sparse_pairs * dh,
            effective,
            nh * dh,
        )
        groups, rank = cfg.get("o_groups", 1), cfg.get("o_lora_rank", 0)
        if rank:
            proj("o_lora_down", nh * dh // groups, rank, rows=T * groups)
            proj("o_lora_up", groups * rank, H)
        else:
            proj("o_proj", nh * dh, H)
    elif attn in ("gated_delta", "kda"):
        kh = cfg.get("linear_num_key_heads", cfg.get("kda_num_heads", nh))
        vh = cfg.get("linear_num_value_heads", kh)
        kd = cfg.get("linear_key_head_dim", cfg.get("kda_head_dim", 128))
        vd = cfg.get("linear_value_head_dim", kd)
        key, value = kh * kd, vh * vd
        if attn == "kda":
            # K3 has a full-rank output gate; GLM5-next/Kimi Linear use
            # two low-rank gates. Beta is head-wise, not value-channel-wise.
            linear_cfg = cfg.get("linear_attn_config") or {}
            full_gate = linear_cfg.get("use_full_rank_gate", profile == "kimi_k3")
            proj(
                "linear_in_proj_qkvz", H, 2 * key + value + (value if full_gate else 0)
            )
            proj("linear_in_proj_ba", H, vh + kd)
            proj("linear_forget_gate_up", kd, value)
            if not full_gate:
                proj("linear_output_gate_down", H, kd)
                proj("linear_output_gate_up", kd, value)
        else:
            proj("linear_in_proj_qkvz", H, 2 * key + 2 * value)
            proj("linear_in_proj_ba", H, 2 * vh)
        conv = cfg.get(
            "linear_conv_kernel_dim",
            cfg.get(
                "kda_short_conv_kernel_size",
                cfg.get("kda_conv_kernel_dim", cfg.get("conv_kernel", 4)),
            ),
        )
        add(
            "linear_conv1d",
            2 * T * (2 * key + value) * conv,
            2 * key + value,
            2 * key + value,
        )
        add(
            "kda_attention" if attn == "kda" else "gated_delta_attention",
            8 * T * vh * kd * vd,
            key,
            value,
        )
        add("linear_gated_norm", 6 * T * value, value, value)
        proj("linear_out_proj", value, H)
    elif attn == "mamba":
        heads, hd = cfg.get("mamba_num_heads", 128), cfg.get("mamba_head_dim", 64)
        state, groups = cfg.get("ssm_state_size", 128), cfg.get("mamba_n_groups", 8)
        inner = heads * hd
        conv_dim = inner + 2 * groups * state
        proj("mamba_in_proj", H, 2 * inner + 2 * groups * state + heads)
        add(
            "mamba_conv1d",
            2 * T * conv_dim * cfg.get("conv_kernel", 4),
            conv_dim,
            conv_dim,
        )
        add("mamba_ssd_scan", 6 * T * inner * state, conv_dim, inner)
        proj("mamba_out_proj", inner, H)
    elif attn in ("gqa", "gqa_qk_norm", "qsa", "hybrid_mamba2_gqa"):
        proj("q_proj", H, nh * dh)
        # Both families pack a second head-width of gate channels alongside Q.
        model_type = cfg.get("model_type")
        channel_gate = (
            (
                model_type in ("qwen3_5_text", "qwen3_5_moe_text")
                and cfg["attn_output_gate"]
            )
            or profile == "qwen4_exp"
            or (model_type == "minicpm5_moe" and cfg.get("use_gated_attention"))
        )
        if channel_gate:
            proj("attention_gate_proj", H, nh * dh)
        proj("kv_proj", H, (1 if cfg.get("attention_k_eq_v") else 2) * nk * dh)
        if attn == "gqa_qk_norm":
            add("qk_norm", 6 * T * (nh + nk) * dh, (nh + nk) * dh, (nh + nk) * dh)
        sparse = cfg.get("sparse_attention_freq")
        is_sparse = bool(sparse and sparse[layer_idx]) or attn == "qsa"
        if attn == "qsa":
            ratio, budget = cfg["indexer_compress_ratio"], cfg["indexer_budget"]
            if ratio < 2 or budget < ratio or budget % ratio:
                raise ValueError(
                    "QSA needs a positive token budget divisible by its compression ratio"
                )
            ih, idim = cfg["indexer_n_heads"], cfg["indexer_head_dim"]
            proj("sparse_index_qk_proj", H, (ih + cfg["indexer_kv_heads"]) * idim)
            groups = attention_pairs(S, context_len, group_size=ratio)
            add(
                "sparse_index_scores",
                2 * B * ih * groups * idim,
                ih * idim,
                ctx // ratio,
            )
            # Full selected blocks plus the query's uncompressed tail.
            tail = attention_pairs(S, context_len) - ratio * groups
            pairs = (
                ratio * attention_pairs(S, context_len, budget // ratio, ratio) + tail
            )
        elif is_sparse:
            ih = cfg.get(
                "sparse_num_index_heads",
                cfg.get("indexer_n_heads", cfg.get("index_n_heads", 4)),
            )
            idim = cfg.get(
                "sparse_index_dim",
                cfg.get("indexer_head_dim", cfg.get("index_head_dim", 128)),
            )
            disabled = cfg.get("sparse_disable_index_value")
            disable_v = bool(disabled and disabled[layer_idx])
            proj(
                "sparse_index_qk_proj" if disable_v else "sparse_index_qkv_proj",
                H,
                (ih + 1 + (not disable_v)) * idim,
            )
            add(
                "sparse_index_topk",
                2 * B * ih * attention_pairs(S, context_len) * idim,
                ih * idim,
                ctx,
            )
            budget = cfg.get(
                "sparse_topk", cfg.get("indexer_budget", cfg.get("index_topk", 2048))
            )
            pairs = attention_pairs(S, context_len, budget)
        add(
            "sparse_attn_score" if is_sparse else "attn_score",
            2 * B * nh * pairs * dh,
            nh * dh,
            ctx,
        )
        add(
            "sparse_attn_v" if is_sparse else "attn_v",
            2 * B * nh * pairs * dh,
            ctx,
            nh * dh,
        )
        if channel_gate:
            # Count the elementwise multiply; sigmoid instruction cost is backend specific.
            add("attention_gate_mul", T * nh * dh, nh * dh, nh * dh, "attention_gate")
        proj("o_proj", nh * dh, H)
        if cfg.get("head_wise_attn_gate"):
            proj("attention_gate", H, nh)
        if cfg.get("d_rel"):
            add(
                "relative_position_bias",
                2 * B * nh * pairs * cfg["d_rel"],
                nh * cfg["d_rel"],
                ctx,
            )
    elif attn != "none":
        raise ValueError(f"Unknown attention_type: {attn}")
    if not qwen_hc and block not in ("mamba", "attention", "moe", "mlp"):
        add("rmsnorm", 6 * T * H, H, H, "norm")
        add("residual_add", T * H, H, H, "residual")
    if block not in ("mamba", "attention"):
        if is_moe:
            k, experts = cfg["num_experts_per_tok"], cfg["num_experts"]
            if layer_idx < cfg.get("num_hash_layers", 0):
                add("hash_route", 0, H, k, "moe")
            else:
                proj("router", H, experts + cfg.get("zero_expert_num", 0), "moe")
                add("topk", 4 * T * experts, experts, k, "moe")
            latent = (
                cfg.get("routed_expert_hidden_size", cfg.get("moe_latent_size", H)) or H
            )
            if latent != H:
                proj("routed_latent_down", H, latent, "moe")
                if cfg.get("latent_moe_use_norm"):
                    add("latent_rmsnorm", 6 * T * latent, latent, latent, "norm")
            inter = cfg.get("routed_expert_intermediate_size", 0)
            # Zero experts are identity slots; expected nonzero assignments are
            # unavailable without routing evidence, so count k as an upper bound.
            relu2 = cfg.get("mlp_hidden_act") == "relu2"
            add(
                "routed_experts_relu2" if relu2 else "routed_experts_swiglu",
                (4 if relu2 else 6) * T * k * latent * inter,
                k * latent,
                k * latent,
                "moe",
            )
            add(
                "activation",
                (2 if relu2 else 3) * T * k * inter,
                k * inter,
                k * inter,
                "moe",
            )
            if latent != H:
                proj("routed_latent_up", latent, H, "moe")
            shared = cfg.get("shared_expert_intermediate_size", 0)
            if cfg.get("num_shared_experts", 0) and shared:
                add(
                    "shared_experts_relu2" if relu2 else "shared_experts_swiglu",
                    (4 if relu2 else 6) * T * H * shared,
                    H,
                    H,
                    "moe",
                )
                if (
                    cfg.get("model_type") == "qwen3_5_moe_text"
                    or profile == "qwen4_exp"
                ):
                    proj("shared_expert_gate_proj", H, 1, "moe")
                    add("shared_expert_gate_mul", T * H, H, H, "moe")
            if cfg.get("parallel_dense_mlp"):
                add("ffn_swiglu", 6 * T * H * cfg["intermediate_size"], H, H, "ffn")
        else:
            inter = cfg.get("intermediate_size", 4 * H)
            relu2 = cfg.get("mlp_hidden_act") == "relu2"
            add(
                "ffn_relu2" if relu2 else "ffn_swiglu",
                (4 if relu2 else 6) * T * H * inter,
                H,
                H,
                "ffn",
            )
    if not qwen_hc:
        add("residual_add", T * H, H, H, "residual")
    hc = cfg.get("hc_mult", cfg.get("hc_count", 0))
    if qwen_hc:
        # Two GatedResidual sites, each reading and injecting all HC streams.
        # Count the same logical weights even if the backend fuses norm and mix.
        channels, rank = hc * H, cfg["hc_lowrank"]
        add("hc_grouped_norm", 2 * 6 * T * channels, channels, channels, "norm")
        add("hc_mix_down", 2 * matmul_flops(T, rank, channels), channels, rank, "mhc")
        add("hc_mix_up", 2 * matmul_flops(T, channels, rank), rank, channels, "mhc")
        add("hc_mix_reduce", 2 * 2 * T * channels, channels, H, "mhc")
        add("hc_inject_proj", 2 * matmul_flops(T, hc, channels), channels, hc, "mhc")
        add("hc_inject_add", 2 * 2 * T * channels, H, channels, "mhc")
    elif hc:
        if cfg.get("hc_lowrank"):
            rank = cfg["hc_lowrank"]
            add(
                "hc_lowrank_mix",
                4 * T * (hc * H * rank + rank * hc * hc),
                hc * H,
                hc * hc,
                "mhc",
            )
        elif profile_name(cfg) == "hy_v4" or cfg.get("ihc"):
            add("ihc_pre", 4 * T * hc * H * (2 * hc), hc * H, 2 * hc, "mhc")
        else:
            mix = (2 + hc) * hc
            add("mhc_pre_gemm", 4 * T * hc * H * mix, hc * H, mix, "mhc")
            add(
                "mhc_sinkhorn",
                2 * T * cfg.get("hc_sinkhorn_iters", 20) * hc * hc * 4,
                hc * hc,
                hc * hc,
                "mhc",
            )
        add("mhc_post_tilelang", 4 * T * hc * H, hc * H, hc * H, "mhc")
    if cfg.get("attn_res_block_size"):
        bank = min(8, 2 + 2 * layer_idx // cfg["attn_res_block_size"])
        add("attn_res", 8 * T * bank * H + 12 * T * H, bank * H, H, "mhc")
    if profile == "qwen4_exp" and layer_idx + 1 in (cfg.get("ple_layer_ids") or []):
        ple, channels = cfg["ple_embed_dim"], cfg["hc_count"] * H
        proj("ple_key_proj", ple, channels, "ple")
        proj("ple_value_proj", ple, H, "ple")
        add("ple_gate_reduce", 2 * T * channels, channels, cfg["hc_count"], "ple")
        add("ple_value_gate", T * channels, H, channels, "ple")
        add(
            "ple_short_conv",
            2 * T * channels * cfg["ple_conv_kernel_size"],
            channels,
            channels,
            "ple",
        )
    if cfg.get("use_sconv"):
        add("short_conv", 4 * T * H * cfg.get("sconv_kernel_size", 4), H, H)
    if cfg.get("sublayers_per_layer"):
        # LongCat: two attention and dense branches, one shortcut MoE branch.
        attention_ops = [op for op in ops if op.category == "attention"]
        ops.extend(attention_ops)
        add("ffn_swiglu", 12 * T * H * cfg["intermediate_size"], H, H, "ffn")
    return ops


# ---------------------------------------------------------------------------
# Simulate
# ---------------------------------------------------------------------------
def compression_label(ops, ratio):
    if any(op.name == "kv_compress" for op in ops):
        return {
            0: "SWA_ONLY",
            1: "CSA2_R1",
            2: "CSA2_R2",
            4: "CSA_C4",
            128: "HCA_C128",
        }.get(ratio, "")
    return ""


def representative_layer(layers, layer_id=None, compress_ratio=128):
    if layer_id is not None:
        return layers[layer_id]
    return next(
        (layer for layer in layers if layer.compress_ratio == compress_ratio), layers[0]
    )


def simulate(
    cfg: dict,
    model_name: str,
    B: int,
    S: int,
    tp: int,
    dp: int,
    ep: int,
    gpu_name: str,
    dtype: str,
    measured_ms: Optional[float] = None,
    context_len: Optional[int] = None,
    all_token_logits: bool = False,
    trace_layer_id: Optional[int] = None,
) -> SimResult:
    """Run the full simulation."""
    gpu_specs = load_json(GPU_SPECS)
    gpu_info = resolve_gpu(gpu_name, gpu_specs) if gpu_name else None

    cfg = normalize_model_config(cfg)
    n_layers = cfg["num_hidden_layers"]
    H = cfg["hidden_size"]
    V = cfg.get("vocab_size", 0)

    # Embedding
    embed_flops = matmul_flops(B * (S if all_token_logits else 1), H, V) if V > 0 else 0

    # Per-layer (with per-layer compress_ratio)
    compress_ratios = normalize_compress_ratios(cfg, n_layers)

    total_layer_flops = 0
    layers = []
    for i in range(n_layers):
        cr = compress_ratios[i] if compress_ratios and i < len(compress_ratios) else 0
        layer_ops = build_layer_ops(
            cfg, B, S, tp, ep, compress_ratio=cr, layer_idx=i, context_len=context_len
        )
        lr = LayerResult(layer_idx=i)
        lr.compress_ratio = cr
        for op in layer_ops:
            lr.ops.append(op)
            if op.category in ("attention", "attention_gate"):
                lr.attention_flops += op.flops
            elif op.category in ("moe", "ffn"):
                lr.moe_ffn_flops += op.flops
        layer_total = sum(op.flops for op in lr.ops)
        total_layer_flops += layer_total
        layers.append(lr)

    # Final norm/HC head and attention-residual output are pass-level work.
    epilogue = 6 * B * S * H
    hc = cfg.get("hc_mult", cfg.get("hc_count", 0))
    if profile_name(cfg) == "qwen4_exp" and hc and cfg.get("hc_lowrank"):
        # The post-stack mixer only reads the streams. There is no inject.
        channels = hc * H
        epilogue = (
            B * S * (6 * channels + 4 * channels * cfg["hc_lowrank"] + 2 * channels)
        )
    elif hc:
        epilogue += 2 * B * S * hc * H * hc + 2 * B * S * hc * H
    if cfg.get("attn_res_block_size"):
        epilogue += (
            4 * B * S * min(8, 2 + 2 * n_layers // cfg["attn_res_block_size"]) * H
        )
    # PLE projects each input embedding to all decoder layers in one matrix
    # multiply before layer 0. The token-ID embedding lookup has no matmul.
    ple_input_flops = 0
    if cfg.get("model_type") in ("gemma4_text", "gemma4_unified_text"):
        ple = cfg.get("hidden_size_per_layer_input") or 0
        ple_input_flops = matmul_flops(B * S, n_layers * ple, H)
    total_flops = ple_input_flops + embed_flops + total_layer_flops + epilogue

    # Model architecture summary
    model_arch = {
        "num_hidden_layers": n_layers,
        "hidden_size": H,
        "num_attention_heads": cfg.get("num_attention_heads", 0),
        "num_key_value_heads": cfg.get("num_key_value_heads", 0),
        "head_dim": cfg.get("head_dim", H // cfg.get("num_attention_heads", 1)),
        "attention_type": cfg.get("attention_type", "unknown"),
        "moe": cfg.get("moe", False),
        "num_experts": cfg.get("num_experts", 0) if cfg.get("moe", False) else 0,
        "num_experts_per_tok": (
            cfg.get("num_experts_per_tok", 0) if cfg.get("moe", False) else 0
        ),
        "num_shared_experts": (
            cfg.get("num_shared_experts", 0) if cfg.get("moe", False) else 0
        ),
        "mhc": cfg.get("mhc", False),
        "vocab_size": V,
        "q_lora_rank": cfg.get("q_lora_rank", 0),
        "o_lora_rank": cfg.get("o_lora_rank", 0),
    }

    # MFU
    mfu_pct = None
    per_layer_mfu_pct = None
    per_op_mfu = []  # per-operator MFU for single-layer analysis
    if measured_ms is not None and gpu_info is not None:
        dtype_key = peak_dtype_key(dtype)
        peak_tflops = gpu_info.get(dtype_key) or 0
        if not peak_tflops:
            raise ValueError(
                f"No verified dense {dtype} peak for {gpu_name}; MFU unavailable"
            )
        if peak_tflops > 0:
            # Per-GPU FLOPs: attention/shared/MHC split by TP, routed MoE split by EP
            def flops_per_gpu_for_ops(ops_list):
                total = 0
                for op in ops_list:
                    if op.category == "moe" and op.name.startswith("routed_experts"):
                        total += op.flops / ep if ep > 0 else op.flops
                    else:
                        total += op.flops / tp if tp > 0 else op.flops
                return total

            # Overall MFU: measured_ms = total forward pass
            embed_per_gpu = embed_flops / tp if tp > 0 else embed_flops
            # Weight each layer's FLOPs by its compress_ratio
            total_per_gpu = embed_per_gpu + (ple_input_flops + epilogue) / tp
            for lr in layers:
                total_per_gpu += flops_per_gpu_for_ops(lr.ops)
            theoretical_time_s = total_per_gpu / (peak_tflops * 1e12)
            measured_time_s = measured_ms / 1000.0
            mfu_pct = (theoretical_time_s / measured_time_s) * 100.0

            # Per-layer MFU (uniform layer-time assumption)
            avg_layer_per_gpu = total_per_gpu / n_layers if n_layers > 0 else 0
            per_layer_ms = measured_ms / n_layers
            per_layer_mfu_pct = (
                (avg_layer_per_gpu / (peak_tflops * 1e12))
                / (per_layer_ms / 1000.0)
                * 100.0
            )

            repr_layer = (
                representative_layer(layers, trace_layer_id) if layers else None
            )
            if repr_layer is not None:
                l_ops = repr_layer.ops
                layer_total_flops = sum(op.flops for op in l_ops)
                for op in l_ops:
                    if op.category == "moe" and op.name.startswith("routed_experts"):
                        per_gpu = op.flops / ep if ep > 0 else op.flops
                    else:
                        per_gpu = op.flops / tp if tp > 0 else op.flops
                    per_op_mfu.append(
                        {
                            "name": op.name,
                            "flops": op.flops,
                            "flops_per_gpu": per_gpu,
                            "theo_us": per_gpu / (peak_tflops * 1e6),
                            "pct_of_layer": (
                                op.flops / layer_total_flops * 100
                                if layer_total_flops > 0
                                else 0
                            ),
                            "category": op.category,
                            "measured_us": None,  # filled later from --kernel-ms
                        }
                    )

    return SimResult(
        model=model_name,
        config_source=cfg.get("hf_config_source", ""),
        batch_size=B,
        seq_len=S,
        tp=tp,
        dp=dp,
        ep=ep,
        gpu=gpu_name or "",
        dtype=dtype,
        context_len=context_len,
        all_token_logits=all_token_logits,
        ple_input_flops=ple_input_flops,
        epilogue_flops=epilogue,
        trace_layer_id=trace_layer_id,
        layers=layers,
        total_flops=total_flops,
        embed_flops=embed_flops,
        measured_ms=measured_ms,
        mfu_pct=mfu_pct,
        per_layer_mfu_pct=per_layer_mfu_pct,
        per_op_mfu=per_op_mfu,
        kernel_ms=None,
        model_arch=model_arch,
    )


# ---------------------------------------------------------------------------
# Kernel category → operator mapping
# ---------------------------------------------------------------------------
# Maps measured kernel categories to simulator operator categories.
# Used to map kernel durations to per-operator MFU.

KERNEL_TO_OP_CATEGORY = {
    "attention_gate": ["attention_gate"],
    "attention": ["attention"],
    "mla": ["attention"],  # flash_fwd_splitkv_mla
    "moe": ["moe"],  # fused_moe_kernel
    "allreduce": [],  # NCCL — no compute FLOPs
    "hadamard": ["attention"],  # Hadamard transform (part of C128 attention)
    "indexer": ["attention"],  # Indexer cache (part of C128 attention)
    "paged_mqa": ["attention"],  # Paged MQA (hash layer attention)
    "mhc": ["mhc"],  # MHC pre/post
    "gemm_fp8": ["attention", "moe", "mhc", "norm"],  # GEMM spans multiple categories
    "gemm_bf16": ["attention", "moe", "mhc"],
    "rmsnorm": ["norm"],
    "quant": ["norm"],  # FP8 quantization
    "topk": ["moe"],  # TopK routing
    "rope": ["attention"],
    "activation": ["moe"],  # silu_mul in MoE
    "other": [],
    # Aliases from layer_kernel_breakdown.py
    "mla_metadata": ["attention"],
    "mhc_pre_gemm": ["mhc"],
    "mhc_pre_fuse": ["mhc"],
    "mhc_post": ["mhc"],
    "c4_prefill": ["attention"],
    "c128_prefill": ["attention"],
    "moe_gate": ["moe"],
    "moe_align": ["moe"],
    "moe_sort": ["moe"],
    "mla_cache_store": ["attention"],
    "indexer_store": ["attention"],
    "gemm_f32": [],
}


def map_kernel_ms_to_ops(kernel_ms: dict, ops: list, tp: int, ep: int) -> list:
    """Map kernel-category measured durations to per-operator measured durations.

    Strategy: distribute each kernel category's measured time proportionally
    across matching operators based on their FLOPs share.
    """
    op_measured_us = {}
    dense_attention_ops = {"attn_score", "attn_v"}
    for category, duration_ms in kernel_ms.items():
        if duration_ms <= 0:
            continue
        targets = KERNEL_TO_OP_CATEGORY.get(category, [])
        if category == "attention":
            indices = [i for i, op in enumerate(ops) if op.name in dense_attention_ops]
        else:
            indices = [i for i, op in enumerate(ops) if op.category in targets]
            if (
                category in ("gemm_bf16", "gemm_fp8")
                and kernel_ms.get("attention", 0) > 0
            ):
                indices = [i for i in indices if ops[i].name not in dense_attention_ops]
        total = sum(ops[i].flops for i in indices)
        if total:
            for i in indices:
                duration = duration_ms * 1000 * ops[i].flops / total
                op_measured_us[i] = op_measured_us.get(i, 0) + duration
    return op_measured_us


# ---------------------------------------------------------------------------
# Kernel-detail → operator mapping (precise, from --kernel-detail JSON)
# ---------------------------------------------------------------------------
# Maps kernel category (from layer_kernel_breakdown.py --format json)
# to template operator names.
#
# Three types of mapping:
#   - list of op names: direct assignment (kernel time → these ops)
#   - None: generic GEMM, distribute to remaining ops by FLOPs share
#   - empty list: no compute FLOPs (overhead only)

# Kernel categories that internally use fp8 compute even when --dtype bf16 is specified.
# For these kernels, the MFU denominator should use fp8 peak FLOPS (2x bf16).
FP8_INTERNAL_KERNEL_CATEGORIES = {"gemm_fp8"}

KERNEL_DETAIL_DIRECT_MAP = {
    # Fused kernels: directly map to specific operator groups
    "mla": [
        "csa_attn_score",
        "csa_attn_v",
        "csa2_attn_score",
        "csa2_attn_v",
        "hca_attn_score",
        "hca_attn_v",
        "c4_attn",
        "c4_attn_v",
        "attn_score",
        "attn_v",
    ],  # flash attention compute
    "moe": [
        "routed_experts_swiglu",
        "routed_experts_relu2",
        "routed_experts_geglu",
    ],  # fused MoE: gate+up+silu+down
    "mhc_post": ["mhc_post_tilelang"],
    "mhc_pre_gemm": [
        "mhc_pre_gemm",
        "hc_lowrank_mix",
        "hc_mix_down",
        "hc_mix_up",
        "ihc_pre",
    ],
    "mhc_pre_fuse": ["mhc_sinkhorn"],
    "mhc": [
        "mhc_post_tilelang",
        "mhc_pre_gemm",
        "mhc_sinkhorn",
        "hc_lowrank_mix",
        "hc_mix_down",
        "hc_mix_up",
        "hc_mix_reduce",
        "hc_inject_proj",
        "hc_inject_add",
        "ihc_pre",
        "attn_res",
    ],  # fallback
    "mhc_fused": ["mhc_pre_gemm", "mhc_sinkhorn", "mhc_post_tilelang"],
    "mhc_combine": [
        "mhc_post_tilelang",
        "ihc_pre",
        "hc_lowrank_mix",
        "hc_inject_proj",
        "hc_inject_add",
        "attn_res",
    ],
    "hybrid_linear": [
        "kda_attention",
        "gated_delta_attention",
        "linear_conv1d",
        "mamba_ssd_scan",
        "mamba_conv1d",
    ],
    "rmsnorm": ["rmsnorm", "hc_grouped_norm"],
    "topk": ["topk"],
    "moe_gate": ["router"],
    "attention_gate": ["attention_gate_mul"],
    "attention": ["attn_score", "attn_v", "sparse_attn_score", "sparse_attn_v"],
    "qsa_index_prepare": [],  # cache preparation and block expansion, separate from QK score GEMM
    # Direct-match operators (have FLOPs in template)
    "hadamard": ["hadamard"],
    "indexer": [],  # trace kernel is fused_store_indexer_cache only; proj compute is in gemm_bf16
    "paged_mqa": ["paged_mqa"],
    "c4_prefill": ["c4_attn", "c4_attn_v"],
    "c128_prefill": ["hca_attn_score", "hca_attn_v"],
    "rope": ["rope"],
    "quant": ["quant"],
    "activation": ["activation"],
    "mla_cache_store": ["mla_cache_store"],
    # Generic GEMM: distribute by FLOPs to remaining ops
    "gemm_fp8": None,
    "gemm_bf16": None,
    # No compute FLOPs (overhead)
    "allreduce": [],
    "mla_metadata": [],
    "moe_align": [],
    "moe_sort": [],
    "indexer_store": [],
    "gemm_f32": [],
    "radixsort": [],
    "other": [],
}


def identify_attention_gate(detail: dict, ops: list) -> dict:
    """Separate MiniCPM5's named elementwise kernel from its reported category."""
    if not any(op.name == "attention_gate_mul" for op in ops):
        return detail
    rows = detail.get("kernels", [])
    gate_rows = [
        i
        for i, row in enumerate(rows)
        if row.get("name", "").split("::")[-1] == "_attention_gate_kernel"
        and row.get("category", "other") != "attention_gate"
    ]
    if not gate_rows:
        return detail
    summary = {
        name: dict(stats) for name, stats in detail.get("category_summary", {}).items()
    }
    rows = rows.copy()
    gate = summary.setdefault("attention_gate", {"dur_us": 0, "count": 0})
    for i in gate_rows:
        row = rows[i]
        duration = row.get("dur_us", 0)
        prior = summary.get(row.get("category", "other"))
        if prior is not None:
            prior["dur_us"] = max(
                0, prior.get("dur_us", prior.get("dur", 0)) - duration
            )
            prior["count"] = max(0, prior.get("count", 1) - 1)
        gate["dur_us"] = gate.get("dur_us", gate.get("dur", 0)) + duration
        gate["count"] = gate.get("count", 0) + 1
        rows[i] = {**row, "category": "attention_gate"}
    return {**detail, "kernels": rows, "category_summary": summary}


def map_kernel_detail_to_ops(kernel_detail: dict, ops: list, tp: int, ep: int) -> dict:
    """Map per-kernel measured durations to per-operator measured durations.

    This is more precise than map_kernel_ms_to_ops() because:
    1. Direct-match kernels (mla, moe, mhc, rmsnorm, topk) assign time directly
       to their corresponding ops, not proportionally by FLOPs.
    2. Generic GEMM kernels (gemm_fp8, gemm_bf16) only distribute to ops
       NOT already covered by direct-match, reducing FLOPs-proportional error.

    Args:
        kernel_detail: dict from layer_kernel_breakdown --format json output,
                       with 'kernels' list and 'category_summary'.
        ops: list of Op objects from build_layer_ops().
        tp: tensor parallelism.
        ep: expert parallelism.

    Returns:
        dict with:
          op_measured_us: {op_index: measured_us}
          overhead_us: total duration of kernels with no compute FLOPs
          direct_matched: {kernel_category: [op_names]} for info
          gemm_distributed: [op_names] for info
    """
    kernel_detail = identify_attention_gate(kernel_detail, ops)
    durations = {}
    for category, info in kernel_detail.get("category_summary", {}).items():
        duration = info.get("dur_us", info.get("dur", 0))
        if duration > 0:
            durations[category] = duration

    category_indices = {}
    direct_matched = {}
    direct_indices = set()
    for category in durations:
        targets = KERNEL_DETAIL_DIRECT_MAP.get(category)
        if not targets:
            continue
        indices = [i for i, op in enumerate(ops) if op.name in targets]
        if indices:
            category_indices[category] = indices
            direct_indices.update(indices)
            direct_matched[category] = list(dict.fromkeys(ops[i].name for i in indices))

    # First reserve operators with direct evidence. Several GEMM dtypes can
    # contribute to one remaining projection.
    gemm_indices = set()
    for category in ("gemm_fp8", "gemm_bf16"):
        if category not in durations:
            continue
        eligible = {"attention", "mhc", "ffn"}
        if category == "gemm_fp8":
            eligible.update(("moe", "norm"))
        indices = [
            i
            for i, op in enumerate(ops)
            if i not in direct_indices
            and op.category in eligible
            and op.name != "shared_expert_gate_mul"
        ]
        category_indices[category] = indices
        gemm_indices.update(indices)

    op_measured_us = {}
    by_category = {}
    overhead_us = 0.0
    for category, duration in durations.items():
        indices = category_indices.get(category, [])
        if not indices:
            overhead_us += duration
            continue
        total_flops = sum(ops[i].flops for i in indices)
        by_category[category] = {}
        for i in indices:
            share = ops[i].flops / total_flops if total_flops else 1 / len(indices)
            measured = duration * share
            by_category[category][i] = measured
            op_measured_us[i] = op_measured_us.get(i, 0) + measured

    return {
        "op_measured_us": op_measured_us,
        "category_op_us": by_category,
        "overhead_us": overhead_us,
        "direct_matched": direct_matched,
        "gemm_distributed": [ops[i].name for i in sorted(gemm_indices)],
    }


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def fmt_flops(f: int) -> str:
    if f >= 1e12:
        return f"{f / 1e12:.3f} TFLOPs"
    if f >= 1e9:
        return f"{f / 1e9:.3f} GFLOPs"
    if f >= 1e6:
        return f"{f / 1e6:.3f} MFLOPs"
    return f"{f} FLOPs"


def format_text(result: SimResult, skip_compute_flow: bool = False) -> str:
    lines = []

    # ---- 1. Model Architecture Summary ----
    lines.append("=" * 70)
    lines.append("  MODEL ARCHITECTURE")
    lines.append("=" * 70)
    arch = result.model_arch
    lines.append(f"  Model:           {result.model}")
    lines.append(f"  Config source:   {result.config_source}")
    lines.append(f"  Layers:          {arch.get('num_hidden_layers', '?')}")
    lines.append(f"  Hidden size:     {arch.get('hidden_size', '?')}")
    lines.append(
        f"  Attention heads: {arch.get('num_attention_heads', '?')} (KV: {arch.get('num_key_value_heads', '?')})"
    )
    lines.append(f"  Head dim:        {arch.get('head_dim', '?')}")
    lines.append(f"  Attention type:  {arch.get('attention_type', '?')}")
    if arch.get("q_lora_rank", 0) > 0:
        lines.append(f"  Q LoRA rank:     {arch.get('q_lora_rank')}")
        lines.append(f"  O LoRA rank:     {arch.get('o_lora_rank')}")
    if arch.get("moe", False):
        lines.append(
            f"  MoE:             {arch.get('num_experts')} experts, top-{arch.get('num_experts_per_tok')}, {arch.get('num_shared_experts')} shared"
        )
    if arch.get("mhc", False):
        lines.append(f"  MHC:             enabled")
    lines.append(f"  Vocab size:      {arch.get('vocab_size', '?')}")

    # ---- 2. Serving Configuration ----
    lines.append(f"\n{'=' * 70}")
    lines.append(f"  SERVING CONFIGURATION")
    lines.append(f"{'=' * 70}")
    lines.append(
        f"  B={result.batch_size}  S={result.seq_len}  context/prefix={result.context_len}  TP={result.tp}  DP={result.dp}  EP={result.ep}"
    )
    lines.append(f"  GPU={result.gpu}  dtype={result.dtype}")

    # Embedding
    if result.embed_flops > 0:
        lines.append(f"[LM head]  FLOPs: {fmt_flops(result.embed_flops)}")

    # Per-layer (skip when kernel-flow mode — redundant with kernel-flow table)
    if result.layers and not skip_compute_flow:
        l0 = representative_layer(result.layers, result.trace_layer_id)
        repr_idx = l0.layer_idx
        cr_val = getattr(l0, "compress_ratio", 0)
        cr_label = f" (compress_ratio={cr_val})" if cr_val else ""
        type_label = compression_label(l0.ops, cr_val)
        layer_type_str = f" [{type_label}]" if type_label else ""
        lines.append(f"\n--- Layer {repr_idx} (detail){layer_type_str}{cr_label} ---")
        attn_pct = (
            l0.attention_flops / max(1, l0.attention_flops + l0.moe_ffn_flops) * 100
        )
        moe_pct = l0.moe_ffn_flops / max(1, l0.attention_flops + l0.moe_ffn_flops) * 100
        lines.append(
            f"  Attention FLOPs: {fmt_flops(l0.attention_flops)}  ({attn_pct:.1f}%)"
        )
        lines.append(
            f"  MoE/FFN FLOPs:   {fmt_flops(l0.moe_ffn_flops)}  ({moe_pct:.1f}%)"
        )
        lines.append(f"  Per-op sequence:")
        for op in l0.ops:
            lines.append(
                f"    {op.name:30s}  FLOPs: {fmt_flops(op.flops):>16s}  {op.shape_in} -> {op.shape_out}"
            )

        # Summary for remaining layers
        n_layers = len(result.layers)
        if n_layers > 1:
            layer_total = sum(o.flops for o in l0.ops)
            lines.append(f"\n--- Layers 1-{n_layers - 1} (same as Layer 0) ---")
            lines.append(f"  Per-layer FLOPs: {fmt_flops(layer_total)}")

    # Total
    lines.append(f"\n{'='*70}")
    lines.append(f"  TOTAL MODEL FLOPs")
    lines.append(f"{'='*70}")
    lines.append(f"  Total (1 forward pass): {fmt_flops(result.total_flops)}")
    if result.embed_flops > 0:
        lines.append(f"  LM head:               {fmt_flops(result.embed_flops)}")
    lines.append(f"  Pass epilogue:         {fmt_flops(result.epilogue_flops)}")
    lines.append(
        "  Parallelism: uniform TP/EP estimate; replicated/backend-specific ownership is not modeled"
    )
    if result.ple_input_flops:
        lines.append(f"  PLE input projection:  {fmt_flops(result.ple_input_flops)}")
    layer_total = (
        result.total_flops
        - result.embed_flops
        - result.epilogue_flops
        - result.ple_input_flops
    )
    lines.append(f"  Transformer layers:    {fmt_flops(layer_total)}")

    # MFU
    if result.mfu_pct is not None:
        lines.append(f"\n{'='*70}")
        lines.append(f"  MFU ANALYSIS")
        lines.append(f"{'='*70}")
        lines.append(f"  Measured latency: {result.measured_ms:.2f} ms")
        lines.append(f"  Overall MFU:      {result.mfu_pct:.2f}%")
        if result.per_layer_mfu_pct is not None:
            lines.append(f"  Per-layer MFU:    {result.per_layer_mfu_pct:.2f}%")
        # Dominant category
        if result.layers:
            l0 = result.layers[0]
            if l0.moe_ffn_flops > l0.attention_flops:
                lines.append(
                    f"  Dominant: MoE/FFN ({l0.moe_ffn_flops / max(1, l0.attention_flops + l0.moe_ffn_flops) * 100:.1f}%)"
                )
            else:
                lines.append(
                    f"  Dominant: Attention ({l0.attention_flops / max(1, l0.attention_flops + l0.moe_ffn_flops) * 100:.1f}%)"
                )
        if result.mfu_pct < 5:
            lines.append(f"  Note: decode B=1 is memory-bound; low MFU is expected.")

        # Per-operator MFU breakdown with kernel-measured times
        if result.per_op_mfu:
            has_kernel = (
                result.kernel_ms is not None
                or getattr(result, "_kernel_detail_meta", None) is not None
            )
            lines.append(
                f"\n  Per-operator MFU detail (TP={result.tp}, EP={result.ep}):"
            )
            if has_kernel:
                lines.append(
                    f"  {'Op':28s} {'Cat':>6s} {'FLOPs':>14s} {'Per-GPU':>14s} {'Theo(μs)':>10s} {'Meas(μs)':>10s} {'MFU%':>7s} {'Layer%':>8s}"
                )
            else:
                lines.append(
                    f"  {'Op':28s} {'Cat':>6s} {'FLOPs':>14s} {'Per-GPU':>14s} {'Theo(μs)':>10s} {'Layer%':>8s}"
                )
            lines.append(f"  {'-'*90}")
            for op in result.per_op_mfu:
                if (
                    has_kernel
                    and op.get("measured_us") is not None
                    and op["measured_us"] > 0
                ):
                    mfu_op = op["theo_us"] / op["measured_us"] * 100
                    lines.append(
                        f"  {op['name']:28s} {op['category']:>6s} {fmt_flops(op['flops']):>14s} {fmt_flops(op['flops_per_gpu']):>14s} {op['theo_us']:>9.1f} {op['measured_us']:>9.1f} {mfu_op:>6.1f}% {op['pct_of_layer']:>7.1f}%"
                    )
                else:
                    lines.append(
                        f"  {op['name']:28s} {op['category']:>6s} {fmt_flops(op['flops']):>14s} {fmt_flops(op['flops_per_gpu']):>14s} {op['theo_us']:>9.1f} {op['pct_of_layer']:>7.1f}%"
                    )

        # Kernel category mapping explanation
        kdm = getattr(result, "_kernel_detail_meta", None)
        if kdm is not None:
            # Precise kernel-detail mapping
            lines.append(
                f"\n  Kernel-detail → operator mapping (precise, from --kernel-detail):"
            )
            for kcat, op_names in kdm.get("direct_matched", {}).items():
                lines.append(f"    {kcat:20s} → {', '.join(op_names)} (direct)")
            if kdm.get("gemm_distributed"):
                lines.append(
                    f"    {'gemm_fp8/bf16':20s} → {', '.join(kdm['gemm_distributed'])} (FLOPs-proportional)"
                )
            overhead = kdm.get("overhead_us", 0)
            if overhead > 0:
                lines.append(
                    f"    {'overhead':20s} {overhead/1000:8.3f} ms (allreduce/quant/rope/etc.)"
                )
            # Unassigned ops
            if result.per_op_mfu:
                unassigned = [
                    op["name"]
                    for op in result.per_op_mfu
                    if op.get("measured_us") is None
                ]
                if unassigned:
                    lines.append(
                        f"    {'unassigned':20s} {', '.join(unassigned)} (no kernel match)"
                    )
        elif result.kernel_ms:
            lines.append(f"\n  Kernel category → operator mapping:")
            for kcat, dur_ms in sorted(result.kernel_ms.items(), key=lambda x: -x[1]):
                mapped = KERNEL_TO_OP_CATEGORY.get(kcat, [])
                lines.append(
                    f"    {kcat:20s} {dur_ms:8.3f} ms → {', '.join(mapped) if mapped else '(no compute FLOPs)'}"
                )

    # One-line summary
    if result.mfu_pct is not None and result.layers:
        l0 = result.layers[0]
        dom = "MoE" if l0.moe_ffn_flops > l0.attention_flops else "Attn"
        lines.append(
            f"\n  ▸ Summary: MFU={result.mfu_pct:.1f}% | {dom}-dominant | {result.gpu} | TP={result.tp} EP={result.ep}"
        )

    return "\n".join(lines)


def format_kernel_flow(
    kernel_detail: dict,
    ops: list,
    peak_tflops: float,
    tp: int,
    ep: int,
    compress_ratio: int = 0,
    fp8_peak_tflops: float = 0,
) -> str:
    """Format kernel-level MFU table that preserves every kernel row.

    This uses per-kernel timing rows and adds:
    - Mapped Op: which operator this kernel maps to
    - FLOPs: operator's total FLOPs
    - Theo(us): theoretical minimum time
    - MFU%: measured FLOPs utilization
    - shape_in→shape_out: operator tensor dimensions
    """
    lines = []
    kernel_detail = identify_attention_gate(kernel_detail, ops)
    kernels = kernel_detail.get("kernels", [])
    meta = kernel_detail.get("metadata", {})
    mapping = map_kernel_detail_to_ops(kernel_detail, ops, tp, ep)

    # Allocate each operator once, even when two kernel categories share it.
    # The measured duration splits one category across its individual rows.
    category_flops = {}
    for category, measured in mapping["category_op_us"].items():
        allocations = {}
        for i, duration in measured.items():
            if duration <= 0:
                continue
            op = ops[i]
            shards = ep if op.name.startswith("routed_experts") else tp
            allocations[i] = op.flops / shards * duration / mapping["op_measured_us"][i]
        category_flops[category] = allocations

    cat_total_dur = {}
    for row in kernels:
        category = row.get("category", "other")
        cat_total_dur[category] = cat_total_dur.get(category, 0) + row.get("dur_us", 0)

    # Format the kernel-flow table
    total_dur = meta.get("total_dur_us", sum(k.get("dur_us", 0) for k in kernels))
    layer_id = meta.get("layer_id", 0)
    cr = meta.get("compress_ratio", compress_ratio)
    cr_label = f" (compress_ratio={cr})" if cr >= 0 else ""
    type_label = compression_label(ops, cr)
    type_str = f" [{type_label}]" if type_label else ""

    lines.append(f"\n{'=' * 140}")
    lines.append(
        f"  Kernel-Level MFU: Layer {layer_id}{type_str}{cr_label}"
        f"  —  {total_dur:.0f}us ({total_dur/1000:.2f}ms), {len(kernels)} kernels"
    )
    lines.append(f"{'=' * 140}")

    # Header
    lines.append(
        f"  {'#':>3s} {'Half':>4s} {'Category':<16s} {'Simplified Name':<42s}"
        f" {'dur(us)':>8s} {'%':>5s} {'Mapped Op':<24s}"
        f" {'FLOPs':>10s} {'Theo(us)':>9s} {'MFU%':>7s} {'shape_in→out':<22s}"
    )
    lines.append(f"  {'-' * 138}")

    for i, k in enumerate(kernels):
        name = k.get("simplified_name", k.get("name", ""))
        cat_key = k.get("category", "other")
        half = k.get("half", "?")
        dur_us = k.get("dur_us", 0)
        pct = dur_us / total_dur * 100 if total_dur > 0 else 0

        # Truncate name
        if len(name) > 42:
            name = name[:39] + "..."

        allocations = category_flops.get(cat_key, {})
        total_allocated = sum(allocations.values())
        if total_allocated > 0 and cat_total_dur[cat_key] > 0:
            ranked = sorted(allocations, key=allocations.get, reverse=True)
            primary = ops[ranked[0]]
            if len(ranked) == 1:
                mapped_name = primary.name
            else:
                mapped_name = "+".join(
                    f"{ops[i].name}({100 * allocations[i] / total_allocated:.0f}%)"
                    for i in ranked[:2]
                )
            if len(mapped_name) > 24:
                mapped_name = mapped_name[:21] + "..."
            kernel_flops = total_allocated * dur_us / cat_total_dur[cat_key]
            # Use fp8 peak for kernels known to compute internally in fp8
            effective_peak = (
                fp8_peak_tflops
                if cat_key in FP8_INTERNAL_KERNEL_CATEGORIES and fp8_peak_tflops > 0
                else peak_tflops
            )
            kernel_theo_us = (
                kernel_flops / (effective_peak * 1e6) if effective_peak > 0 else 0
            )
            mfu = (
                (kernel_theo_us / dur_us * 100)
                if (dur_us > 0 and kernel_theo_us > 0)
                else None
            )
            flops_str = fmt_flops_short(int(kernel_flops))
            theo_str = f"{kernel_theo_us:.1f}"
            mfu_str = f"{mfu:.1f}%" if mfu is not None else "N/A"
            # Add fp8 indicator for kernels using fp8 peak
            if cat_key in FP8_INTERNAL_KERNEL_CATEGORIES and fp8_peak_tflops > 0:
                mfu_str = f"{mfu:.1f}%⁸" if mfu is not None else "N/A"
            shape_str = f"{primary.shape_in}→{primary.shape_out}"
            if len(shape_str) > 22:
                shape_str = shape_str[:19] + "..."
        else:
            mapped_name = "—"
            flops_str = "—"
            theo_str = "—"
            mfu_str = "N/A"
            shape_str = "—"

        lines.append(
            f"  {i:>3d} {half:>4s} {cat_key:<16s} {name:<42s}"
            f" {dur_us:>7.1f} {pct:>4.1f}% {mapped_name:<24s}"
            f" {flops_str:>10s} {theo_str:>9s} {mfu_str:>7s} {shape_str:<22s}"
        )

    return "\n".join(lines)


def fmt_flops_short(f: int) -> str:
    """Compact FLOPs formatting for table cells."""
    if f >= 1e12:
        return f"{f / 1e12:.1f}T"
    if f >= 1e9:
        return f"{f / 1e9:.1f}G"
    if f >= 1e6:
        return f"{f / 1e6:.1f}M"
    if f >= 1e3:
        return f"{f / 1e3:.1f}K"
    return str(f)


def format_json(result: SimResult) -> str:
    # Without trace evidence or an MFU table keep the original first-layer view.
    layer = None
    if result.layers:
        layer = (
            representative_layer(result.layers, result.trace_layer_id)
            if result.trace_layer_id is not None or result.per_op_mfu
            else result.layers[0]
        )
    data = {
        "model": result.model,
        "config_source": result.config_source,
        "batch_size": result.batch_size,
        "seq_len": result.seq_len,
        "context_len": result.context_len,
        "all_token_logits": result.all_token_logits,
        **(
            {"ple_input_projection_flops": result.ple_input_flops}
            if result.ple_input_flops
            else {}
        ),
        "epilogue_flops": result.epilogue_flops,
        "tp": result.tp,
        "dp": result.dp,
        "ep": result.ep,
        "gpu": result.gpu,
        "dtype": result.dtype,
        "total_flops": result.total_flops,
        "embed_flops": result.embed_flops,
        "layer_template_id": layer.layer_idx if layer is not None else None,
        "layer_template": (
            [
                {
                    "name": op.name,
                    "flops": op.flops,
                    "shape_in": op.shape_in,
                    "shape_out": op.shape_out,
                    "category": op.category,
                }
                for op in layer.ops
            ]
            if layer is not None
            else []
        ),
        "num_layers": len(result.layers),
        "measured_ms": result.measured_ms,
        "mfu_pct": result.mfu_pct,
        "per_layer_mfu_pct": result.per_layer_mfu_pct,
        "per_op_mfu": result.per_op_mfu if result.per_op_mfu else [],
        "kernel_flow": result.kernel_flow,
        "model_arch": result.model_arch,
        "compute_assumptions": [
            "Architecture template; sparse/linear/SSM scalar work is estimated",
            "Uniform TP/EP division; replicated and backend-specific operator ownership is not modeled",
        ],
    }
    return json.dumps(data, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Model Compute Simulator")
    parser.add_argument("model", nargs="?", help="Model name (e.g. DeepSeek-V4-Flash)")
    parser.add_argument(
        "--list-models", action="store_true", help="List known model IDs"
    )
    parser.add_argument("--list-gpus", action="store_true", help="List known GPU types")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument(
        "--seq-len", type=int, default=1, help="Sequence length (1 for decode)"
    )
    parser.add_argument("--config", type=Path, help="Public or local model config.json")
    parser.add_argument(
        "--layer",
        type=int,
        help="Zero-based decoder layer to report; total FLOPs still cover the entire stack",
    )
    parser.add_argument(
        "--context-len",
        type=int,
        default=None,
        help="Total KV length for decode; prefix KV length for extend",
    )
    parser.add_argument("--all-token-logits", action="store_true")
    parser.add_argument("--tp", type=int, default=8, help="Tensor parallelism")
    parser.add_argument("--dp", type=int, default=1, help="Data parallelism")
    parser.add_argument("--ep", type=int, default=8, help="Expert parallelism")
    parser.add_argument("--gpu", default="h20", help="GPU type")
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp8", "mxfp8", "fp4", "mxfp4", "nvfp4"],
        help="Data type",
    )
    parser.add_argument(
        "--measured-ms",
        type=float,
        default=None,
        help="Measured forward-pass latency (ms)",
    )
    parser.add_argument(
        "--per-layer-ms",
        type=float,
        default=None,
        help="Measured per-layer latency (ms); overrides --measured-ms for per-layer MFU",
    )
    parser.add_argument(
        "--kernel-ms",
        default=None,
        help="JSON object mapping kernel categories to measured ms",
    )
    parser.add_argument(
        "--kernel-detail",
        default=None,
        help="JSON string or @file path with per-kernel detail for precise per-operator MFU",
    )
    parser.add_argument(
        "--kernel-flow",
        default=None,
        help="JSON string or @file path with per-kernel detail; produces kernel-level MFU table preserving all kernel rows",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        default="text",
        choices=["text", "json"],
        help="Output format",
    )

    args = parser.parse_args()

    config_index = load_json(CONFIG_INDEX)
    for key, value in config_index.items():
        ALIAS_MAP[value.get("hf_config_source", key).lower()] = key
    gpu_specs = load_json(GPU_SPECS)

    if args.list_models:
        print("Known model IDs:")
        for key, val in config_index.items():
            aliases = [k for k, v in ALIAS_MAP.items() if v == key and k != key]
            alias_str = f"  (aliases: {', '.join(aliases)})" if aliases else ""
            print(f"  {key}: {val['display_name']}{alias_str}")
        return

    if args.list_gpus:
        print("Known GPU types:")
        for key, val in gpu_specs.items():
            aliases = [k for k, v in GPU_ALIAS.items() if v == key and k != key]
            alias_str = f"  (aliases: {', '.join(aliases)})" if aliases else ""
            print(
                f"  {key}: {val['display_name']}  BF16={val['bf16_tflops'] if val['bf16_tflops'] is not None else 'unknown'} TFLOPS{alias_str}"
            )
        return

    if not args.model and not args.config:
        parser.error(
            "model name is required (use --list-models to see available models)"
        )

    cfg = (
        normalize_model_config(load_json(args.config))
        if args.config
        else resolve_model(args.model, config_index)
    )
    if args.config and not args.model:
        args.model = cfg.get("model_type", args.config.stem)
    print(
        f"Assumptions: B={args.batch_size}, S={args.seq_len}, KV/prefix={args.context_len}, TP={args.tp}, DP={args.dp}, EP={args.ep}, GPU={args.gpu}, dtype={args.dtype}. Sparse/SSM work and zero-expert top-k are estimates; LM head uses last-token logits unless --all-token-logits.",
        file=sys.stderr,
    )
    if args.context_len is not None and args.context_len < (
        1 if args.seq_len == 1 else 0
    ):
        parser.error(
            "Decode requires a positive KV length; extend requires a nonnegative prefix length"
        )
    if cfg is None:
        print(
            f"Error: model '{args.model}' not found in config index.", file=sys.stderr
        )
        print(f"Use --list-models to see available models.", file=sys.stderr)
        sys.exit(1)

    specific_timing_inputs = [
        args.per_layer_ms is not None,
        args.kernel_ms is not None,
        args.kernel_detail is not None,
        args.kernel_flow is not None,
    ]
    if sum(specific_timing_inputs) > 1:
        parser.error(
            "choose only one of --per-layer-ms, --kernel-ms, "
            "--kernel-detail, or --kernel-flow"
        )

    measured_ms = args.measured_ms
    kernel_ms = None
    kernel_detail = None
    kernel_flow_detail = None
    kernel_detail_result = None  # result from map_kernel_detail_to_ops
    n_layers = cfg.get("num_hidden_layers", 1)

    try:
        if args.kernel_flow is not None:
            kernel_flow_detail = load_json_argument(args.kernel_flow)
            if measured_ms is None:
                raise ValueError(
                    "--kernel-flow requires --measured-ms wall-clock latency; kernel-duration sums are not elapsed time"
                )
        elif args.kernel_detail is not None:
            kernel_detail = load_json_argument(args.kernel_detail)
            if measured_ms is None:
                raise ValueError(
                    "--kernel-detail requires --measured-ms wall-clock latency; kernel-duration sums are not elapsed time"
                )
        elif args.kernel_ms is not None:
            kernel_ms = json.loads(args.kernel_ms)
            layer_measured = sum(float(value) for value in kernel_ms.values())
            if layer_measured <= 0:
                raise ValueError("--kernel-ms durations must sum to a positive value")
            if measured_ms is None:
                raise ValueError(
                    "--kernel-ms requires --measured-ms wall-clock latency; kernel-duration sums are not elapsed time"
                )
        elif args.per_layer_ms is not None:
            if args.per_layer_ms <= 0:
                raise ValueError("--per-layer-ms must be positive")
            measured_ms = args.per_layer_ms * n_layers
        if measured_ms is not None and measured_ms <= 0:
            raise ValueError("--measured-ms must be positive")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    detail = kernel_flow_detail or kernel_detail or {}
    trace_layer_id = detail.get("metadata", {}).get("layer_id")
    if trace_layer_id is not None and (
        type(trace_layer_id) is not int or not 0 <= trace_layer_id < n_layers
    ):
        parser.error(f"trace metadata.layer_id must be an integer in [0, {n_layers})")

    if args.layer is not None:
        if not 0 <= args.layer < n_layers:
            parser.error(f"--layer must be in [0, {n_layers})")
        if trace_layer_id is not None and trace_layer_id != args.layer:
            parser.error("--layer disagrees with trace metadata.layer_id")
        trace_layer_id = args.layer

    # Legacy flow reports sometimes supply only a compression ratio. Resolve it
    # once so the JSON, per-op estimates and text kernel table use the same layer.
    if trace_layer_id is None and kernel_flow_detail is not None:
        ratio = detail.get("metadata", {}).get("compress_ratio", 0)
        ratios = normalize_compress_ratios(cfg, n_layers)
        trace_layer_id = next(
            (i for i, value in enumerate(ratios) if value == ratio), 0
        )

    result = simulate(
        cfg,
        args.model,
        args.batch_size,
        args.seq_len,
        args.tp,
        args.dp,
        args.ep,
        args.gpu,
        args.dtype,
        measured_ms,
        context_len=args.context_len,
        all_token_logits=args.all_token_logits,
        trace_layer_id=trace_layer_id,
    )
    # If per-layer-ms was used, show the per-layer measured time in output
    if args.per_layer_ms is not None:
        result.measured_ms = measured_ms  # total
        result._per_layer_measured_ms = args.per_layer_ms

    # If kernel-detail was provided, map measured durations to per-operator (precise)
    if kernel_flow_detail is not None:
        result.kernel_flow = kernel_flow_detail
    elif kernel_detail is not None:
        result.kernel_detail = kernel_detail
        if result.layers and result.per_op_mfu:
            repr_layer = representative_layer(result.layers, trace_layer_id)
            kernel_detail_result = map_kernel_detail_to_ops(
                kernel_detail, repr_layer.ops, args.tp, args.ep
            )
            for i, measured_us in kernel_detail_result["op_measured_us"].items():
                result.per_op_mfu[i]["measured_us"] = measured_us
            result._kernel_detail_meta = kernel_detail_result
    elif kernel_ms is not None:
        result.kernel_ms = kernel_ms
        if result.layers and result.per_op_mfu:
            repr_layer = representative_layer(result.layers, trace_layer_id)
            op_measured = map_kernel_ms_to_ops(
                kernel_ms, repr_layer.ops, args.tp, args.ep
            )
            for i, measured_us in op_measured.items():
                result.per_op_mfu[i]["measured_us"] = measured_us

    if args.fmt == "json":
        print(format_json(result))
        return
    else:
        print(format_text(result, skip_compute_flow=kernel_flow_detail is not None))

    # Kernel-flow output (appended after the main output)
    # When kernel-flow is used, skip the per-op static template in format_text
    if kernel_flow_detail is not None:
        # Find the representative layer matching the kernel detail
        cr_meta = kernel_flow_detail.get("metadata", {}).get("compress_ratio", 0)
        repr_layer = (
            representative_layer(result.layers, trace_layer_id, cr_meta)
            if result.layers
            else None
        )

        if repr_layer is not None:
            gpu_info = resolve_gpu(args.gpu, gpu_specs) if args.gpu else None
            peak_tflops = 0
            fp8_peak_tflops = 0
            if gpu_info:
                dtype_key = peak_dtype_key(args.dtype)
                peak_tflops = gpu_info.get(dtype_key) or 0
                fp8_peak_tflops = gpu_info.get("fp8_tflops") or 0

            print(
                format_kernel_flow(
                    kernel_flow_detail,
                    repr_layer.ops,
                    peak_tflops,
                    args.tp,
                    args.ep,
                    compress_ratio=cr_meta,
                    fp8_peak_tflops=fp8_peak_tflops,
                )
            )


if __name__ == "__main__":
    main()
