#!/usr/bin/env python3
"""Rebuild model PR history docs from framework git traces.

Covers SGLang, vLLM, TensorRT-LLM and TokenSpeed. The script uses current
framework worktrees as the source of truth:

* `git ls-tree` at the frozen revision + per-model path filters select implementation-related files.
* `git log --name-only` on those files finds merged PR numbers that actually
  modified the model surface.
* GitHub's PR and files APIs provide the final diff metadata and short patch
  snippets used in the dossier cards.

It also preserves explicitly cited PRs that already existed in the skill or
history docs, because open PRs and still-relevant review tracks may not be
reachable from current `main`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
COMMON_ROOT = ROOT.parent
FRAMEWORK_ROOTS = {
    "sglang": Path(
        os.environ.get(
            "SGLANG_PR_HISTORY_ROOT",
            str(COMMON_ROOT / "_worktrees" / "sglang-pr-history"),
        )
    ),
    "vllm": Path(
        os.environ.get(
            "VLLM_PR_HISTORY_ROOT",
            str(COMMON_ROOT / "_worktrees" / "vllm-pr-history"),
        )
    ),
    "tensorrt_llm": Path(
        os.environ.get(
            "TRTLLM_PR_HISTORY_ROOT",
            str(COMMON_ROOT / "_worktrees" / "trtllm-pr-history"),
        )
    ),
    "tokenspeed": Path(
        os.environ.get(
            "TOKENSPEED_PR_HISTORY_ROOT",
            str(COMMON_ROOT / "_worktrees" / "tokenspeed-pr-history"),
        )
    ),
}
REPOS = {
    "sglang": "sgl-project/sglang",
    "vllm": "vllm-project/vllm",
    "tensorrt_llm": "NVIDIA/TensorRT-LLM",
    "tokenspeed": "lightseekorg/tokenspeed",
}
FRAMEWORK_TITLES = {
    "sglang": "SGLang",
    "vllm": "vLLM",
    "tensorrt_llm": "TensorRT-LLM",
    "tokenspeed": "TokenSpeed",
}
HISTORY_ROOT = ROOT / "model-pr-optimization-history"
CACHE_PATH = Path(os.environ.get("MODEL_PR_HISTORY_CACHE", "/tmp/model_pr_history_git_trace_cache_v4.json"))
TODAY = date.today().isoformat()

DIFFUSION_MODELS = {"ltx23-hq", "qwen-image", "z-image-turbo"}

MODEL_TITLES = {
    "alpamayo2": "Alpamayo 2",
    "beam": "Reflection Beam",
    "cosmos3": "Cosmos 3",
    "ergo": "Amazon Ergo",
    "ernie55": "ERNIE 5.5 Flash",
    "flint": "Flint",
    "gigachat": "GigaChat 3.5/4",
    "granite": "IBM Granite",
    "intern-s2": "Intern-S2 Preview/Mobius",
    "iquest": "IQuest Q1/LoopCoder",
    "laguna": "Laguna",
    "lfm": "LiquidAI LFM2/LFM3",
    "llama": "Llama",
    "minicpm": "MiniCPM / MiniCPM-V / MiniCPM-o",
    "mistral-large-4": "Mistral Large 4",
    "modernbert": "ModernBERT",
    "muse-glimmer": "Muse Glimmer",
    "muse-spark": "Muse Spark",
    "nemotron-decision": "Nemotron 3.5 Decision",
    "nemotron-shortcut": "Nemotron Shortcut",
    "paddleocr-vl": "PaddleOCR-VL",
    "shieldgemma2": "ShieldGemma 2",
    "step5": "Step5",
    "unlimited-ocr": "Unlimited-OCR / Unlimited-OCR v2",
    "xing4": "Xing 4.0",
    "deepseek-ocr": "DeepSeek OCR",
    "deepseek-ocr-2": "DeepSeek OCR 2",
    "deepseek-v3-r1": "DeepSeek V3/R1",
    "deepseek-v31": "DeepSeek V3.1",
    "deepseek-v32": "DeepSeek V3.2",
    "deepseek-v4": "DeepSeek V4",
    "deepseek-v41": "DeepSeek V4.1",
    "dots3": "dots3 (dots.note)",
    "ernie45": "ERNIE 4.5",
    "exaone4": "EXAONE 4/4.5/K-EXAONE",
    "gemma4": "Gemma 4",
    "glm-vlm-ocr": "GLM VLM/OCR",
    "glm45": "GLM-4.5",
    "glm46-glm47": "GLM-4.6/4.7",
    "glm5-glm51": "GLM-5 Series (5/5.1/5.2/5.3-Flash)",
    "gpt-oss": "GPT-OSS",
    "hunyuan3-preview": "Hunyuan3 Preview",
    "hunyuan4": "Hunyuan V4 (Hy4)",
    "inkling": "Inkling",
    "intern-s1": "Intern-S1",
    "internvl35": "InternVL 3.5",
    "jina-reranker-m0": "Jina Reranker M0",
    "kimi": "Kimi K2/K2.5/K3/Linear/VL",
    "ling25": "Ling 2.5",
    "ling3": "Ling 3.0 (BailingMoeV3)",
    "llada21": "LLaDA 2.1",
    "llama31": "Llama 3.1",
    "llama33-70b": "Llama 3.3 70B",
    "llama4": "Llama 4",
    "longcat-flash": "LongCat-Flash",
    "mimo-v2-flash": "MiMo V2 Flash",
    "minimax": "MiniMax M2/M3 Series",
    "mistral-small-4": "Mistral Small 4",
    "mixtral-quark-int4fp8-moe": "Mixtral Quark INT4/FP8 MoE",
    "moss-vl": "MOSS-VL",
    "nemotron-super": "Nemotron Super",
    "qwen-vlm-omni-asr": "Qwen VLM/Omni/ASR",
    "qwen3-coder": "Qwen3 Coder",
    "qwen3-core": "Qwen3 Core",
    "qwen3-next": "Qwen3 Next",
    "qwen35": "Qwen3.5",
    "qwen36": "Qwen3.6",
    "qwen38": "Qwen3.8",
    "phi4-reasoning-vision": "Phi-4-reasoning-vision-15B",
    "qwen4": "Qwen4-35B-A3B release and serving protocols",
    "qwen4-exp": "Qwen4-Exp (Qwen3.8-Flash-Next)",
    "ring25": "Ring 2.5",
    "step35": "Step 3.5",
    "step37": "Step 3.7",
}

FRAMEWORK_MODEL_ORDER = {
    "sglang": [
        "beam",
        "ernie55",
        "flint",
        "gigachat",
        "granite",
        "intern-s2",
        "iquest",
        "lfm",
        "minicpm",
        "modernbert",
        "muse-glimmer",
        "muse-spark",
        "paddleocr-vl",
        "unlimited-ocr",
        "xing4",
        "deepseek-ocr",
        "deepseek-ocr-2",
        "deepseek-v3-r1",
        "deepseek-v31",
        "deepseek-v32",
        "deepseek-v4",
        "deepseek-v41",
        "dots3",
        "ernie45",
        "exaone4",
        "gemma4",
        "glm-vlm-ocr",
        "glm45",
        "glm46-glm47",
        "glm5-glm51",
        "gpt-oss",
        "hunyuan3-preview",
        "hunyuan4",
        "inkling",
        "intern-s1",
        "internvl35",
        "kimi",
        "ling25",
        "ling3",
        "llada21",
        "llama31",
        "llama4",
        "longcat-flash",
        "mimo-v2-flash",
        "minimax",
        "mistral-large-4",
        "mistral-small-4",
        "mixtral-quark-int4fp8-moe",
        "moss-vl",
        "nemotron-decision",
        "nemotron-super",
        "qwen-vlm-omni-asr",
        "qwen3-coder",
        "qwen3-core",
        "qwen3-next",
        "qwen35",
        "qwen36",
        "qwen38",
        "qwen4",
        "qwen4-exp",
        "ring25",
        "step35",
        "step37",
    ],
    "vllm": [
        "alpamayo2",
        "beam",
        "ergo",
        "flint",
        "granite",
        "intern-s2",
        "iquest",
        "lfm",
        "minicpm",
        "mistral-large-4",
        "modernbert",
        "muse-glimmer",
        "muse-spark",
        "nemotron-shortcut",
        "paddleocr-vl",
        "shieldgemma2",
        "step5",
        "unlimited-ocr",
        "deepseek-ocr",
        "deepseek-ocr-2",
        "deepseek-v3-r1",
        "deepseek-v31",
        "deepseek-v32",
        "deepseek-v4",
        "deepseek-v41",
        "dots3",
        "ernie45",
        "exaone4",
        "gemma4",
        "glm-vlm-ocr",
        "glm45",
        "glm46-glm47",
        "glm5-glm51",
        "gpt-oss",
        "hunyuan3-preview",
        "hunyuan4",
        "inkling",
        "intern-s1",
        "internvl35",
        "jina-reranker-m0",
        "kimi",
        "ling25",
        "ling3",
        "llama31",
        "llama33-70b",
        "llama4",
        "longcat-flash",
        "mimo-v2-flash",
        "minimax",
        "mistral-small-4",
        "mixtral-quark-int4fp8-moe",
        "nemotron-super",
        "qwen-vlm-omni-asr",
        "qwen3-coder",
        "qwen3-core",
        "qwen3-next",
        "qwen35",
        "qwen36",
        "phi4-reasoning-vision",
        "qwen4",
        "qwen4-exp",
        "ring25",
        "step35",
        "step37",
    ],
    "tensorrt_llm": [
        "beam",
        "cosmos3",
        "deepseek-v41",
        "inkling",
        "laguna",
        "minicpm",
        "mistral-large-4",
        "muse-spark",
        "qwen-vlm-omni-asr",
        "deepseek-v3-r1",
        "deepseek-v32",
        "deepseek-v4",
        "exaone4",
        "gemma4",
        "glm5-glm51",
        "gpt-oss",
        "kimi",
        "minimax",
        "nemotron-super",
        "qwen3-core",
        "qwen3-next",
        "qwen35",
        "qwen4-exp",
        "step37",
    ],
    "tokenspeed": [
        "beam",
        "deepseek-v32",
        "dots3",
        "llama",
        "muse-spark",
        "deepseek-v3-r1",
        "deepseek-v4",
        "deepseek-v41",
        "glm5-glm51",
        "gpt-oss",
        "inkling",
        "kimi",
        "longcat-flash",
        "minimax",
        "nemotron-super",
        "qwen-vlm-omni-asr",
        "qwen3-core",
        "qwen35",
        "qwen4",
        "qwen4-exp",
    ],
}

MODEL_ORDER = sorted(
    {model for models in FRAMEWORK_MODEL_ORDER.values() for model in models}
)

# The filters intentionally start from implementation-adjacent files: model
# wrappers, configs, processors, parsers, attention/kernel hooks, and the
# model-specific docs/tests that usually ship in the same support PR.
MODEL_FILTERS: dict[str, dict[str, dict[str, list[str]]]] = {
    "sglang": {
        "beam": {"include": ["*/models/beam.py", "*/configs/beam.py", "*/model_overrides/beam.py", "*beam_fused*", "*beam_decode_gemv*", "*test_beam_10*"], "exclude": []},
        "ernie55": {"include": ["*ernie55*", "*ernie-5.5*", "*ernie_5_5*"], "exclude": []},
        "flint": {"include": ["*flint*"], "exclude": []},
        "gigachat": {"include": ["*gigachat*", "*giga_chat*"], "exclude": []},
        "granite": {"include": ["*granite*"], "exclude": []},
        "intern-s2": {"include": ["*interns2*", "*intern-s2*", "*intern_s2*"], "exclude": []},
        "iquest": {"include": ["*iquest*"], "exclude": []},
        "lfm": {"include": ["*lfm2*", "*lfm3*", "*lfm-2*", "*lfm-3*", "*lfm_short_conv.py"], "exclude": []},
        "minicpm": {"include": ["*minicpm*", "*mini-cpm*"], "exclude": []},
        "modernbert": {"include": ["*modernbert*", "*modern_bert*"], "exclude": []},
        "muse-glimmer": {"include": ["*muse_glimmer*", "*muse-glimmer*", "*museglimmer*"], "exclude": []},
        "muse-spark": {"include": ["*muse_spark*", "*muse-spark*", "*musespark*"], "exclude": []},
        "nemotron-decision": {"include": ["*nemotron*decision*"], "exclude": []},
        "paddleocr-vl": {"include": ["*paddleocr_vl*", "*paddleocr-vl*", "*paddleocrvl*"], "exclude": []},
        "unlimited-ocr": {"include": ["*unlimited_ocr*", "*unlimited-ocr*"], "exclude": []},
        "xing4": {"include": ["*xing4_0*", "*xing4.0*"], "exclude": []},
        "deepseek-ocr": {
            "include": ["*deepseek_ocr*", "*deepseek-ocr*", "*DeepSeek-OCR*"],
            "exclude": ["*deepseek-ocr-2*", "*deepseek-ocr-v2*", "*ocr2*"],
        },
        "deepseek-ocr-2": {
            "include": ["*deepseek_ocr*", "*deepseek-ocr-2*", "*deepseek-ocr-v2*", "*ocr2*"],
            "exclude": [],
        },
        "deepseek-v3-r1": {
            "include": [
                "*deepseek_v2*",
                "*deepseek_common*",
                "*deepseekv3*",
                "*deepseek-v3*",
                "*deepseek-r1*",
                "*deepseek_r1*",
                "*nsa*",
            ],
            "exclude": ["*deepseek-v3.1*", "*deepseek-v3.2*", "*deepseek_v4*", "*deepseek-v4*"],
        },
        "deepseek-v31": {
            "include": [
                "*deepseek_v2*",
                "*deepseekv31*",
                "*deepseek-v3.1*",
                "*deepseek_v31*",
                "*deepseek_common*",
            ],
            "exclude": ["*deepseek-v3.2*", "*deepseek_v4*", "*deepseek-v4*"],
        },
        "deepseek-v32": {
            "include": [
                "*deepseek_v2*",
                "*deepseekv32*",
                "*deepseek-v3.2*",
                "*deepseek_v32*",
                "*encoding_dsv32*",
                "*nsa*",
                "*deepseek_common*",
            ],
            "exclude": ["*deepseek_v4*", "*deepseek-v4*"],
        },
        "deepseek-v4": {"include": [
            "*deepseek_v4*", "*deepseek-v4*", "*/attention/dsv4/*", "*test_dsv4_*",
            "test/registered/unit/disaggregation/test_decode_request_state_clear_order.py",
        ], "exclude": []},
        # DSV4.1 shares the V4 model files; subject hints keep V4.1-specific PRs.
        "deepseek-v41": {
            "include": [
                "*deepseek_v41*",
                "*deepseek-v4.1*",
                "*dsv41*",
                "*deepseek_v4*",
                "*deepseek-v4*",
                "*deepseekv41*",
                "test/registered/unit/entrypoints/openai/test_serving_deepseek_recipe.py",
            ],
            "exclude": [],
        },
        "dots3": {"include": ["*dots3*", "*dots.note*", "*dots-note*"], "exclude": []},
        "ernie45": {"include": ["*ernie4*", "*ernie45*", "*ernie_4_5*", "*ernie-4.5*"], "exclude": []},
        "exaone4": {"include": ["*exaone4*", "*exaone_moe*", "*exaone-4*", "*k-exaone*"], "exclude": []},
        "gemma4": {"include": ["*gemma4*"], "exclude": []},
        "glm-vlm-ocr": {"include": ["*glm_ocr*", "*glm-ocr*", "*glm4v*", "*glm-vlm*", "*glm_vlm*"], "exclude": []},
        "glm45": {"include": ["*glm4_moe*", "*glm-4.5*", "*glm45*"], "exclude": ["*glm47*", "*glm-4.7*", "*glm5*"]},
        "glm46-glm47": {"include": ["*glm47*", "*glm4_moe*", "*glm-4.6*", "*glm-4.7*"], "exclude": ["*glm5*"]},
        "glm5-glm51": {"include": [
            "*glm5*",
            "*glm-5*",
            "*glm51*",
            "*glm-5.1*",
            "*glm53*",
            "*glm-5.3*",
            "python/sglang/srt/multimodal/exact_gpu_image_preprocess.py",
            "python/sglang/kernels/ops/gemm/dsv3_fused_a_gemm.py",
            "python/sglang/srt/hf_transformers/common.py",
        ], "exclude": []},
        "gpt-oss": {"include": ["*gpt_oss*", "*gpt-oss*"], "exclude": []},
        "hunyuan3-preview": {
            "include": ["*hunyuan3-preview*", "*hunyuan3_preview*", "*hy3_preview*", "*hunyuan_detector*", "*hy3*"],
            "exclude": ["*hunyuan3d*", "*diffusion*", "*image_generation*"],
        },
        "hunyuan4": {"include": [
            "*hunyuan_v4*",
            "*hunyuan-v4*",
            "*hy_v4*",
            "*hy4*",
            "*triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=*.json",
        ], "exclude": ["*hunyuan3d*", "*diffusion*"]},
        "inkling": {"include": ["*inkling*"], "exclude": []},
        "intern-s1": {"include": ["*interns1*", "*intern-s1*", "*internlm_detector*"], "exclude": []},
        "internvl35": {"include": ["*internvl*", "*intern_vit*", "*internvl35*", "*internvl3.5*"], "exclude": ["*interns1*"]},
        "kimi": {"include": [
            "*kimi*",
            "*moonvit*",
            "python/sglang/srt/model_executor/model_runner.py",
            "python/sglang/kernels/ops/attention/attn_res_hip.py",
            "python/sglang/srt/layers/attention/dsa/dsa_indexer_hip.py",
            "python/sglang/srt/kernel_plugins/nvidia/binding.py",
        ], "exclude": []},
        "ling25": {
            "include": ["*ling-2.5*", "*ling_2_5*", "*ling-25*", "*ling25*", "*bailing_moe_linear.py", "*bailing_linear_attn.py"],
            "exclude": ["*lingbot*", "*diffusion*"],
        },
        "ling3": {
            "include": ["*bailing_moe_v3*", "*bailing_mm_v3*", "*ling-3*", "*ling_3*", "*ling3*"],
            "exclude": ["*lingbot*", "*diffusion*"],
        },
        "llada21": {"include": ["*llada2*", "*llada-2.1*", "*llada-21*"], "exclude": []},
        "llama31": {
            "include": ["*llama3.1*", "*llama31*", "*llama3_1*", "*llama-3.1*"],
            "exclude": ["*llama3.3*", "*llama33*", "*llama4*", "*mllama4*"],
        },
        "llama33-70b": {
            "include": ["*llama3.3*", "*llama33*", "*llama-3.3*"],
            "exclude": ["*llama4*", "*mllama4*"],
        },
        "llama4": {"include": ["*llama4*", "*mllama4*"], "exclude": []},
        "longcat-flash": {"include": ["*longcat*"], "exclude": ["*diffusion*", "*longcat_video*", "*longcat-video*", "*longcat_image*"]},
        "mimo-v2-flash": {"include": ["*mimo*", "*mimo_v2_flash*"], "exclude": []},
        "minimax": {"include": [
            "*minimax*",
            "test/registered/unit/disaggregation/test_mooncake_transfer_batching.py",
            "python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py",
            "python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py",
        ], "exclude": []},
        "mistral-large-4": {"include": ["*mistral_large_4*", "*mistral-large-4*"], "exclude": []},
        "mistral-small-4": {"include": ["*mistral*", "*ministral*"], "exclude": ["*mistral_large_4*", "*mistral-large-4*"]},
        "mixtral-quark-int4fp8-moe": {"include": ["*mixtral*", "*quark*"], "exclude": []},
        "moss-vl": {"include": ["*moss_vl*", "*moss-vl*"], "exclude": []},
        "nemotron-super": {"include": [
            "*nemotron*",
            "python/sglang/kernels/ops/attention/fla/fused_recurrent.py",
            "test/registered/kernels/ops/attention/test_fused_verify_triton_gdn.py",
        ], "exclude": ["*nemotron*decision*"]},
        "qwen-vlm-omni-asr": {
            "include": [
                "*qwen2_vl*",
                "*qwen2_5_vl*",
                "*qwen3_vl*",
                "*qwen3_omni*",
                "*qwen3_asr*",
                "*qwen2_audio*",
                "*qwen_vl*",
                "*omni*",
                "*glmasr*",
            ],
            "exclude": ["*qwen-image*", "*qwen_image*", "*diffusion*"],
        },
        "qwen3-coder": {"include": ["*qwen3_coder*", "*qwen3-coder*", "*qwen3coder*", "rust/*/qwen_coder.rs", "*/models/qwen3_moe.py"], "exclude": []},
        "qwen3-core": {"include": ["*qwen3.py", "*qwen3_moe.py", "*qwen3_moe_mtp.py", "*qwen3-deployment*", "*Qwen3.mdx"], "exclude": ["*qwen3_next*", "*qwen3_5*", "*qwen35*", "*qwen36*", "*qwen38*", "*qwen3.8*", "*qwen3_8*", "*qwen3_vl*", "*qwen3_omni*", "*qwen3_asr*", "*qwen3-coder*", "*qwen-image*", "*diffusion*"]},
        "qwen3-next": {"include": ["*qwen3_next*"], "exclude": []},
        "qwen35": {"include": ["*qwen3_5*", "*qwen35*", "*qwen3.5*", "*qwen3-5*",
            "test/registered/unit/layers/attention/test_flashinfer_multi_item_scoring.py"], "exclude": ["*qwen38*", "*qwen3.8*"]},
        "qwen36": {
            "include": ["*qwen36*", "*qwen3.6*", "*qwen3_6*"],
            "exclude": [],
        },
        "qwen38": {
            "include": ["*qwen38*", "*qwen3.8*", "*qwen3_8*", "*Qwen3.8*"],
            "exclude": ["*qwen3-8b*", "*qwen3_8b*", "*qwen3.8b*"],
        },
        "qwen4": {
            "include": [
                "docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx",
                "docs/src/snippets/configs/Qwen/qwen4.jsx",
                "test/registered/unit/configs/test_qwen4_config.py",
                "test/registered/unit/parser/test_qwen4_content_format.py",
                "python/sglang/srt/function_call/qwen4_detector.py",
            ],
        },
        "qwen4-exp": {"include": ["*qwen4_exp*", "*qwen4-exp*", "*qwen4exp*"], "exclude": []},
        "ring25": {
            "include": ["*ring-2.5*", "*ring_2_5*", "*ring-25*", "*ring25*", "*bailing_moe_linear.py", "*bailing_linear_attn.py"],
            "exclude": ["*diffusion*", "*ring_sp*"],
        },
        "step35": {"include": ["*step3p5*", "*step-3.5*", "*step35*", "*step3_5*"], "exclude": []},
        "step37": {"include": ["*step3p7*", "*step-3.7*", "*step37*", "*step3_7*"], "exclude": []},
    },
    "vllm": {
        "alpamayo2": {"include": ["*alpamayo2*", "*alpamayo-2*"], "exclude": []},
        "beam": {"include": ["*/models/beam/*", "*/configs/beam.py", "*/parser/beam.py", "*/parsers/beam*", "*beam_reasoning_parser*", "*beam_tool_parser*", "*/beam/allreduce_norm.cu", "*reflection/beam-*"], "exclude": []},
        "ergo": {"include": ["*/models/ergo/*", "*/ergo.py", "*ergo_engine*", "*/Amazon-FMR/Ergo.yaml"], "exclude": []},
        "flint": {"include": ["*/models/flint/*", "*flint*"], "exclude": []},
        "granite": {"include": ["*granite*"], "exclude": []},
        "intern-s2": {"include": ["*interns2*", "*intern-s2*", "*intern_s2*"], "exclude": []},
        "iquest": {"include": ["*iquest*"], "exclude": []},
        "lfm": {"include": ["*lfm2*", "*lfm3*"], "exclude": []},
        "minicpm": {"include": ["*minicpm*", "*mini-cpm*"], "exclude": []},
        "mistral-large-4": {"include": ["*mistral_large4*", "*mistral-large-4*", "*mistral_large_4*"], "exclude": []},
        "modernbert": {"include": ["*modernbert*", "*modern_bert*"], "exclude": []},
        "muse-glimmer": {"include": ["*muse_glimmer*", "*muse-glimmer*"], "exclude": []},
        "muse-spark": {"include": ["*muse_spark*", "*muse-spark*"], "exclude": []},
        "nemotron-shortcut": {"include": ["*nemotron_shortcut*", "*nemotron-shortcut*"], "exclude": []},
        "paddleocr-vl": {"include": ["*paddleocr_vl*", "*paddleocr-vl*"], "exclude": []},
        "shieldgemma2": {"include": ["*shieldgemma2*", "*shieldgemma-2*"], "exclude": []},
        "step5": {"include": ["*step5*", "*step-5*"], "exclude": []},
        "unlimited-ocr": {"include": ["*unlimited_ocr*", "*unlimited-ocr*"], "exclude": []},
        "deepseek-ocr": {
            "include": ["*deepseek_ocr*", "*deepseek-ocr*", "*template_deepseek_ocr*"],
            "exclude": ["*deepseek_ocr2*", "*deepseek-ocr-2*", "*ocr2*"],
        },
        "deepseek-ocr-2": {"include": ["*deepseek_ocr2*", "*deepseek-ocr-2*", "*ocr2*"], "exclude": ["*unlimited_ocr*", "*unlimited-ocr*"]},
        "deepseek-v3-r1": {
            "include": ["*deepseek_v2*", "*deepseek_mtp*", "*deepseekv3*", "*deepseek-v3*", "*deepseek-r1*", "*deepseek_r1*"],
            "exclude": ["*deepseek-v3.1*", "*deepseek-v3.2*", "*deepseek_v4*", "*deepseek-v4*", "*deepseek_ocr*"],
        },
        "deepseek-v31": {
            "include": ["*deepseek_v2*", "*deepseek_mtp*", "*deepseekv31*", "*deepseek-v3.1*", "*deepseek_v31*"],
            "exclude": ["*deepseek-v3.2*", "*deepseek_v4*", "*deepseek-v4*", "*deepseek_ocr*"],
        },
        "deepseek-v32": {
            "include": ["*deepseek_v2*", "*deepseek_mtp*", "*deepseekv32*", "*deepseek-v3.2*", "*deepseek_v32*", "*dsv32*"],
            "exclude": ["*deepseek_v4*", "*deepseek-v4*", "*deepseek_ocr*"],
        },
        "deepseek-v4": {"include": ["*deepseek_v4*", "*deepseek-v4*"], "exclude": ["*deepseek_ocr*"]},
        "deepseek-v41": {
            "include": ["*deepseek_v41*", "*deepseek-v4.1*", "*dsv41*", "*deepseek_v4*", "*deepseek-v4*"],
            "exclude": ["*deepseek_ocr*"],
        },
        "dots3": {"include": ["*dots3*", "*dots.note*", "*dots-note*"], "exclude": []},
        "ernie45": {"include": ["*ernie45*", "*ernie_4_5*", "*ernie-4.5*", "*ernie_mtp*"], "exclude": []},
        "exaone4": {"include": ["*exaone4*", "*exaone_moe*", "*exaone-4*", "*k-exaone*"], "exclude": []},
        "gemma4": {"include": ["*gemma4*"], "exclude": []},
        "glm-vlm-ocr": {"include": ["*glm_ocr*", "*glm-ocr*", "*glm4v*", "*glm4_1v*", "*glm_vlm*", "*glm-vlm*"], "exclude": []},
        "glm45": {"include": ["*glm4_moe*", "*glm-4.5*", "*glm45*"], "exclude": ["*glm47*", "*glm5*"]},
        "glm46-glm47": {"include": ["*glm47*", "*glm4_moe*", "*glm-4.6*", "*glm-4.7*"], "exclude": ["*glm5*"]},
        "glm5-glm51": {"include": ["*glm5*", "*glm-5*", "*glm51*", "*glm-5.1*", "*glm53*", "*glm-5.3*"], "exclude": []},
        "gpt-oss": {"include": ["*gpt_oss*", "*gpt-oss*"], "exclude": []},
        "hunyuan3-preview": {"include": ["*hy_v3*", "*hunyuan3*", "*hunyuan3-preview*"], "exclude": ["*hunyuan3d*", "*diffusion*"]},
        "hunyuan4": {"include": ["*hy_v4*", "*hunyuan_v4*", "*hunyuan-v4*", "*hy4*"], "exclude": ["*hunyuan3d*", "*diffusion*"]},
        "inkling": {"include": ["*inkling*"], "exclude": []},
        "intern-s1": {"include": ["*interns1*", "*intern-s1*", "*internlm2*", "*internlm*"], "exclude": ["*internvl*"]},
        "internvl35": {"include": ["*internvl*", "*intern_vit*", "*internvl35*", "*internvl3.5*"], "exclude": ["*interns1*"]},
        "jina-reranker-m0": {
            "include": ["*jina*", "*reranker*"],
            "exclude": ["*qwen3_reranker*", "*bge-reranker*"],
        },
        "kimi": {"include": [
            "*kimi*", "*moonvit*",
            "vllm/model_executor/layers/mamba/ops/gather_initial_states.py",
        ], "exclude": []},
        "ling25": {
            "include": ["*ling-2.5*", "*ling_2_5*", "*ling-25*", "*ling25*", "*bailing_moe_linear.py", "*bailing_linear_attn.py"],
            "exclude": [],
        },
        "ling3": {
            "include": ["*bailing_moe_v3*", "*ling-3*", "*ling_3*", "*ling3*"],
            "exclude": ["*lingbot*", "*diffusion*"],
        },
        "llada21": {"include": ["*llada2*", "*llada-2.1*", "*llada-21*"], "exclude": []},
        "llama31": {
            "include": ["*llama3.1*", "*llama31*", "*llama3_1*", "*llama-3.1*"],
            "exclude": ["*llama3.3*", "*llama33*", "*llama4*", "*mllama4*"],
        },
        "llama33-70b": {
            "include": ["*llama3.3*", "*llama33*", "*llama-3.3*"],
            "exclude": ["*llama4*", "*mllama4*"],
        },
        "llama4": {"include": ["*llama4*", "*mllama4*"], "exclude": []},
        "longcat-flash": {"include": ["*longcat*"], "exclude": ["*diffusion*", "*longcat_video*", "*longcat-video*", "*longcat_image*"]},
        "mimo-v2-flash": {"include": ["*mimo*", "*mimo_v2_flash*"], "exclude": []},
        "minimax": {"include": ["*minimax*"], "exclude": []},
        "mistral-small-4": {"include": ["*mistral*", "*ministral*"], "exclude": ["*mistral_large4*", "*mistral-large-4*", "*mistral_large_4*"]},
        "mixtral-quark-int4fp8-moe": {"include": ["*mixtral*", "*quark*"], "exclude": []},
        "nemotron-super": {"include": ["*nemotron*", "*jet_nemotron*", "*nano_nemotron*"], "exclude": ["*nemotron_shortcut*", "*nemotron-shortcut*"]},
        "qwen-vlm-omni-asr": {
            "include": [
                "*qwen2_vl*",
                "*qwen2_5_vl*",
                "*qwen3_vl*",
                "*qwen3_omni*",
                "*qwen3_asr*",
                "*qwen2_audio*",
                "*qwen_vl*",
                "*omni*",
                "*glmasr*",
            ],
            "exclude": ["*qwen-image*", "*qwen_image*", "*diffusion*"],
        },
        "qwen3-coder": {"include": ["*qwen3_coder*", "*qwen3-coder*", "*qwen3coder*", "rust/*/qwen_coder.rs", "*/models/qwen3_moe.py"], "exclude": []},
        "qwen3-core": {"include": ["*qwen3.py", "*qwen3_moe.py", "*qwen3_moe_mtp.py", "*qwen3_dflash.py", "*qwen3-deployment*", "*Qwen3.mdx"], "exclude": ["*qwen3_next*", "*qwen3_5*", "*qwen35*", "*qwen36*", "*qwen38*", "*qwen3.8*", "*qwen3_8*", "*qwen3_vl*", "*qwen3_omni*", "*qwen3_asr*", "*qwen3-coder*", "*qwen-image*", "*diffusion*"]},
        "qwen3-next": {"include": ["*qwen3_next*"], "exclude": []},
        "qwen35": {"include": ["*qwen3_5*", "*qwen35*", "*qwen3.5*", "*qwen3-5*"], "exclude": ["*qwen38*", "*qwen3.8*"]},
        "qwen36": {
            "include": ["*qwen36*", "*qwen3.6*", "*qwen3_6*"],
            "exclude": [],
        },
        "qwen38": {
            "include": ["*qwen38*", "*qwen3.8*", "*qwen3_8*", "*Qwen3.8*"],
            "exclude": ["*qwen3-8b*", "*qwen3_8b*", "*qwen3.8b*"],
        },
        "phi4-reasoning-vision": {"include": ["vllm/model_executor/models/phi4siglip.py"], "exclude": []},
        "qwen4": {
            "include": [
                "recipes/models/Qwen/Qwen4-35B-A3B.yaml",
                "vllm/parser/qwen4.py",
                "vllm/renderers/qwen4.py",
                "tests/renderers/test_qwen4.py",
            ],
        },
        "qwen4-exp": {"include": ["*qwen4_exp*", "*qwen4-exp*", "*qwen4exp*"], "exclude": []},
        "ring25": {
            "include": ["*ring-2.5*", "*ring_2_5*", "*ring-25*", "*ring25*", "*bailing_moe_linear.py", "*bailing_linear_attn.py"],
            "exclude": [],
        },
        "step35": {"include": ["*step3p5*", "*step-3.5*", "*step35*", "*step3_5*", "*step3_text*", "*step3_vl*"], "exclude": []},
        "step37": {"include": ["*step3p7*", "*step-3.7*", "*step37*", "*step3_7*"], "exclude": []},
    },
    "tensorrt_llm": {
        "beam": {"include": [
            "*/models/beam/*",
            "*/checkpoints/beam/*",
            "*/configs/beam.py",
            "*/curated/beam-*.yaml",
            "*deployment-guide-for-beam-*",
            "*/defs/beam/*",
            "*/beam_component_qa.py",
            "*/test_beam_reasoning_parser.py",
            "*/test_beam_structured_output.py",
            "*/test_beam_baseline_accuracy_gate.py",
            "tensorrt_llm/serve/extensions/beam.py",
            "tests/integration/defs/accuracy/modeling_v2/beam/*",
        ], "exclude": []},
        "cosmos3": {"include": ["*cosmos3*", "*cosmos-3*", "*cosmos_3*"], "exclude": []},
        "deepseek-v41": {"include": ["*deepseekv41*", "*deepseek_v41*", "*deepseek-v4.1*", "*deepseekv4.1*", "*dspark_v41*", "*dsv41*"], "exclude": []},
        "inkling": {"include": ["*inkling*"], "exclude": []},
        "laguna": {"include": ["*laguna*"], "exclude": []},
        "minicpm": {"include": ["*minicpm*", "*mini-cpm*"], "exclude": []},
        "mistral-large-4": {"include": ["*mistral_large4*", "*mistral_large_4*", "*mistral-large-4*"], "exclude": []},
        "muse-spark": {"include": ["*muse_spark*", "*musespark*", "*muse-spark*"], "exclude": []},
        "qwen-vlm-omni-asr": {"include": ["*qwen2vl*", "*qwen2_5_vl*", "*qwen3vl*", "*qwen3_vl*", "*qwen3-vl*", "*qwen2-vl*", "*qwen2.5-vl*"], "exclude": []},
        "deepseek-v3-r1": {
            "include": ["*deepseekv3*", "*deepseek_v3*", "*deepseek-v3*", "*deepseek-r1*", "*deepseek_r1*", "*dsv3*"],
            "exclude": ["*deepseek-v3.2*", "*deepseek_v32*", "*deepseekv4*", "*deepseek_v4*", "*deepseek-v4*"],
        },
        "deepseek-v32": {
            "include": ["*deepseekv3*", "*deepseek_v3*", "*deepseek-v3.2*", "*deepseek_v32*", "*dsv32*"],
            "exclude": ["*deepseekv4*", "*deepseek_v4*", "*deepseek-v4*"],
        },
        "deepseek-v4": {"include": [
            "*deepseekv4*",
            "*deepseek_v4*",
            "*deepseek-v4*",
            "*dsv4_*",
            "*policy_dsv4.py",
            "*dsv4constants.h",
            "*fmhadsv4epiloguefusiontest.cpp",
        ], "exclude": []},
        "exaone4": {"include": ["*exaone4*", "*exaone_moe*", "*exaone-4*", "*k-exaone*"], "exclude": []},
        "gemma4": {"include": ["*gemma4*"], "exclude": []},
        "glm5-glm51": {"include": ["*glm5*", "*glm-5*", "*glm_moe_dsa*", "*glm53*"], "exclude": []},
        "gpt-oss": {"include": ["*gpt_oss*", "*gpt-oss*", "*gptoss*"], "exclude": []},
        "kimi": {"include": ["*kimi*", "*moonvit*"], "exclude": []},
        "minimax": {"include": ["*minimax*"], "exclude": []},
        "nemotron-super": {"include": ["*nemotron*"], "exclude": []},
        "qwen3-core": {
            "include": ["*modeling_qwen3.py", "*modeling_qwen3_moe.py", "*qwen3_moe*", "*test_modeling_qwen3.py", "*qwen3-on-trtllm*"],
            "exclude": ["*qwen3_next*", "*qwen3_5*", "*qwen3vl*", "*qwen3_vl*", "*qwen3-next*"],
        },
        "qwen3-next": {"include": ["*qwen3_next*", "*qwen3-next*"], "exclude": []},
        "qwen35": {"include": ["*qwen3_5*", "*qwen35*", "*qwen3.5*", "*qwen3-5*"], "exclude": []},
        "qwen4-exp": {"include": ["*qwen4_exp*", "*qwen4-exp*", "*qwen4exp*"], "exclude": []},
        "step37": {"include": ["*step3p7*", "*step-3.7*", "*step37*", "*step3_7*"], "exclude": []},
    },
    "tokenspeed": {
        "beam": {"include": ["*/models/beam.py", "*/models/beam_*.py", "*/beam_config.py", "*/test_beam_*.py", "*/recipes/beam.md"], "exclude": []},
        "deepseek-v32": {"include": ["*deepseek_v32*", "*deepseek-v3.2*", "*dsv32*"], "exclude": []},
        "dots3": {"include": ["*dots3*", "*dots_note*", "*dots-note*"], "exclude": []},
        "llama": {"include": ["*/models/llama.py", "*/models/llama_eagle*.py", "*/test_llama_eagle*.py"], "exclude": []},
        "muse-spark": {"include": [
            "*muse_spark*",
            "*musespark*",
            "*muse-spark*",
            "test/runtime/distributed/test_muse_owned_projections.py",
            "tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_moetail_gfx950.py",
        ], "exclude": []},
        "deepseek-v3-r1": {
            "include": ["*deepseek_v3*", "*deepseek_nextn*", "*deepseek-v3*", "*deepseek-r1*", "*deepseek_r1*"],
            "exclude": ["*deepseek_v32*", "*deepseek-v3.2*", "*deepseek_v4*", "*deepseek-v4*"],
        },
        "deepseek-v4": {"include": ["*deepseek_v4*", "*deepseek-v4*", "*dsv4_*"], "exclude": []},
        "deepseek-v41": {
            "include": ["*deepseek_v41*", "*deepseek-v4.1*", "*dsv41*", "*deepseek_v4*", "*deepseek-v4*", "*deepseek-v4-1*", "*test_mhc_v41_gfx950.py"],
            "exclude": [],
        },
        "glm5-glm51": {"include": ["*glm5*", "*glm-5*", "*glm53*", "*glm_moe_dsa*"], "exclude": []},
        "gpt-oss": {"include": ["*gpt_oss*", "*gpt-oss*"], "exclude": []},
        "inkling": {"include": ["*inkling*"], "exclude": []},
        "kimi": {"include": ["*kimi*", "*moonvit*"], "exclude": []},
        "longcat-flash": {"include": ["*longcat*"], "exclude": []},
        "minimax": {"include": ["*minimax*"], "exclude": []},
        "nemotron-super": {"include": ["*nemotron*"], "exclude": []},
        "qwen-vlm-omni-asr": {
            "include": ["*qwen3_omni*", "*qwen3_asr*", "*qwen3_audio*", "*qwen3_vision*", "*qwen3-vl*", "*qwen3_vl*"],
            "exclude": [],
        },
        "qwen3-core": {
            "include": ["*models/qwen3.py", "*models/qwen3_moe.py", "*qwen3_moe_config*", "*test_qwen3.py", "*test_qwen3_moe*"],
            "exclude": ["*qwen3_5*", "*qwen3_next*", "*qwen3_omni*", "*qwen3_asr*", "*qwen3_vision*"],
        },
        "qwen35": {"include": ["*qwen3_5*", "*qwen35*", "*qwen3.5*", "*qwen3-5*"], "exclude": []},
        "qwen4": {"include": ["docs/recipes/qwen4.md", "test/runtime/test_qwen4_moe.py"], "exclude": []},
        "qwen4-exp": {"include": ["*qwen4_exp*", "*qwen4-exp*", "*qwen4exp*"], "exclude": []},
    },
}

SUBJECT_HINTS = {
    "alpamayo2": ["alpamayo"],
    "beam": ["beam", "reflection beam", "[beam]", "beam-1", "beam 1"],
    "cosmos3": ["cosmos3", "cosmos 3", "cosmos-3"],
    "ergo": ["ergo"],
    "ernie55": ["ernie55", "ernie 5.5", "ernie-5.5"],
    "flint": ["flint"],
    "gigachat": ["gigachat", "giga-chat"],
    "granite": ["granite"],
    "intern-s2": ["interns2", "intern-s2", "intern s2"],
    "iquest": ["iquest", "loopcoder"],
    "laguna": ["laguna"],
    "lfm": ["lfm2", "lfm3", "lfm-2", "lfm-3", "liquidai"],
    "llama": ["llama", "eagle3", "eagle4"],
    "minicpm": ["minicpm", "mini-cpm"],
    "mistral-large-4": ["mistral large 4", "mistral-large-4", "mistral_large4", "mistral large4", "mistrallarge4", "ml4"],
    "modernbert": ["modernbert", "modern-bert", "modern bert"],
    "muse-glimmer": ["muse glimmer", "muse-glimmer", "museglimmer", "muse models"],
    "muse-spark": ["muse spark", "musespark", "muse_spark", "muse-spark", "muse models"],
    "nemotron-decision": ["nemotron decision", "nemotron-decision", "nemotron-3.5-decision"],
    "nemotron-shortcut": ["nemotron shortcut", "nemotron-shortcut", "nemotronshortcut"],
    "paddleocr-vl": ["paddleocr", "paddle-ocr"],
    "shieldgemma2": ["shieldgemma"],
    "step5": ["step5", "step-5", "step 5"],
    "unlimited-ocr": ["unlimited-ocr", "unlimited ocr", "unlimitedocr"],
    "xing4": ["xing4", "xing 4", "xing-4"],
    "deepseek-ocr": ["deepseek-ocr", "deepseek ocr", "deepseek_ocr"],
    "deepseek-ocr-2": ["deepseek-ocr-2", "deepseek ocr 2", "deepseek_ocr2", "ocr2"],
    "deepseek-v3-r1": ["deepseek-v3", "deepseek v3", "deepseek-r1", "deepseek r1", "deepseekv3", "r1", "dsv3"],
    "deepseek-v31": ["deepseek-v3.1", "deepseek v3.1", "deepseek-v31", "deepseekv31", "v3.1", "v31"],
    "deepseek-v32": ["deepseek-v3.2", "deepseek v3.2", "deepseek-v32", "deepseekv32", "v3.2", "v32", "dsv32", "nsa"],
    "deepseek-v4": ["deepseek-v4", "deepseek v4", "deepseek-v4", "v4", "dsv4"],
    "deepseek-v41": ["deepseek-v4.1", "deepseek v4.1", "deepseek-v41", "dsv4.1", "dsv41", "v4.1", "v41"],
    "dots3": ["dots3", "dots.note", "dots note", "dots-note", "dots.llm3"],
    "ernie45": ["ernie45", "ernie-4.5", "ernie 4.5", "ernie4", "ernie"],
    "exaone4": ["exaone", "k-exaone"],
    "gemma4": ["gemma4", "gemma-4", "gemma 4"],
    "glm-vlm-ocr": ["glm-ocr", "glm ocr", "glm4v", "glm-vlm", "glm vlm", "glm-4.1v", "glm-4.5v", "glm-4.6v"],
    "glm45": ["glm-4.5", "glm 4.5", "glm45", "glm4-moe"],
    "glm46-glm47": ["glm-4.6", "glm 4.6", "glm-4.7", "glm 4.7", "glm46", "glm47"],
    "glm5-glm51": ["glm-5", "glm 5", "glm5", "glm-5.1", "glm 5.1", "glm51", "glm53", "glmmoedsa", "glm-moe-dsa"],
    "gpt-oss": ["gpt-oss", "gpt oss", "gpt_oss", "gptoss"],
    "hunyuan3-preview": ["hunyuan3", "hy3", "hunyuan 3"],
    "hunyuan4": ["hunyuan4", "hunyuan-v4", "hunyuan v4", "hy4", "hy-v4", "hunyuan 4"],
    "inkling": ["inkling"],
    "intern-s1": ["intern-s1", "intern s1", "interns1"],
    "internvl35": ["internvl", "intern-vl", "internvl3.5", "internvl35"],
    "jina-reranker-m0": ["jina", "reranker", "rerank"],
    "kimi": ["kimi", "moonvit", "k2.5", "k3"],
    "ling25": ["ling-2.5", "ling 2.5", "ling25"],
    "ling3": ["ling-3", "ling 3", "ling3", "bailingmoev3", "bailing-moe-v3", "bailing moe v3"],
    "llada21": ["llada", "llada-2.1", "llada 2.1"],
    "llama31": ["llama3.1", "llama 3.1", "llama31"],
    "llama33-70b": ["llama3.3", "llama 3.3", "llama33"],
    "llama4": ["llama4", "llama-4", "llama 4", "mllama4"],
    "longcat-flash": ["longcat", "long-cat"],
    "mimo-v2-flash": ["mimo", "mimo-v2", "mimo v2"],
    "minimax": ["minimax", "mini max"],
    "mistral-small-4": ["mistral", "ministral"],
    "mixtral-quark-int4fp8-moe": ["mixtral", "quark", "int4", "fp8", "moe"],
    "moss-vl": ["moss-vl", "moss vl", "moss_vl"],
    "nemotron-super": ["nemotron", "jet-nemotron", "nano-nemotron", "nemotron-h", "nemotronh"],
    "qwen-vlm-omni-asr": ["qwen-vl", "qwen vl", "qwen2-vl", "qwen2.5-vl", "qwen3-vl", "omni", "asr", "glmasr", "qwen-audio"],
    "qwen3-coder": ["qwen3-coder", "qwen3 coder"],
    "qwen3-core": ["qwen3", "qwen3-moe", "qwen3 moe"],
    "qwen3-next": ["qwen3-next", "qwen3 next"],
    "qwen35": ["qwen3.5", "qwen35", "qwen3-5"],
    "qwen36": ["qwen3.6", "qwen36", "qwen3_6"],
    "qwen38": ["qwen3.8", "qwen38", "qwen3_8"],
    "phi4-reasoning-vision": ["phi4forcausallmv", "phi-4-reasoning-vision"],
    "qwen4": ["qwen4", "qwen 4"],
    "qwen4-exp": ["qwen4", "qwen-4", "qwen 4", "qwen3.8 flash next", "qwen3.8-flash-next"],
    "ring25": ["ring-2.5", "ring 2.5", "ring25"],
    "step35": ["step3.5", "step-3.5", "step35", "step3p5"],
    "step37": ["step3.7", "step-3.7", "step37", "step3p7", "step 3.7"],
}

# Some model-specific files are changed by PRs whose subjects only name a
# shared backend (for example LoRA or quantization). Keep a narrowly scoped
# path fallback for identifiers that cannot collide with a neighboring model.
PATH_IDENTITY_HINTS = {
    ("tokenspeed", "deepseek-v41"): ["deepseek_v41", "deepseek-v4.1", "deepseek-v4-1", "dsv41", "test_mhc_v41_gfx950.py"],
    ("tokenspeed", "deepseek-v4"): ["dsv4_"],
    ("tensorrt_llm", "deepseek-v4"): ["dsv4_", "policy_dsv4.py", "dsv4constants.h", "fmhadsv4epiloguefusiontest.cpp"],
    ("sglang", "qwen35"): ["/srt/models/qwen3_5.py"],
    ("sglang", "qwen3-coder"): ["qwen3coder", "qwen3-coder", "/qwen_coder.rs"],
    ("sglang", "llama33-70b"): ["llama-3.3-70b"],
    ("sglang", "ling25"): ["bailing_moe_linear.py", "bailing_linear_attn.py", "ling-2.5", "ling-25"],
    ("sglang", "ring25"): ["bailing_moe_linear.py", "bailing_linear_attn.py", "ring-2.5", "ring-25", "ring_2_5"],
    ("vllm", "qwen3-coder"): ["qwen3coder", "qwen3-coder", "/qwen_coder.rs"],
    ("vllm", "llama33-70b"): ["llama-3.3-70b"],
    ("vllm", "ling25"): ["bailing_moe_linear.py", "bailing_linear_attn.py", "ling-2.5", "ling-25"],
    ("vllm", "ring25"): ["bailing_moe_linear.py", "bailing_linear_attn.py", "ring-2.5", "ring-25", "ring_2_5"],
    ("sglang", "beam"): ["/models/beam.py", "/configs/beam.py", "/model_overrides/beam.py", "beam_fused", "beam_decode_gemv", "test_beam_10"],
    ("sglang", "deepseek-v41"): ["/v41_indexer/", "deepseek_v41", "/dsv41_", "deepseekv41"],
    ("sglang", "ernie55"): ["ernie55", "ernie-5.5", "ernie_5_5"],
    ("sglang", "flint"): ["flint"],
    ("sglang", "gigachat"): ["gigachat", "giga_chat"],
    ("sglang", "granite"): ["granite"],
    ("sglang", "intern-s2"): ["interns2", "intern-s2", "intern_s2"],
    ("sglang", "iquest"): ["iquest"],
    ("sglang", "lfm"): ["lfm2", "lfm3", "lfm-2", "lfm-3"],
    ("sglang", "minicpm"): ["minicpm", "mini-cpm"],
    ("sglang", "modernbert"): ["modernbert", "modern_bert"],
    ("sglang", "mistral-large-4"): ["/models/mistral_large_4.py", "mistral-large-4-benchmarks.jsx"],
    ("sglang", "muse-glimmer"): ["muse_glimmer", "muse-glimmer", "museglimmer"],
    ("sglang", "muse-spark"): ["muse_spark", "muse-spark", "musespark"],
    ("sglang", "nemotron-decision"): ["nemotron_decision", "nemotron-3.5-decision", "nemotron3.5-decision"],
    ("sglang", "paddleocr-vl"): ["paddleocr_vl", "paddleocr-vl", "paddleocrvl"],
    ("sglang", "unlimited-ocr"): ["unlimited_ocr", "unlimited-ocr"],
    ("sglang", "xing4"): ["xing4_0", "xing4.0"],
    ("tensorrt_llm", "beam"): [
        "models/beam",
        "checkpoints/beam",
        "configs/beam.py",
        "deployment-guide-for-beam-",
        "defs/beam",
        "beam_component_qa.py",
        "test_beam_reasoning_parser.py",
        "test_beam_structured_output.py",
        "test_beam_baseline_accuracy_gate.py",
        "serve/extensions/beam.py",
        "defs/accuracy/modeling_v2/beam/",
    ],
    ("tensorrt_llm", "cosmos3"): ["cosmos3", "cosmos-3", "cosmos_3"],
    ("tensorrt_llm", "deepseek-v41"): ["deepseekv41", "deepseek_v41", "deepseek-v4.1", "deepseekv4.1", "dspark_v41", "dsv41"],
    ("tensorrt_llm", "inkling"): ["inkling"],
    ("tensorrt_llm", "laguna"): ["laguna"],
    ("tensorrt_llm", "minicpm"): ["minicpm", "mini-cpm"],
    ("tensorrt_llm", "mistral-large-4"): ["mistral_large4", "mistral_large_4", "mistral-large-4"],
    ("tensorrt_llm", "muse-spark"): ["muse_spark", "musespark", "muse-spark"],
    ("tensorrt_llm", "qwen-vlm-omni-asr"): ["qwen2vl", "qwen2_5_vl", "qwen3vl", "qwen3_vl", "qwen3-vl", "qwen2-vl", "qwen2.5-vl"],
    ("tokenspeed", "beam"): ["models/beam.py", "beam_config.py", "recipes/beam.md"],
    ("tokenspeed", "deepseek-v32"): ["deepseek_v32", "deepseek-v3.2", "dsv32"],
    ("tokenspeed", "dots3"): ["dots3", "dots_note", "dots-note"],
    ("tokenspeed", "llama"): ["models/llama.py"],
    ("tokenspeed", "muse-spark"): ["muse_spark", "musespark", "muse-spark", "test_muse_owned_projections.py", "test_iris_muse_moetail_gfx950.py"],
    ("vllm", "alpamayo2"): ["alpamayo2", "alpamayo-2"],
    ("vllm", "beam"): ["/models/beam/", "/configs/beam.py", "/parser/beam.py", "/parsers/beam", "beam_reasoning_parser", "beam_tool_parser", "/beam/allreduce_norm.cu", "reflection/beam-"],
    ("vllm", "ergo"): ["/models/ergo/", "/ergo.py", "ergo_engine", "/Amazon-FMR/Ergo.yaml"],
    ("vllm", "flint"): ["/models/flint/", "flint"],
    ("vllm", "granite"): ["granite"],
    ("vllm", "intern-s2"): ["interns2", "intern-s2", "intern_s2"],
    ("vllm", "iquest"): ["iquest"],
    ("vllm", "lfm"): ["lfm2", "lfm3"],
    ("vllm", "minicpm"): ["minicpm", "mini-cpm"],
    ("vllm", "mistral-large-4"): ["mistral_large4", "mistral-large-4", "mistral_large_4"],
    ("vllm", "modernbert"): ["modernbert", "modern_bert"],
    ("vllm", "muse-glimmer"): ["muse_glimmer", "muse-glimmer"],
    ("vllm", "muse-spark"): ["muse_spark", "muse-spark"],
    ("vllm", "nemotron-shortcut"): ["nemotron_shortcut", "nemotron-shortcut"],
    ("vllm", "paddleocr-vl"): ["paddleocr_vl", "paddleocr-vl"],
    ("vllm", "shieldgemma2"): ["shieldgemma2", "shieldgemma-2"],
    ("vllm", "step5"): ["step5", "step-5"],
    ("vllm", "unlimited-ocr"): ["unlimited_ocr", "unlimited-ocr"],
    ("vllm", "qwen36"): ["qwen3.6", "qwen36", "qwen3_6"],
    ("tokenspeed", "qwen4"): ["docs/recipes/qwen4.md"],
}


@dataclass
class TraceInfo:
    files: set[str] = field(default_factory=set)
    commits: set[str] = field(default_factory=set)
    subjects: set[str] = field(default_factory=set)
    sources: set[str] = field(default_factory=set)


@dataclass
class PRBundle:
    framework: str
    repo: str
    number: int
    info: dict[str, Any] | None
    files: list[dict[str, Any]]
    trace: TraceInfo
    source_tags: set[str]


def run(cmd: list[str], cwd: Path | None = None, check: bool = True, timeout: int | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def wait_for_core_rate_limit(min_remaining: int = 50) -> None:
    """Sleep until the REST core quota recovers instead of dropping PRs."""
    while True:
        try:
            data = json.loads(run(["gh", "api", "rate_limit"], timeout=60))
            core = data["resources"]["core"]
        except Exception:  # pragma: no cover - network dependent
            time.sleep(60)
            continue
        if int(core.get("remaining", 0)) >= min_remaining:
            return
        delay = max(30, int(core.get("reset", 0)) - int(time.time()) + 5)
        print(f"rate limit low ({core.get('remaining')}); sleeping {delay}s", flush=True)
        time.sleep(min(delay, 900))


def gh_api(path: str, paginate: bool = False) -> Any:
    cmd = ["gh", "api", path]
    if paginate:
        cmd.append("--paginate")
    try:
        out = run(cmd, timeout=90)
    except RuntimeError as exc:
        if "rate limit" not in str(exc).lower():
            raise
        wait_for_core_rate_limit()
        out = run(cmd, timeout=90)
    if not out.strip():
        return [] if paginate else {}
    if paginate:
        decoder = json.JSONDecoder()
        pos = 0
        values: list[Any] = []
        text = out.strip()
        while pos < len(text):
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text):
                break
            value, pos = decoder.raw_decode(text, pos)
            if isinstance(value, list):
                values.extend(value)
            else:
                values.append(value)
        return values
    return json.loads(out)


def load_cache() -> dict[str, Any]:
    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        # Only merged diffs are stable between invocations. Closed PRs can be
        # reopened, open heads can change, and inaccessible PRs can reappear.
        return {"prs": {
            key: entry for key, entry in cached.get("prs", {}).items()
            if (entry.get("info") or {}).get("merged_at")
            and not (entry.get("info") or {}).get("fetch_error")
        }}
    return {"prs": {}}


def save_cache(cache: dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def framework_commit(framework: str) -> str:
    return run(["git", "rev-parse", "HEAD"], FRAMEWORK_ROOTS[framework]).strip()


def git_files(framework: str, revision: str = "HEAD") -> list[str]:
    out = run(["git", "ls-tree", "-r", "--name-only", revision], FRAMEWORK_ROOTS[framework])
    files = [line.strip() for line in out.splitlines() if line.strip()]
    return [f for f in files if not is_global_excluded(f)]


def is_global_excluded(path: str) -> bool:
    lower = path.lower()
    excluded = [
        ".claude/",
        ".codex/",
        "/.git/",
        "node_modules/",
        "site-packages/",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".pdf",
        ".ipynb",
        ".log",
        ".jsonl",
        ".safetensors",
        "multimodal_gen/",
    ]
    if any(token in lower for token in excluded):
        return True
    if "diffusion" in lower and not ("deepseek" in lower or "qwen3" in lower):
        return True
    if any(token in lower for token in ("qwen-image", "qwen_image", "z-image", "z_image", "zimage", "ltx_video", "ltx23", "hunyuan3d")):
        return True
    return False


def matches_any(path: str, patterns: list[str]) -> bool:
    lower = path.lower()
    return any(fnmatch.fnmatch(lower, pattern.lower()) for pattern in patterns)


def selected_files(framework: str, model: str, all_files: list[str]) -> list[str]:
    filt = MODEL_FILTERS[framework][model]
    include = filt["include"]
    exclude = filt.get("exclude", [])
    files = [
        path
        for path in all_files
        if matches_any(path, include) and not matches_any(path, exclude) and not is_global_excluded(path)
    ]
    # Keep the dossier focused on files that can plausibly affect model support,
    # validation, launch, or documentation.
    wanted_roots = (
        ".github/",
        "benchmark",
        "benchmarks",
        "cpp/",
        "docs",
        "docs_new",
        "examples",
        "python/",
        "scripts/",
        "recipes/",
        "rust/",
        "sglang/",
        "tensorrt_llm/",
        "test",
        "tests",
        "tokenspeed-",
        "vllm/",
    )
    return sorted({path for path in files if path.startswith(wanted_roots) or "/" not in path})


PR_RE = re.compile(r"\(#(\d+)\)\s*$|^Merge pull request #(\d+)\b")


def trace_model_prs(framework: str, files: list[str], revision: str = "HEAD") -> dict[int, TraceInfo]:
    if not files:
        return {}
    root = FRAMEWORK_ROOTS[framework]
    selected = set(files)
    merged: dict[int, TraceInfo] = defaultdict(TraceInfo)
    chunk_size = 80
    for start in range(0, len(files), chunk_size):
        chunk = files[start : start + chunk_size]
        out = run(
            [
                "git",
                "log",
                "--first-parent",
                "--diff-merges=first-parent",
                "--date=short",
                "--format=\x02%H\x01%ad\x01%s",
                "--name-only",
                revision,
                "--",
                *chunk,
            ],
            root,
        )
        commit = commit_date = subject = ""
        touched: list[str] = []

        def flush() -> None:
            if not commit or not subject:
                return
            # A title can mention an issue, a reverted PR, or an upstream PR
            # from another repo. Only the enclosing merge/squash identifies
            # this repository's change; metadata validation still follows.
            pr_numbers = [int(m.group(1) or m.group(2)) for m in PR_RE.finditer(subject)]
            if not pr_numbers:
                return
            traced_files = [path for path in touched if path in selected]
            if not traced_files:
                return
            for number in pr_numbers:
                info = merged[number]
                info.files.update(traced_files)
                info.commits.add(commit[:12])
                info.subjects.add(f"{commit_date} {subject}")
                info.sources.add("git log --name-only")

        for line in out.splitlines():
            if line.startswith("\x02"):
                flush()
                parts = line[1:].split("\x01", 2)
                if len(parts) == 3:
                    commit, commit_date, subject = parts
                    touched = []
                continue
            path = line.strip()
            if path:
                touched.append(path)
        flush()
    return dict(sorted(merged.items()))


def normalize_hint_text(text: str) -> str:
    text = text.lower().replace("_", "-")
    return re.sub(r"\s+", " ", text)


def filter_traces_by_subject(
    framework: str, model: str, traces: dict[int, TraceInfo]
) -> dict[int, TraceInfo]:
    hints = [normalize_hint_text(hint) for hint in SUBJECT_HINTS.get(model, [])]
    path_hints = [
        normalize_hint_text(hint)
        for hint in PATH_IDENTITY_HINTS.get((framework, model), [])
    ]
    if not hints:
        return traces
    filtered: dict[int, TraceInfo] = {}
    for number, trace in traces.items():
        haystack = normalize_hint_text(" ".join(trace.subjects))
        path_haystack = normalize_hint_text(" ".join(trace.files))
        if any(hint in haystack for hint in hints) or any(
            hint in path_haystack for hint in path_hints
        ):
            filtered[number] = trace
    return filtered


def read_existing_history(framework: str, model: str, lang: str) -> str:
    path = HISTORY_ROOT / framework / model / f"README.{lang}.md"
    relpath = path.relative_to(ROOT)
    # Prefer uncommitted manual edits and earlier regeneration output, then
    # recover missing historical cards from HEAD and the branch point.
    work_text = path.read_text(encoding="utf-8") if path.exists() else ""
    head_text = run(
        ["git", "show", f"HEAD:{relpath.as_posix()}"], ROOT, check=False
    )
    base = run(["git", "merge-base", "HEAD", "origin/main"], ROOT, check=False).strip()
    if not base:
        base = run(["git", "merge-base", "HEAD", "main"], ROOT, check=False).strip()
    base_text = (
        run(["git", "show", f"{base}:{relpath.as_posix()}"], ROOT, check=False)
        if base
        else ""
    )
    return "\n\n## Preservation boundary\n\n".join(
        part for part in (work_text, head_text, base_text) if part
    )


GENERATED_FIRST_HEADING = {
    "en": "## Implementation File Coverage",
    "zh": "## 模型实现文件覆盖",
}
CARD_BLOCK_RE = re.compile(r"(?ms)^### PR #\d+\b.*?(?=^### PR #\d+\b|^#{1,2} |\Z)")


def extract_preamble(framework: str, model: str, lang: str) -> str:
    """Return manual addenda between the H1 title and the generated sections.

    Hand-written refresh notes (for example a dated source-head refresh or a
    reviewed kernel addendum) live there. PR cards embedded in those notes are
    removed because the regenerated card list below already carries them.
    """
    path = HISTORY_ROOT / framework / model / f"README.{lang}.md"
    relpath = path.relative_to(ROOT)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if GENERATED_FIRST_HEADING[lang] not in text:
        text = run(["git", "show", f"HEAD:{relpath.as_posix()}"], ROOT, check=False)
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        return ""
    marker = GENERATED_FIRST_HEADING[lang]
    end = next((i for i, line in enumerate(lines) if line.strip() == marker), None)
    if end is None:
        return ""
    body = "\n".join(lines[1:end]).strip()
    def review_link(match: re.Match[str]) -> str:
        number = match.group().split(" ", 3)[2].removeprefix("#")
        url = f"https://github.com/{REPOS[framework]}/pull/{number}"
        if lang == "zh":
            return f"本次审阅的 [PR #{number}]({url}) 详见下方对应的 PR 卡片。\n\n"
        return f"See the card below for this review of [PR #{number}]({url}).\n\n"

    body = CARD_BLOCK_RE.sub(review_link, body)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def card_state(card_text: str) -> str:
    match = re.search(r"(?m)^- (?:Status/date|状态/时间):\s*([^/\n]+?)\s*/", card_text)
    return match.group(1).strip() if match else "unknown"


def parse_timeline_row(line: str) -> tuple[int, str] | None:
    """Read a five-column generated row, including escaped pipes in its text."""
    if not line.startswith("| ") or not line.endswith(" |"):
        return None
    cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line[1:-1])]
    if len(cells) != 5:
        return None
    day, pr, state, title, _files = cells
    link = re.fullmatch(r"\[#(\d+)\]\(https://github\.com/[^/\s]+/[^/\s]+/pull/\1\)", pr)
    if not link or not title or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        return None
    if state not in {"open", "closed", "closed-unmerged", "merged"}:
        return None
    return int(link.group(1)), state


def reusable_existing_numbers(
    numbers: set[int],
    cards_en: dict[int, str],
    cards_zh: dict[int, str],
    rows_en: dict[int, str],
    rows_zh: dict[int, str],
) -> set[int]:
    """PRs whose audited card and timeline row can be kept without refetching.

    A merged PR diff is immutable, so a card that already exists in
    both languages together with its timeline rows is carried forward verbatim.
    This keeps hand-reviewed cards intact and limits GitHub API use to new or
    unmerged PRs. A closed PR can be reopened and must be checked again.
    """
    reusable: set[int] = set()
    for number in numbers:
        if not all(number in table for table in (cards_en, cards_zh, rows_en, rows_zh)):
            continue
        if (
            card_state(cards_en[number]) == card_state(cards_zh[number]) == "merged"
            and parse_timeline_row(rows_en[number]) == (number, "merged")
            and parse_timeline_row(rows_zh[number]) == (number, "merged")
        ):
            reusable.add(number)
    return reusable


def reused_bundles(
    framework: str,
    numbers: set[int],
    traces: dict[int, "TraceInfo"],
    source_tags: dict[int, set[str]],
    cards_en: dict[int, str],
    cards_zh: dict[int, str],
) -> list["PRBundle"]:
    bundles: list[PRBundle] = []
    for number in cards_en:
        if number not in numbers:
            continue
        info = existing_card_info(
            framework, number, cards_en.get(number, ""), cards_zh.get(number, "")
        )
        bundles.append(
            PRBundle(
                framework=framework,
                repo=REPOS[framework],
                number=number,
                info=info,
                files=[],
                trace=traces.get(number, TraceInfo()),
                source_tags=source_tags.get(number, set()) | {"existing-card-reuse"},
            )
        )
    return bundles


def extract_existing_prs(framework: str, model: str) -> set[int]:
    repo = REPOS[framework]
    numbers: set[int] = set()
    for lang in ("zh", "en"):
        text = read_existing_history(framework, model, lang)
        for match in re.finditer(
            rf"https://github\.com/{re.escape(repo)}/pull/(\d+)", text
        ):
            numbers.add(int(match.group(1)))
    return numbers


def extract_existing_cards(
    framework: str, model: str, lang: str
) -> dict[int, str]:
    text = read_existing_history(framework, model, lang)
    cards: dict[int, str] = {}
    pattern = re.compile(
        r"(?ms)^(### PR #(\d+)\b.*?)(?=^### PR #\d+\b|^#{1,2} |\Z)"
    )
    for match in pattern.finditer(text):
        # Working-tree text precedes HEAD and the branch point; retain the
        # most recent version when a card exists in multiple snapshots.
        cards.setdefault(int(match.group(2)), match.group(1).rstrip())
    return cards


def extract_existing_timeline_rows(
    framework: str, model: str, lang: str
) -> dict[int, str]:
    text = read_existing_history(framework, model, lang)
    rows: dict[int, str] = {}
    heading = "## Timeline" if lang == "en" else "## 时间线"
    in_timeline = False
    for line in text.splitlines():
        if line.startswith(("# ", "## ")):
            in_timeline = line == heading
        elif in_timeline:
            row = parse_timeline_row(line)
            if row is not None:
                rows.setdefault(row[0], line)
    return rows


def is_transient_fetch_error(message: str) -> bool:
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in (
            "rate limit",
            "secondary rate",
            "http 403",
            "http 429",
            "eof",
            "timeout",
            "timed out",
            "connection reset",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "malformed github pr response",
        )
    )


def is_valid_pr_info(info: Any, number: int) -> bool:
    return (
        isinstance(info, dict)
        and int(info.get("number") or 0) == number
        and bool(info.get("title"))
        and bool(info.get("html_url"))
    )


def fetch_pr_bundle(framework: str, number: int, cache: dict[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    repo = REPOS[framework]
    key = f"{repo}#{number}"
    if key in cache["prs"]:
        entry = cache["prs"][key]
        cached_info = entry.get("info") or {}
        fetch_error = str(cached_info.get("fetch_error") or "")
        if fetch_error and not is_transient_fetch_error(fetch_error):
            return entry.get("info"), entry.get("files", [])
        if not fetch_error and is_valid_pr_info(cached_info, number):
            return cached_info, entry.get("files", [])
    try:
        info = gh_api(f"repos/{repo}/pulls/{number}")
        if not is_valid_pr_info(info, number):
            raise RuntimeError("malformed GitHub PR response")
        files = gh_api(f"repos/{repo}/pulls/{number}/files?per_page=100", paginate=True)
    except Exception as exc:  # keep the rebuild resilient to deleted private refs
        info = {"number": number, "html_url": f"https://github.com/{repo}/pull/{number}", "title": f"unavailable PR #{number}", "state": "unknown", "fetch_error": str(exc)}
        files = []
        if not is_transient_fetch_error(str(exc)):
            cache["prs"][key] = {"info": info, "files": files}
        return info, files
    cache["prs"][key] = {"info": info, "files": files}
    return info, files


def fetch_many(framework: str, numbers: set[int], traces: dict[int, TraceInfo], source_tags: dict[int, set[str]], cache: dict[str, Any]) -> list[PRBundle]:
    bundles: list[PRBundle] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        future_map = {executor.submit(fetch_pr_bundle, framework, number, cache): number for number in numbers}
        for future in concurrent.futures.as_completed(future_map):
            number = future_map[future]
            info, files = future.result()
            bundles.append(
                PRBundle(
                    framework=framework,
                    repo=REPOS[framework],
                    number=number,
                    info=info,
                    files=files,
                    trace=traces.get(number, TraceInfo()),
                    source_tags=source_tags.get(number, set()),
                )
            )
    return sorted(bundles, key=sort_key)


def sort_key(bundle: PRBundle) -> tuple[str, int]:
    info = bundle.info or {}
    when = info.get("merged_at") or info.get("closed_at") or info.get("created_at") or ""
    return (when, bundle.number)


def md_escape(text: str) -> str:
    text = text or ""
    text = text.replace("\r", " ").replace("\n", " ")
    text = text.replace("|", "\\|")
    return re.sub(r"\s+", " ", text).strip()


def clean_block(text: str) -> str:
    """Remove template indentation without changing embedded diff lines."""
    lines = text.splitlines()
    cleaned = [line[8:] if line.startswith("        ") else line for line in lines]
    return "\n".join(cleaned).strip()


def plain(text: str, limit: int = 220) -> str:
    text = re.sub(r"`{3,}.*?`{3,}", " ", text or "", flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[^\]]+\]\([^)]+\)", lambda m: m.group(0).split("](")[0].lstrip("["), text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def file_status(file: dict[str, Any]) -> str:
    return file.get("status") or "modified"


def patch_lines(file: dict[str, Any]) -> list[str]:
    patch = file.get("patch") or ""
    return patch.splitlines()


def changed_line_count(file: dict[str, Any]) -> int:
    return len(patch_lines(file))


def is_relevant_file(bundle: PRBundle, filename: str) -> bool:
    if filename in bundle.trace.files:
        return True
    lower = filename.lower()
    for traced in bundle.trace.files:
        base = Path(traced).name.lower()
        if base and base in lower:
            return True
    return False


def top_files(bundle: PRBundle, limit: int = 8) -> list[dict[str, Any]]:
    files = [file for file in (bundle.files or []) if not is_global_excluded(file.get("filename", ""))]
    relevant = [f for f in files if is_relevant_file(bundle, f.get("filename", ""))]
    if relevant and not any(
        file_category(file.get("filename", "")) == "runtime" for file in relevant
    ):
        # A model trace can reach a PR through a test or cookbook file while
        # the actual fix lives in a shared runtime module. Keep the traced
        # files first, but do not drop supporting runtime implementation when
        # none of the traced files is itself runtime code.
        relevant_names = {f.get("filename", "") for f in relevant}
        supporting_runtime = [
            f
            for f in files
            if f.get("filename", "") not in relevant_names
            and file_category(f.get("filename", "")) == "runtime"
        ]
        chosen = relevant + supporting_runtime
    elif relevant:
        chosen = relevant
    else:
        chosen = files
    chosen = sorted(
        chosen,
        key=lambda item: (
            0 if item in relevant else 1,
            0 if is_runtime_file(item.get("filename", "")) else 1,
            -int(item.get("changes") or 0),
        ),
    )
    return chosen[:limit]


def is_unusable_or_disallowed_bundle(bundle: PRBundle) -> bool:
    info = bundle.info or {}
    if info.get("fetch_error") and not bundle.files:
        return True
    title = normalize_hint_text(info.get("title") or "")
    disallowed_title = ("[diffusion]" in title or "zimage" in title or "z-image" in title or "qwen-image" in title or "ltx" in title)
    if disallowed_title:
        return True
    files = bundle.files or []
    if files and all(is_global_excluded(file.get("filename", "")) for file in files):
        return True
    return False


def existing_card_info(
    framework: str,
    number: int,
    card_en_text: str,
    card_zh_text: str,
) -> dict[str, Any]:
    card_text = card_en_text or card_zh_text
    heading = re.search(rf"(?m)^### PR #{number} - (.+)$", card_text)
    link = re.search(r"(?m)^- (?:Link|链接):\s*(\S+)", card_text)
    status = re.search(
        r"(?m)^- (?:Status/date|状态/时间):\s*([^/\n]+?)\s*/\s*(\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?|unknown)",
        card_text,
    )
    state = status.group(1).strip() if status else "unknown"
    when = status.group(2) if status else "unknown"
    info: dict[str, Any] = {
        "number": number,
        "title": heading.group(1).strip() if heading else f"PR #{number}",
        "html_url": (
            link.group(1)
            if link
            else f"https://github.com/{REPOS[framework]}/pull/{number}"
        ),
        "state": state,
    }
    if when != "unknown":
        timestamp = when if "T" in when else f"{when}T00:00:00Z"
        if state == "merged":
            info["merged_at"] = timestamp
        elif state in {"closed", "closed-unmerged"}:
            info["closed_at"] = timestamp
        else:
            info["created_at"] = timestamp
    return info


def retain_existing_card_fallbacks(
    framework: str,
    bundles: list[PRBundle],
    cards_en: dict[int, str],
    cards_zh: dict[int, str],
) -> list[PRBundle]:
    retained: list[PRBundle] = []
    for bundle in bundles:
        if not is_unusable_or_disallowed_bundle(bundle):
            retained.append(bundle)
            continue
        info = bundle.info or {}
        has_existing_card = bundle.number in cards_en or bundle.number in cards_zh
        if not (info.get("fetch_error") and not bundle.files and has_existing_card):
            continue
        fallback_info = existing_card_info(
            framework,
            bundle.number,
            cards_en.get(bundle.number, ""),
            cards_zh.get(bundle.number, ""),
        )
        fallback_info["fetch_error"] = str(info["fetch_error"])
        retained.append(
            PRBundle(
                framework=bundle.framework,
                repo=bundle.repo,
                number=bundle.number,
                info=fallback_info,
                files=[],
                trace=bundle.trace,
                source_tags=bundle.source_tags | {"existing-card-fallback"},
            )
        )
    return sorted(retained, key=sort_key)


def annotate_preserved_card(card: str, bundle: PRBundle, lang: str) -> str:
    marker = "Metadata refresh note" if lang == "en" else "元数据刷新说明"
    if marker in card:
        return card
    error = plain(str((bundle.info or {}).get("fetch_error") or "unknown error"), 180)
    if lang == "en":
        note = (
            "- Metadata refresh note: the current GitHub API lookup failed "
            f"(`{error}`); this previously audited card is retained instead of "
            "discarding immutable commit and diff evidence."
        )
        field = r"(?m)^- Status/date:.*$"
    else:
        note = (
            "- 元数据刷新说明: 当前 GitHub API 查询失败"
            f"（`{error}`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。"
        )
        field = r"(?m)^- 状态/时间:.*$"
    return re.sub(field, lambda match: f"{match.group(0)}\n{note}", card, count=1)


def is_runtime_file(path: str) -> bool:
    lower = path.lower()
    return any(token in lower for token in ("/models/", "model_executor", "/layers/", "/configs/", "/processors/", "tool_parser", "reasoning", "tokenizer", "entrypoints", "multimodal", "function_call"))


def file_category(path: str) -> str:
    lower = path.lower()
    if "test/" in lower or "tests/" in lower:
        return "tests"
    if lower.startswith(("docs", "recipes/")) or "/docs" in lower or lower.startswith("examples") or "cookbook" in lower:
        return "docs"
    if is_runtime_file(path) or lower.startswith(
        ("python/", "vllm/", "tensorrt_llm/", "cpp/", "tokenspeed-")
    ):
        return "runtime"
    if ".github" in lower or "workflow" in lower:
        return "ci"
    return "other"


def group_files(files: list[dict[str, Any]], limit: int = 6) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for file in files:
        path = file.get("filename", "")
        grouped[file_category(path)].append(
            f"`{path}` {file_status(file)} +{file.get('additions', 0)}/-{file.get('deletions', 0)}"
        )
    return {key: values[:limit] for key, values in grouped.items()}


def symbols_from_patch(file: dict[str, Any], limit: int = 5) -> list[str]:
    symbols: list[str] = []
    for line in patch_lines(file):
        raw = line[1:].strip() if line[:1] in {"+", "-"} else line.strip()
        match = re.search(r"\b(class|def|async def)\s+([A-Za-z_][A-Za-z0-9_]*)", raw)
        if match:
            symbols.append(match.group(2))
        if len(symbols) >= limit:
            break
    return list(dict.fromkeys(symbols))


def digest_file(file: dict[str, Any]) -> str:
    path = file.get("filename", "")
    symbols = symbols_from_patch(file)
    hunk_headers = [line.strip("@ ") for line in patch_lines(file) if line.startswith("@@")]
    hunk_text = "; hunks: " + "; ".join(plain(h, 80) for h in hunk_headers[:2]) if hunk_headers else ""
    symbol_text = "; symbols: " + ", ".join(symbols[:4]) if symbols else ""
    return (
        f"`{path}` {file_status(file)} +{file.get('additions', 0)}/-{file.get('deletions', 0)} "
        f"({file.get('changes', 0)} lines){hunk_text}{symbol_text}"
    )


def diff_snippet(files: list[dict[str, Any]], max_lines: int = 18) -> str:
    snippets: list[str] = []
    seen_files: set[str] = set()
    for file in files:
        filename = file.get("filename", "")
        if filename in seen_files:
            continue
        seen_files.add(filename)
        patch = patch_lines(file)
        if not patch:
            continue
        snippets.append(f"diff -- {filename}")
        picked: list[str] = []
        for line in patch:
            if line.startswith(("+++", "---")):
                continue
            if line.startswith("@@") or (line[:1] in {"+", "-"} and line[1:].strip()):
                picked.append(line[:180].rstrip())
            if len(picked) >= 7:
                break
        snippets.extend(picked)
        if len(snippets) >= max_lines:
            break
    text = "\n".join(snippets[:max_lines])
    text = text.replace("```", "'''")
    return text or "No textual patch was returned by GitHub for the selected changed files."


def total_patch_lines(files: list[dict[str, Any]]) -> int:
    return sum(changed_line_count(file) for file in files)


def pr_state(bundle: PRBundle) -> str:
    info = bundle.info or {}
    if info.get("merged_at"):
        return "merged"
    return info.get("state") or "unknown"


def pr_when(bundle: PRBundle) -> str:
    info = bundle.info or {}
    return (info.get("merged_at") or info.get("closed_at") or info.get("created_at") or "")[:10] or "unknown"


def pr_title(bundle: PRBundle) -> str:
    title = plain((bundle.info or {}).get("title") or f"PR #{bundle.number}", 160)
    return re.sub(r"^\s*(?:\[(?:codex|claude|chatgpt)\]\s*)+", "", title, flags=re.I).strip()


def pr_url(bundle: PRBundle) -> str:
    return (bundle.info or {}).get("html_url") or f"https://github.com/{bundle.repo}/pull/{bundle.number}"


def source_text_zh(bundle: PRBundle) -> str:
    parts: list[str] = []
    if bundle.trace.files:
        files = ", ".join(f"`{f}`" for f in sorted(bundle.trace.files)[:5])
        suffix = "" if len(bundle.trace.files) <= 5 else f" 等 {len(bundle.trace.files)} 个文件"
        parts.append(f"`git log --name-only -- <model-files>` 反查到 {files}{suffix}")
    if bundle.trace.commits:
        parts.append("关联提交 " + ", ".join(f"`{c}`" for c in sorted(bundle.trace.commits)[:5]))
    if "existing-doc" in bundle.source_tags:
        parts.append("保留自原 history/skill 显式引用")
    return "；".join(parts) or "保留自既有文档引用，当前实现文件未直接追到该 PR"


def source_text_en(bundle: PRBundle) -> str:
    parts: list[str] = []
    if bundle.trace.files:
        files = ", ".join(f"`{f}`" for f in sorted(bundle.trace.files)[:5])
        suffix = "" if len(bundle.trace.files) <= 5 else f" and {len(bundle.trace.files)} files"
        parts.append(f"`git log --name-only -- <model-files>` found it through {files}{suffix}")
    if bundle.trace.commits:
        parts.append("associated commits " + ", ".join(f"`{c}`" for c in sorted(bundle.trace.commits)[:5]))
    if "existing-doc" in bundle.source_tags:
        parts.append("preserved from an explicit existing history/skill citation")
    return "; ".join(parts) or "Preserved from existing docs; not directly traced from current implementation files"


def implementation_zh(bundle: PRBundle) -> str:
    files = top_files(bundle, 5)
    if not files:
        return "GitHub 没有返回文件级 patch；本卡仅保留 PR 元数据，后续审计应重新打开 PR 页面确认最终 diff。"
    pieces: list[str] = []
    for file in files[:4]:
        symbols = symbols_from_patch(file)
        symbol_text = f"，涉及 `{', '.join(symbols[:3])}`" if symbols else ""
        pieces.append(f"{digest_file(file)}{symbol_text}")
    return "；".join(pieces) + "。"


def validation_zh(bundle: PRBundle) -> str:
    files = top_files(bundle)
    tests = [f.get("filename", "") for f in files if file_category(f.get("filename", "")) == "tests"]
    docs = [f.get("filename", "") for f in files if file_category(f.get("filename", "")) == "docs"]
    runtime = [f.get("filename", "") for f in files if file_category(f.get("filename", "")) == "runtime"]
    if tests:
        names = ", ".join(f"`{p}`" for p in tests[:4])
        return f"选中的变更文件包含测试 {names}；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。"
    if runtime:
        names = ", ".join(f"`{p}`" for p in runtime[:3])
        return f"runtime 路径改动集中在 {names}；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。"
    if docs:
        names = ", ".join(f"`{p}`" for p in docs[:3])
        return f"该 PR 主要落在文档/示例 {names}；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。"
    return "未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。"


def implementation_en(bundle: PRBundle) -> str:
    files = top_files(bundle, 5)
    if not files:
        return "GitHub returned no file-level patch; this card keeps the PR metadata and should be re-opened manually before code changes depend on it."
    pieces: list[str] = []
    for file in files[:4]:
        symbols = symbols_from_patch(file)
        symbol_text = f", touching `{', '.join(symbols[:3])}`" if symbols else ""
        pieces.append(f"{digest_file(file)}{symbol_text}")
    return "; ".join(pieces) + "."


def validation_en(bundle: PRBundle) -> str:
    files = top_files(bundle)
    tests = [f.get("filename", "") for f in files if file_category(f.get("filename", "")) == "tests"]
    docs = [f.get("filename", "") for f in files if file_category(f.get("filename", "")) == "docs"]
    runtime = [f.get("filename", "") for f in files if file_category(f.get("filename", "")) == "runtime"]
    if tests:
        names = ", ".join(f"`{p}`" for p in tests[:4])
        return f"The selected diff files include tests in {names}; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke."
    if runtime:
        names = ", ".join(f"`{p}`" for p in runtime[:3])
        return f"Runtime changes concentrate in {names}; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output."
    if docs:
        names = ", ".join(f"`{p}`" for p in docs[:3])
        return f"The matched documentation or recipe is in {names}; validation should confirm the documented command still maps to current CLI flags and model repo names."
    return "No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks."


def card_zh(bundle: PRBundle, model_title: str) -> str:
    inventory_origin = "GitHub GraphQL 文件列表与上游统一 diff" if (bundle.info or {}).get("file_inventory_origin") == "graphql" else "GitHub Pull Request files API"
    files = top_files(bundle, 8)
    total_files = len(bundle.files)
    additions = sum(int(f.get("additions") or 0) for f in bundle.files)
    deletions = sum(int(f.get("deletions") or 0) for f in bundle.files)
    patch_count = total_patch_lines(bundle.files)
    groups = group_files(files)
    grouped_text = "\n".join(
        f"  - {key}: " + "; ".join(values)
        for key, values in groups.items()
    ) or "  - GitHub 未返回文件级 patch。"
    digest = "\n".join(f"  - {digest_file(f)}" for f in files[:5]) or "  - GitHub 未返回文件级 patch。"
    return clean_block(
        f"""\
        ### PR #{bundle.number} - {pr_title(bundle)}

        - 链接: {pr_url(bundle)}
        - 状态/时间: {pr_state(bundle)} / {pr_when(bundle)}
        - 反查来源: {source_text_zh(bundle)}
        - 提取的 diff 范围（不是人工审计）: {inventory_origin} 返回 {total_files} 个文件，+{additions}/-{deletions}，可读 patch {patch_count} 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
        - 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
        - 实现变更清单（机器提取）: {implementation_zh(bundle)}
        - 代码 diff 细节:
        {digest}
        - 关键代码摘录:

        ```diff
        {diff_snippet(files)}
        ```

        - 提取文件（未人工审阅）:
        {grouped_text}
        - 验证与风险: {validation_zh(bundle)}
        """
    )


def card_en(bundle: PRBundle, model_title: str) -> str:
    inventory_origin = "GitHub GraphQL file inventory and upstream unified diff" if (bundle.info or {}).get("file_inventory_origin") == "graphql" else "GitHub Pull Request files API"
    files = top_files(bundle, 8)
    total_files = len(bundle.files)
    additions = sum(int(f.get("additions") or 0) for f in bundle.files)
    deletions = sum(int(f.get("deletions") or 0) for f in bundle.files)
    patch_count = total_patch_lines(bundle.files)
    groups = group_files(files)
    grouped_text = "\n".join(
        f"  - {key}: " + "; ".join(values)
        for key, values in groups.items()
    ) or "  - No patch file list returned by GitHub."
    digest = "\n".join(f"  - {digest_file(f)}" for f in files[:5]) or "  - No patch file list returned by GitHub."
    return clean_block(
        f"""\
        ### PR #{bundle.number} - {pr_title(bundle)}

        - Link: {pr_url(bundle)}
        - Status/date: {pr_state(bundle)} / {pr_when(bundle)}
        - Trace source: {source_text_en(bundle)}
        - Extracted diff scope (not a manual audit): {inventory_origin} returned {total_files} files, +{additions}/-{deletions}, {patch_count} readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
        - Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
        - Key implementation inventory (machine-extracted): {implementation_en(bundle)}
        - Code diff details:
        {digest}
        - Key code excerpts:

        ```diff
        {diff_snippet(files)}
        ```

        - Extracted files (not manually reviewed):
        {grouped_text}
        - Risk and verification: {validation_en(bundle)}
        """
    )


def timeline_zh(
    bundles: list[PRBundle], existing_rows: dict[int, str] | None = None
) -> str:
    rows = ["| 日期 | PR | 状态 | 标题 | 主要文件 |", "| --- | --- | --- | --- | --- |"]
    existing_rows = existing_rows or {}
    for bundle in bundles:
        if (
            bundle.source_tags & {"existing-card-fallback", "existing-card-reuse"}
            and bundle.number in existing_rows
        ):
            rows.append(existing_rows[bundle.number])
            continue
        files = ", ".join(f"`{f.get('filename')}`" for f in top_files(bundle, 3))
        rows.append(f"| {pr_when(bundle)} | [#{bundle.number}]({pr_url(bundle)}) | {pr_state(bundle)} | {md_escape(pr_title(bundle))} | {md_escape(files)} |")
    return "\n".join(rows)


def timeline_en(
    bundles: list[PRBundle], existing_rows: dict[int, str] | None = None
) -> str:
    rows = ["| Date | PR | State | Title | Main files |", "| --- | --- | --- | --- | --- |"]
    existing_rows = existing_rows or {}
    for bundle in bundles:
        if (
            bundle.source_tags & {"existing-card-fallback", "existing-card-reuse"}
            and bundle.number in existing_rows
        ):
            rows.append(existing_rows[bundle.number])
            continue
        files = ", ".join(f"`{f.get('filename')}`" for f in top_files(bundle, 3))
        rows.append(f"| {pr_when(bundle)} | [#{bundle.number}]({pr_url(bundle)}) | {pr_state(bundle)} | {md_escape(pr_title(bundle))} | {md_escape(files)} |")
    return "\n".join(rows)


def coverage_table(files: list[str], traces: dict[int, TraceInfo], repo: str, lang: str) -> str:
    header = "| 文件 | git 追溯到的 PR |" if lang == "zh" else "| File | Git-traced PRs |"
    rows = [header, "| --- | --- |"]
    if not files:
        empty = "当前主线没有匹配到实现文件" if lang == "zh" else "No matching implementation file on current main"
        return "\n".join(rows + [f"| - | {empty} |"])
    for relpath in files[:80]:
        nums = [num for num, trace in traces.items() if relpath in trace.files]
        pr_text = ", ".join(f"[#{num}](https://github.com/{repo}/pull/{num})" for num in nums[:12])
        if len(nums) > 12:
            pr_text += f", ... ({len(nums)} total)"
        rows.append(f"| `{relpath}` | {pr_text or ('未匹配到收录的 PR' if lang == 'zh' else 'no retained PR matched this path')} |")
    if len(files) > 80:
        rows.append(f"| ... | {len(files) - 80} more files omitted from table; all were used for git tracing. |")
    return "\n".join(rows)


def no_pr_section_zh(model_title: str, framework: str, files: list[str]) -> str:
    file_note = "；".join(f"`{p}`" for p in files[:8]) if files else "当前主线没有匹配到实现文件"
    return clean_block(
        f"""\
        ## 逐 PR diff 审计卡

        ### 公开 PR 检索结论

        - 结论: 未确认到可归入 {framework} {model_title} 模型支持或优化主线的公开 PR。
        - 检索方式: 已对匹配文件执行 `git log --name-only -- <model-files>`，并检查原 history/skill 中的显式 PR 链接。
        - 覆盖文件: {file_note}
        - 后续验收: 如果该模型后续出现实现文件或 PR，必须补齐同一模板的逐 PR diff 卡。
        """
    )


def no_pr_section_en(model_title: str, framework: str, files: list[str]) -> str:
    file_note = "; ".join(f"`{p}`" for p in files[:8]) if files else "no matching implementation file on current main"
    return clean_block(
        f"""\
        ## Per-PR Diff Audit Cards

        ### Public PR search conclusion

        - Conclusion: No public PR was confirmed as part of the {framework} {model_title} model support or optimization line.
        - Search method: `git log --name-only -- <model-files>` was run on the matched files, and explicit PR links in the previous history/skill were checked.
        - Covered files: {file_note}
        - Acceptance rule: if implementation files or PRs appear later, add the same per-PR diff card format.
        """
    )


def render_history_zh(
    framework: str,
    model: str,
    files: list[str],
    traces: dict[int, TraceInfo],
    bundles: list[PRBundle],
    existing_only_count: int,
    existing_cards: dict[int, str] | None = None,
    existing_timeline_rows: dict[int, str] | None = None,
    preamble: str = "",
    source_head: str = "",
) -> str:
    title = MODEL_TITLES[model]
    repo = REPOS[framework]
    existing_cards = existing_cards or {}
    # The body is dedented line by line, so indent the preamble to match.
    preamble_block = (
        "\n".join("        " + line if line else "" for line in preamble.splitlines())
        .lstrip()
        + "\n\n"
        if preamble
        else ""
    )
    cards = "\n\n".join(
        annotate_preserved_card(existing_cards[bundle.number], bundle, "zh")
        if "existing-card-fallback" in bundle.source_tags
        and bundle.number in existing_cards
        else existing_cards[bundle.number]
        if bundle.source_tags & {"existing-card-reuse", "existing-card-keep"}
        and bundle.number in existing_cards
        else card_zh(bundle, title)
        for bundle in bundles
    )
    pr_section = f"## 逐 PR diff 审计卡\n\n{cards}" if cards else no_pr_section_zh(title, framework, files)
    traced_count = sum(1 for bundle in bundles if bundle.trace.files)
    timeline = (
        timeline_zh(bundles, existing_timeline_rows)
        if bundles
        else "| 日期 | PR | 状态 | 标题 | 主要文件 |\n| --- | --- | --- | --- | --- |\n| - | - | - | 未发现可归档 PR | - |"
    )
    commit_link = f"[{source_head[:12]}](https://github.com/{repo}/commit/{source_head})"
    cards_marker = "<!-- PR cards -->"
    body = clean_block(
        f"""\
        # {FRAMEWORK_TITLES[framework]} {title} 模型 PR 优化历史

        {preamble_block}## 模型实现文件覆盖

        {coverage_table(files, traces, repo, "zh")}

        ## PR 覆盖总览

        {f"- Git 时间线核对至 {commit_link}（{TODAY}）" if source_head else ""}
        - git 追溯 PR 数: {traced_count}
        - 原文档显式引用补充 PR 数: {existing_only_count}
        - 当前文档总 PR 数: {len(bundles)}
        - 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
        - diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

        ## 时间线

        {timeline}

        {cards_marker}

        ## 补漏结论

        - 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
        - 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
        """
    )
    return body.replace(cards_marker, pr_section, 1).strip() + "\n"


def render_history_en(
    framework: str,
    model: str,
    files: list[str],
    traces: dict[int, TraceInfo],
    bundles: list[PRBundle],
    existing_only_count: int,
    existing_cards: dict[int, str] | None = None,
    existing_timeline_rows: dict[int, str] | None = None,
    preamble: str = "",
    source_head: str = "",
) -> str:
    title = MODEL_TITLES[model]
    repo = REPOS[framework]
    existing_cards = existing_cards or {}
    # The body is dedented line by line, so indent the preamble to match.
    preamble_block = (
        "\n".join("        " + line if line else "" for line in preamble.splitlines())
        .lstrip()
        + "\n\n"
        if preamble
        else ""
    )
    cards = "\n\n".join(
        annotate_preserved_card(existing_cards[bundle.number], bundle, "en")
        if "existing-card-fallback" in bundle.source_tags
        and bundle.number in existing_cards
        else existing_cards[bundle.number]
        if bundle.source_tags & {"existing-card-reuse", "existing-card-keep"}
        and bundle.number in existing_cards
        else card_en(bundle, title)
        for bundle in bundles
    )
    pr_section = f"## Per-PR Diff Audit Cards\n\n{cards}" if cards else no_pr_section_en(title, framework, files)
    traced_count = sum(1 for bundle in bundles if bundle.trace.files)
    timeline = (
        timeline_en(bundles, existing_timeline_rows)
        if bundles
        else "| Date | PR | State | Title | Main files |\n| --- | --- | --- | --- | --- |\n| - | - | - | no archived PR found | - |"
    )
    commit_link = f"[{source_head[:12]}](https://github.com/{repo}/commit/{source_head})"
    cards_marker = "<!-- PR cards -->"
    body = clean_block(
        f"""\
        # {FRAMEWORK_TITLES[framework]} {title} Model PR Optimization History

        {preamble_block}## Implementation File Coverage

        {coverage_table(files, traces, repo, "en")}

        ## PR Coverage Summary

        {f"- Git timeline checked through {commit_link} on {TODAY}" if source_head else ""}
        - Git-traced PRs: {traced_count}
        - Extra PRs preserved from existing docs: {existing_only_count}
        - Total PRs in this document: {len(bundles)}
        - File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
        - Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

        ## Timeline

        {timeline}

        {cards_marker}

        ## Gap-Closure Notes

        - Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
        - If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
        """
    )
    return body.replace(cards_marker, pr_section, 1).strip() + "\n"


def index_tail(framework: str) -> str:
    """Keep hand-curated sections (from the first `## ` heading) of an index."""
    path = HISTORY_ROOT / framework / "README.md"
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?m)^## ", text)
    return text[match.start():].strip() if match else ""


def update_indexes(
    dry_run: bool = False, frameworks: list[str] | None = None,
    *, source_heads: dict[str, str] | None = None,
) -> None:
    if dry_run:
        print("dry-run: would update framework index READMEs", flush=True)
        return
    for framework in frameworks or list(REPOS):
        model_lines = "\n".join(
            f"- [{MODEL_TITLES[model]}]({model}/README.en.md) · [中文]({model}/README.zh.md)"
            for model in sorted(FRAMEWORK_MODEL_ORDER[framework])
        )
        head = source_heads[framework] if source_heads is not None else framework_commit(framework)
        tail = index_tail(framework)
        text = (
            f"# {FRAMEWORK_TITLES[framework]} Model PR Optimization History\n\n"
            f"Refresh: `{TODAY}`. Source head: `{REPOS[framework]}@{head}`.\n\n"
            "Current model families:\n\n"
            f"{model_lines}\n\n"
            "The [open PR watch](../open-pr-watch.md) lists proposals awaiting merge. "
            "Use the timeline in each dossier to find landed changes.\n"
        )
        if tail:
            text += "\n" + tail + "\n"
        (HISTORY_ROOT / framework / "README.md").write_text(text, encoding="utf-8")


def rebuild(
    dry_run: bool = False,
    frameworks: list[str] | None = None,
    models: list[str] | None = None,
    refetch_existing: bool = False,
) -> None:
    frameworks = frameworks or list(REPOS)
    cache = {"prs": {}} if refetch_existing else load_cache()
    source_heads = {framework: framework_commit(framework) for framework in frameworks}
    for framework, head in source_heads.items():
        all_files = git_files(framework, head)
        print(f"== {framework} ==")
        for model in FRAMEWORK_MODEL_ORDER[framework]:
            if models and model not in models:
                continue
            files = selected_files(framework, model, all_files)
            raw_traces = trace_model_prs(framework, files, head)
            traces = filter_traces_by_subject(framework, model, raw_traces)
            existing = extract_existing_prs(framework, model)
            existing_cards_zh = extract_existing_cards(framework, model, "zh")
            existing_cards_en = extract_existing_cards(framework, model, "en")
            existing_timeline_rows_zh = extract_existing_timeline_rows(
                framework, model, "zh"
            )
            existing_timeline_rows_en = extract_existing_timeline_rows(
                framework, model, "en"
            )
            source_tags: dict[int, set[str]] = defaultdict(set)
            for number in traces:
                source_tags[number].add("git-trace")
            for number in existing:
                source_tags[number].add("existing-doc")
            numbers = set(traces) | existing
            existing_only_count = sum(1 for number in existing if number not in traces)
            reuse = (
                set()
                if refetch_existing
                else reusable_existing_numbers(
                    numbers,
                    existing_cards_en,
                    existing_cards_zh,
                    existing_timeline_rows_en,
                    existing_timeline_rows_zh,
                )
            )
            to_fetch = numbers - reuse
            print(
                f"{framework}/{model}: files={len(files)} git_prs={len(traces)} "
                f"raw_git_prs={len(raw_traces)} existing_extra={existing_only_count} "
                f"reuse={len(reuse)} fetching={len(to_fetch)}",
                flush=True,
            )
            if dry_run:
                continue
            fetched = retain_existing_card_fallbacks(
                framework,
                fetch_many(framework, to_fetch, traces, source_tags, cache),
                existing_cards_en,
                existing_cards_zh,
            )
            if not refetch_existing:
                # A hand-reviewed card for a merged PR (for example one written
                # in a dated addendum without a timeline row) keeps its text;
                # the fetch only supplies the missing timeline metadata.
                for bundle in fetched:
                    if (
                        bundle.number in existing_cards_en
                        and bundle.number in existing_cards_zh
                        and card_state(existing_cards_en[bundle.number])
                        == card_state(existing_cards_zh[bundle.number])
                        == pr_state(bundle)
                        == "merged"
                    ):
                        bundle.source_tags.add("existing-card-keep")
            bundles = sorted(
                reused_bundles(
                    framework,
                    reuse,
                    traces,
                    source_tags,
                    existing_cards_en,
                    existing_cards_zh,
                ) + fetched,
                # Legacy cards often record only a day. A stable sort retains
                # their published order when no finer timestamp is available.
                key=lambda bundle: sort_key(bundle)[0],
            )
            print(f"{framework}/{model}: fetched total={len(bundles)}", flush=True)
            # Rejected issue numbers/unavailable entries without historical
            # evidence must not reappear as PRs in the file-coverage table.
            valid_numbers = {bundle.number for bundle in bundles}
            traces = {number: trace for number, trace in traces.items() if number in valid_numbers}
            existing_only_count = len(valid_numbers - traces.keys())
            model_dir = HISTORY_ROOT / framework / model
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "README.zh.md").write_text(
                render_history_zh(
                    framework,
                    model,
                    files,
                    traces,
                    bundles,
                    existing_only_count,
                    existing_cards_zh,
                    existing_timeline_rows_zh,
                    extract_preamble(framework, model, "zh"),
                    source_head=head,
                ),
                encoding="utf-8",
            )
            (model_dir / "README.en.md").write_text(
                render_history_en(
                    framework,
                    model,
                    files,
                    traces,
                    bundles,
                    existing_only_count,
                    existing_cards_en,
                    existing_timeline_rows_en,
                    extract_preamble(framework, model, "en"),
                    source_head=head,
                ),
                encoding="utf-8",
            )
            save_cache(cache)
        if models is None:
            update_indexes(dry_run=dry_run, frameworks=[framework], source_heads=source_heads)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--framework",
        action="append",
        choices=sorted(REPOS),
        help="Restrict to one framework; repeat for several (default: all).",
    )
    parser.add_argument(
        "--model",
        action="append",
        help="Restrict to one model slug; repeat for several (default: all).",
    )
    parser.add_argument(
        "--refetch-existing",
        action="store_true",
        help="Refetch and re-render merged PRs that already have audited cards.",
    )
    args = parser.parse_args()
    frameworks = args.framework or list(REPOS)
    missing = [
        str(FRAMEWORK_ROOTS[framework])
        for framework in frameworks
        if not FRAMEWORK_ROOTS[framework].exists()
    ]
    if missing:
        raise SystemExit(f"missing framework worktrees: {', '.join(missing)}")
    rebuild(
        dry_run=args.dry_run,
        frameworks=frameworks,
        models=args.model,
        refetch_existing=args.refetch_existing,
    )


if __name__ == "__main__":
    main()
