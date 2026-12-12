#!/usr/bin/env python3
"""Validate cross-framework cookbook benchmark configs.

The validator is intentionally shallow: it proves that every config can be
loaded, translated into bounded candidate commands, and checked against the
known server flag surface. It does not launch model servers.
"""

from __future__ import annotations

import argparse
import itertools
import math
import re
import shlex
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import yaml

FRAMEWORKS = ("sglang", "vllm", "tensorrt_llm", "tokenspeed")
ALLOWED_SOURCE_KINDS = {"llm_serving_cookbook"}

SEQUENCE_LIMIT_KEY = {
    "sglang": "context_length",
    "vllm": "max_model_len",
    "tensorrt_llm": "max_seq_len",
    "tokenspeed": "max_model_len",
}

ALLOWED_SLA_KEYS = {
    "max_p50_ttft_ms",
    "max_p50_tpot_ms",
    "min_success_rate",
    "max_p50_e2e_ms",
    "max_p50_itl_ms",
    "max_p99_itl_ms",
}

DEPRECATED_SLA_KEYS = {
    "max_p99_ttft_ms": "max_p50_ttft_ms",
    "max_p99_tpot_ms": "max_p50_tpot_ms",
    "max_p99_e2e_ms": "max_p50_e2e_ms",
    "max_ttft_ms": "max_p50_ttft_ms",
    "max_tpot_ms": "max_p50_tpot_ms",
    "max_e2e_ms": "max_p50_e2e_ms",
}

STATIC_SERVER_FLAGS = {
    "sglang": {
        "bf16_gemm_backend",
        "cuda_graph_backend_prefill",
        "cuda_graph_max_bs_decode",
        "enable_dp_lm_head",
        "enable_multi_layer_eagle",
        "enable_unified_memory",
        "ep",
        "flashinfer_allreduce_fusion_backend",
        "grammar_backend",
        "language_model_only",
        "mamba_radix_cache_strategy",
        "qsa_indexer_dtype",
        "served_model_name",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "speculative_num_steps",
        "swa_full_tokens_ratio",
        "tokenizer_worker_num",
        "tp",
        "attn_dp_size",
        "moe_a2a_backend",
        "dsa_prefill_backend",
        "dsa_decode_backend",
        "quantization",
        "linear_attn_prefill_backend",
        "linear_attn_decode_backend",
        "mamba_ssm_dtype",
        "fp8_gemm_backend",
        "revision",
        "json_model_override_args",
        "page_size",
        "attention_backend",
        "chunked_prefill_size",
        "context_length",
        "decode_attention_backend",
        "dllm_algorithm",
        "dtype",
        "enable_multimodal",
        "enable_symm_mem",
        "ep_size",
        "host",
        "kv_cache_dtype",
        "max_prefill_tokens",
        "max_running_requests",
        "mem_fraction_static",
        "model_loader_extra_config",
        "model_path",
        "moe_runner_backend",
        "nnodes",
        "port",
        "pp_size",
        "prefill_attention_backend",
        "reasoning_parser",
        "schedule_policy",
        "speculative_algorithm",
        "tool_call_parser",
        "tp_size",
        "trust_remote_code",
    },
    "vllm": {
        "data_parallel_backend",
        "disable_custom_all_reduce",
        "distributed_executor_backend",
        "enable_auto_tool_choice",
        "reasoning_parser",
        "revision",
        "spec_method",
        "spec_tokens",
        "tokenizer_revision",
        "tool_call_parser",
        "block_size",
        "dtype",
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "gpu_memory_utilization",
        "host",
        "kv_cache_dtype",
        "long_prefill_token_threshold",
        "max_model_len",
        "max_num_batched_tokens",
        "max_num_seqs",
        "pipeline_parallel_size",
        "port",
        "tensor_parallel_size",
        "trust_remote_code",
    },
    "tensorrt_llm": {
        "kv_cache_dtype",
        "enable_chunked_prefill",
        "enable_attention_dp",
        "context_parallel_size",
        "cp_size",
        "backend",
        "ep_size",
        "extra_llm_api_options",
        "free_gpu_memory_fraction",
        "host",
        "kv_cache_free_gpu_memory_fraction",
        "max_batch_size",
        "max_num_tokens",
        "max_seq_len",
        "port",
        "pp_size",
        "tp_size",
        "trust_remote_code",
    },
    "tokenspeed": {
        "attention_backend",
        "attn_tp_size",
        "chunked_prefill_size",
        "comm_fusion_max_num_tokens",
        "disable_cuda_graph_padding",
        "dtype",
        "enable_allreduce_fusion",
        "enable_expert_parallel",
        "enable_prefix_caching",
        "gpu_memory_utilization",
        "host",
        "kv_cache_dtype",
        "max_model_len",
        "max_num_seqs",
        "max_prefill_tokens",
        "max_total_tokens",
        "mla_chunk_multiplier",
        "moe_backend",
        "moe_tp_size",
        "port",
        "quantization",
        "reasoning_parser",
        "revision",
        "tokenizer",
        "speculative_algorithm",
        "speculative_config",
        "speculative_draft_model_path",
        "speculative_num_draft_tokens",
        "speculative_num_steps",
        "tensor_parallel_size",
        "tool_call_parser",
        "trust_remote_code",
    },
}

NEGATIVE_FLAGS = {
    ("vllm", "enable_chunked_prefill"): "--no-enable-chunked-prefill",
    ("vllm", "enable_prefix_caching"): "--no-enable-prefix-caching",
    ("vllm", "trust_remote_code"): "--no-trust-remote-code",
    ("tokenspeed", "enable_prefix_caching"): "--disable-prefix-caching",
}

HELP_FILE_HINTS = {
    "sglang": ("sglang", "launch"),
    "vllm": ("vllm", "serve"),
    "tensorrt_llm": ("trtllm", "serve"),
    "tokenspeed": ("tokenspeed", "serve"),
}


def flag_name(framework: str, key: str) -> str:
    if framework in {"sglang", "vllm", "tokenspeed"}:
        return "--" + key.replace("_", "-")
    return "--" + key


def _rendered_flag(framework: str, key: str, value: Any) -> str | None:
    if value is None:
        return None
    if value is False:
        return NEGATIVE_FLAGS.get((framework, key))
    return flag_name(framework, key)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return [value]


def _enabled(config: dict[str, Any], framework: str) -> bool:
    return bool(config.get("frameworks", {}).get(framework, {}).get("enabled", False))


def _max_required_sequence(dataset: dict[str, Any]) -> int:
    input_len = dataset.get("input_len")
    output_len = dataset.get("output_len")
    if not isinstance(input_len, list) or not isinstance(output_len, list):
        raise ValueError("dataset.input_len and dataset.output_len must be lists")
    if len(input_len) != len(output_len):
        raise ValueError("dataset.input_len and dataset.output_len must be aligned")
    if not input_len:
        raise ValueError("dataset.input_len and dataset.output_len must not be empty")
    return max(int(i) + int(o) for i, o in zip(input_len, output_len, strict=True))


def _candidate_dicts(
    base_flags: dict[str, Any],
    search_space: dict[str, Any],
    limit: int,
    *,
    command_for: Callable[[dict[str, Any]], str] | None = None,
) -> list[dict[str, Any]]:
    candidates = []
    signatures = []
    keys = list(search_space)
    values = [_as_list(search_space[key]) for key in keys]
    combinations = (
        base_flags | dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*values)
    )
    for flags in itertools.chain([dict(base_flags)], combinations):
        signature = command_for(flags) if command_for else flags
        if signature in signatures:
            continue
        signatures.append(signature)
        candidates.append(flags)
        if len(candidates) >= limit:
            break
    return candidates


def _command_tokens(
    framework: str,
    config: dict[str, Any],
    flags: dict[str, Any],
) -> list[str]:
    server = config["frameworks"][framework]
    command = shlex.split(server["server_command"])
    model = config["model"]["name"]

    if framework in {"vllm", "tensorrt_llm", "tokenspeed"}:
        command.append(model)

    for key, value in flags.items():
        flag = _rendered_flag(framework, key, value)
        if flag is None:
            continue
        command.append(flag)
        if not isinstance(value, bool):
            command.append(str(value))

    return command


def render_command(
    framework: str, config: dict[str, Any], flags: dict[str, Any]
) -> str:
    return shlex.join(_command_tokens(framework, config, flags))


def tokenizer_command(config: dict[str, Any]) -> str | None:
    """Prepare a plan's separately pinned client tokenizer without the model weights."""
    dest = config.get("benchmark", {}).get("tokenizer", "")
    flags = config["frameworks"].get("sglang", {}).get("base_server_flags", {})
    revision = flags.get("revision", "")
    model = config["model"]
    if not (
        isinstance(dest, str)
        and dest.startswith("./tokenizers/")
        and isinstance(revision, str)
        and re.fullmatch(r"[0-9a-f]{40}", revision)
        and model.get("tokenizer") == flags.get("model_path")
        and model.get("tokenizer")
    ):
        return None
    return shlex.join(
        [
            "hf",
            "download",
            model["tokenizer"],
            "--revision",
            revision,
            "--local-dir",
            dest,
            "--include",
            "*.json",
            "*.jinja",
            "*.jinja2",
            "*.model",
            "*.tiktoken",
            "*.py",
            "*.txt",
            "*.vocab",
            "*.bpe",
        ]
    )


def _extract_help_flags(text: str) -> set[str]:
    return {
        item.lstrip("-") for item in re.findall(r"--[A-Za-z0-9][A-Za-z0-9_-]*", text)
    }


def load_help_flags(help_dir: Path) -> dict[str, set[str]]:
    help_flags: dict[str, set[str]] = {}
    for framework, hints in HELP_FILE_HINTS.items():
        matches = []
        for path in help_dir.rglob("*.txt"):
            name = path.name.lower()
            if all(hint in name for hint in hints) or (
                framework == "sglang" and "sglang" in name and "serve" in name
            ):
                matches.append(path)
        if matches:
            flags: set[str] = set()
            for path in matches:
                text = path.read_text(encoding="utf-8", errors="replace")
                flags.update(_extract_help_flags(text))
            if flags:
                help_flags[framework] = flags
    return help_flags


def _known_flag(
    framework: str,
    key: str,
    help_flags: dict[str, set[str]] | None,
    values: list[Any],
) -> bool:
    static_keys = STATIC_SERVER_FLAGS[framework]
    if key not in static_keys:
        return False
    if not help_flags or framework not in help_flags:
        return True

    if (
        framework == "tensorrt_llm"
        and key == "backend"
        and "backend" not in help_flags[framework]
    ):
        return True  # compatibility option deprecated on PyTorch-only current CLI
    for value in values:
        flag = _rendered_flag(framework, key, value)
        if flag is None:
            continue
        concrete = flag[2:]
        aliases = {concrete, concrete.replace("-", "_"), concrete.replace("_", "-")}
        if not aliases & help_flags[framework]:
            return False
    return True


def _validate_framework(
    config: dict[str, Any],
    framework: str,
    help_flags: dict[str, set[str]] | None,
    max_candidates: int,
) -> list[str]:
    errors: list[str] = []
    server = config["frameworks"].get(framework)
    if not isinstance(server, dict):
        return [f"missing frameworks.{framework}"]
    if not server.get("enabled", False):
        if server.get("support_status") != "not_verified_at_recorded_head":
            return [
                f"{framework}: disabled sections must set "
                "support_status to not_verified_at_recorded_head"
            ]
        return []

    base_flags = server.get("base_server_flags")
    search_space = server.get("search_space")
    if not isinstance(base_flags, dict):
        errors.append(f"{framework}: base_server_flags must be a mapping")
        base_flags = {}
    if not isinstance(search_space, dict):
        errors.append(f"{framework}: search_space must be a mapping")
        search_space = {}
    server_command_is_valid = isinstance(server.get("server_command"), str)
    if not server_command_is_valid:
        errors.append(f"{framework}: server_command must be a string")

    for key in set(base_flags) | set(search_space):
        values = [base_flags.get(key), *_as_list(search_space.get(key))]
        if not _known_flag(framework, key, help_flags, values):
            errors.append(f"{framework}: unknown or unsupported server flag {key!r}")

    if framework == "tensorrt_llm":
        if server.get("backend_policy") != "fixed_pytorch":
            errors.append("tensorrt_llm: backend_policy must be fixed_pytorch")
        if base_flags.get("backend", "pytorch") != "pytorch":
            errors.append("tensorrt_llm: base backend must be pytorch")
        if "backend" in search_space:
            errors.append("tensorrt_llm: backend must not appear in search_space")

    can_render = server_command_is_valid and isinstance(
        config.get("model", {}).get("name"), str
    )
    if can_render:
        render = partial(render_command, framework, config)
        for candidate in _candidate_dicts(
            base_flags, search_space, max_candidates, command_for=render
        ):
            if not render(candidate):
                errors.append(f"{framework}: rendered an empty command")

    return errors


def validate_config(
    path: Path,
    help_flags: dict[str, set[str]] | None = None,
) -> list[str]:
    errors: list[str] = []
    try:
        config = load_yaml(path)
    except Exception as exc:  # noqa: BLE001
        return [str(exc)]

    if config.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if not isinstance(config.get("model", {}).get("name"), str):
        errors.append("model.name must be set")
    if config.get("source", {}).get("kind") not in ALLOWED_SOURCE_KINDS:
        errors.append(f"source.kind must be one of {sorted(ALLOWED_SOURCE_KINDS)}")

    try:
        required_sequence = _max_required_sequence(config["dataset"])
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))
        required_sequence = 0

    search = config.get("search")
    if not isinstance(search, dict):
        errors.append("search must be a mapping")
        max_candidates = 1
    else:
        try:
            max_candidates = int(search.get("max_candidates_per_framework", 0))
        except (TypeError, ValueError):
            errors.append("search.max_candidates_per_framework must be an integer")
            max_candidates = 1
        if max_candidates < 1:
            errors.append("search.max_candidates_per_framework must be positive")
            max_candidates = 1

    frameworks = config.get("frameworks")
    if not isinstance(frameworks, dict):
        return errors + ["frameworks must be a mapping"]

    for framework in FRAMEWORKS:
        errors.extend(
            _validate_framework(config, framework, help_flags, max_candidates)
        )

    for framework in FRAMEWORKS:
        if not _enabled(config, framework):
            continue
        key = SEQUENCE_LIMIT_KEY[framework]
        fw = frameworks[framework]
        base_flags = fw.get("base_server_flags", {}) or {}
        search_space = fw.get("search_space", {}) or {}
        if not isinstance(base_flags, dict) or not isinstance(search_space, dict):
            continue

        try:
            if framework == "sglang":
                base_value = int(base_flags.get(key, required_sequence))
            elif framework == "tokenspeed":
                # Unset --max-model-len reads the checkpoint's context length.
                model_limit = config.get("model", {}).get("context_length", 0)
                base_value = int(base_flags.get(key, model_limit))
            else:
                base_value = int(base_flags.get(key, 0))
        except (TypeError, ValueError):
            errors.append(f"{framework}: base {key} is not an integer")
            continue
        if base_value < required_sequence:
            errors.append(
                f"{framework}: base {key} ({base_value}) is smaller than the largest dataset scenario ({required_sequence})"
            )

        if key in search_space:
            for value in _as_list(search_space[key]):
                try:
                    if int(value) < required_sequence:
                        errors.append(
                            f"{framework}: search_space {key} candidate {value} is smaller than the largest dataset scenario ({required_sequence})"
                        )
                except (TypeError, ValueError):
                    errors.append(
                        f"{framework}: search_space {key} candidate {value!r} is not an integer"
                    )

    sla_block = (
        config.get("benchmark", {}).get("sla")
        if isinstance(config.get("benchmark"), dict)
        else None
    )
    if sla_block is None:
        sla_block = config.get("sla")
    if sla_block is not None and not isinstance(sla_block, dict):
        errors.append("sla: expected a mapping of thresholds")
    if isinstance(sla_block, dict):
        for key, value in sla_block.items():
            if key in DEPRECATED_SLA_KEYS:
                errors.append(
                    f"sla: {key!r} is deprecated; use {DEPRECATED_SLA_KEYS[key]!r} (see references/result-schema.md)"
                )
            elif key not in ALLOWED_SLA_KEYS:
                errors.append(
                    f"sla: unknown key {key!r}; allowed keys are {sorted(ALLOWED_SLA_KEYS)}"
                )

            elif (
                type(value) not in (int, float)
                or (isinstance(value, float) and not math.isfinite(value))
                or value < 0
                or (key == "min_success_rate" and value > 1)
            ):
                errors.append(f"sla: invalid threshold for {key}: {value!r}")

    return errors


def iter_config_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.rglob("*.yaml")))
            files.extend(sorted(path.rglob("*.yml")))
        else:
            files.append(path)
    return sorted(dict.fromkeys(files))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--help-dir", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--print-commands",
        action="store_true",
        help="Print the baseline for each enabled framework",
    )
    output.add_argument(
        "--print-candidates",
        action="store_true",
        help="Print every distinct candidate command in the bounded sweep",
    )
    parser.add_argument(
        "--print-tokenizer-commands",
        action="store_true",
        help="Print downloads for plans with a separate, revision-pinned client tokenizer",
    )
    args = parser.parse_args()

    help_flags = load_help_flags(args.help_dir) if args.help_dir else None
    failed = False
    for path in iter_config_files(args.paths):
        errors = validate_config(path, help_flags)
        if errors:
            failed = True
            for error in errors:
                print(f"{path}: {error}")
            continue

        if (
            args.print_tokenizer_commands
            or args.print_commands
            or args.print_candidates
        ):
            config = load_yaml(path)
            if args.print_tokenizer_commands and (command := tokenizer_command(config)):
                print(f"# {path.name} client tokenizer")
                print(command)
        if args.print_commands or args.print_candidates:
            limit = int(config["search"].get("max_candidates_per_framework", 1))
            for framework in FRAMEWORKS:
                if not _enabled(config, framework):
                    continue
                server = config["frameworks"][framework]
                render = partial(render_command, framework, config)
                candidates = _candidate_dicts(
                    server["base_server_flags"],
                    server["search_space"],
                    limit if args.print_candidates else 1,
                    command_for=render,
                )
                for index, candidate in enumerate(candidates, start=1):
                    label = (
                        f" candidate {index}/{len(candidates)}"
                        if args.print_candidates
                        else ""
                    )
                    print(f"# {path.name} {framework}{label}")
                    print(render(candidate))

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
