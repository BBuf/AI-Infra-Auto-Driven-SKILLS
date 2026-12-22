#!/usr/bin/env python3
"""LLM Serving Capacity Analyzer — parse serving logs, decompose GPU memory, estimate max concurrency.

Usage:
  # Analyze from log file (SGLang)
  python3 capacity_analyzer.py --log-file /path/to/sglang.log

  # With nvidia-smi per-rank data
  python3 capacity_analyzer.py --log-file /path/to/sglang.log --nvidia-smi-file /path/to/smi.txt

  # With model config for KV cache byte estimation
  python3 capacity_analyzer.py --log-file /path/to/sglang.log --config-json /path/to/config.json

  # Specify GPU type (if not inferable from log)
  python3 capacity_analyzer.py --log-file /path/to/sglang.log --gpu h20

  # JSON output for automation
  python3 capacity_analyzer.py --log-file /path/to/sglang.log --format json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.join(SCRIPT_DIR, "..")
REF_DIR = os.path.join(SKILL_DIR, "references")
GPU_SPECS_PATH = os.path.join(REF_DIR, "gpu-specs.json")

# ---------------------------------------------------------------------------
# GPU specs loader
# ---------------------------------------------------------------------------


def load_gpu_specs() -> Dict:
    """Load bundled GPU specs."""
    if os.path.exists(GPU_SPECS_PATH):
        with open(GPU_SPECS_PATH) as f:
            return json.load(f)
    return {}


GPU_ALIAS = {
    "b300": "b300",
    "gb300": "gb300",
    "gb200": "gb200",
    "h20-3e": "h20-3e",
    "h800": "h800",
    "l20-48gb": "l20-48gb",
    "rtx-pro-6000": "rtx-pro-6000",
    "rtx5090": "rtx5090",
    "dgx-spark": "dgx-spark",
    "mi300x": "mi300x",
    "mi325x": "mi325x",
    "mi350x": "mi350x",
    "mi355x": "mi355x",
    "h20": "h20",
    "h20-sxm": "h20",
    "l20n": "l20n",
    "l20": "l20-48gb",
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
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ServerArgs:
    """Key serving parameters extracted from server_args line."""

    model_path: str = ""
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    mem_fraction_static: Optional[float] = None
    kv_cache_dtype: str = "auto"
    cuda_graph_max_bs: int = 0
    disable_radix_cache: bool = False
    context_length: Optional[int] = None
    page_size: int = 1
    swa_full_tokens_ratio: Optional[float] = None
    attn_dp_size: Optional[int] = None
    attn_cp_size: int = 1
    dcp_size: int = 1
    enable_dp_attention: bool = False


@dataclass
class MemCheckpoint:
    """A memory data point extracted from the log."""

    rank: int
    label: str  # e.g. "load_weight_begin", "memory_pool_end", "cuda_graph_end"
    avail_gb: float
    extra: Dict = field(default_factory=dict)


@dataclass
class MemoryProfiling:
    """Parsed from 'Memory profiling:' line (newer sglang versions)."""

    rank: int
    available_gpu_memory_gb: float
    total_gpu_memory_gb: float
    mem_fraction_static: float
    rest_memory_gb: float


@dataclass
class SwKvMemoryCalc:
    """Parsed from 'SW KV memory calculation:' line (SWA models)."""

    rank: int
    bytes_per_full_token: float
    available_bytes_gb: float
    full_token: int
    fixed_reservations_gib: Dict[str, float] = field(default_factory=dict)


@dataclass
class CudaGraphInfo:
    """Parsed from 'Capture cuda graph end.' line."""

    rank: int
    mem_usage_gb: float
    avail_gb: float
    elapsed_s: float = 0.0


@dataclass
class FinalInfo:
    """Parsed from the final 'max_total_num_tokens=' line."""

    max_total_num_tokens: int = 0
    chunked_prefill_size: int = 0
    max_prefill_tokens: int = 0
    max_running_requests: Optional[int] = None
    context_len: int = 0
    available_gpu_mem_gb: float = 0.0


@dataclass
class VllmMemoryInfo:
    """Memory and KV capacity fields emitted by current vLLM startup logs."""

    consumed_gib: Optional[float] = None
    peak_activation_gib: Optional[float] = None
    total_memory_gib: Optional[float] = None
    max_num_seqs: Optional[int] = None
    worker: Optional[str] = None
    initial_free_gib: Optional[float] = None
    requested_utilization: Optional[float] = None
    requested_memory_gib: Optional[float] = None
    model_loading_gib: Optional[float] = None
    available_kv_cache_gib: Optional[float] = None
    cuda_graph_gib: Optional[float] = None
    gpu_kv_cache_tokens: Optional[int] = None
    max_model_len: Optional[int] = None
    maximum_concurrency: Optional[float] = None
    kv_capacity_scope: Optional[str] = None
    max_num_active_seqs: Optional[int] = None


@dataclass
class NvidiaSmiEntry:
    """One row from nvidia-smi query output."""

    index: int
    memory_used_mib: int
    memory_free_mib: int


@dataclass
class ModelConfig:
    """Key model parameters from config.json for KV cache calculation."""

    num_hidden_layers: int = 0
    hidden_size: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    head_dim: int = 0
    attention_type: str = "gqa"
    # MLA specific
    kv_lora_rank: int = 0  # compressed KV latent (distinct from query LoRA)
    qk_rope_head_dim: int = 0
    # SWA/CSA/HCA specific
    compress_ratios: List = field(default_factory=list)
    mhc_bottleneck_dim: int = 0
    # MoE
    moe: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    # Hybrid GDN layers keep recurrent state per slot.
    full_attention_layers: Optional[int] = None
    qsa_indexer_budget: Optional[int] = None
    qsa_compress_ratio: Optional[int] = None


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------


def parse_server_args(line: str) -> ServerArgs:
    """Extract key serving parameters from the server_args= line."""
    args = ServerArgs()
    if "server_args={" in line:
        try:
            values = ast.literal_eval(line.split("server_args=", 1)[1].strip())
        except (ValueError, SyntaxError):
            values = {}
        for key in args.__dataclass_fields__:
            if key in values:
                setattr(args, key, values[key])
        args.cuda_graph_max_bs = values.get(
            "cuda_graph_max_bs_decode", args.cuda_graph_max_bs
        )
        return args

    m = re.search(r"model_path='([^']*)'", line)
    if m:
        args.model_path = m.group(1)

    for param, attr, conv in [
        (r"tp_size=(\d+)", "tp_size", int),
        (r"pp_size=(\d+)", "pp_size", int),
        (r"dp_size=(\d+)", "dp_size", int),
        (r"ep_size=(\d+)", "ep_size", int),
        (r"mem_fraction_static=([\d.]+)", "mem_fraction_static", float),
        (r"kv_cache_dtype='([^']*)'", "kv_cache_dtype", str),
        (r"cuda_graph_max_bs=(\d+)", "cuda_graph_max_bs", int),
        (r"page_size=(\d+)", "page_size", int),
        (r"attn_dp_size=(\d+)", "attn_dp_size", int),
        (r"attn_cp_size=(\d+)", "attn_cp_size", int),
        (r"dcp_size=(\d+)", "dcp_size", int),
    ]:
        m = re.search(r"\b" + param, line)
        if m:
            setattr(args, attr, conv(m.group(1)))

    if "disable_radix_cache=True" in line:
        args.disable_radix_cache = True
    args.enable_dp_attention = "enable_dp_attention=True" in line

    m = re.search(r"context_length=(\d+)", line)
    if m and m.group(1) != "None":
        args.context_length = int(m.group(1))

    m = re.search(r"swa_full_tokens_ratio=([\d.]+)", line)
    if m and m.group(1) != "None":
        args.swa_full_tokens_ratio = float(m.group(1))

    return args


def _tp_rank(prefix: str) -> int:
    match = re.search(r"\bTP(\d+)\b", prefix)
    return int(match.group(1)) if match else 0


def parse_load_weight_begin(line: str) -> Optional[MemCheckpoint]:
    """Parse: [timestamp TP0] Load weight begin. avail mem=93.61 GB"""
    m = re.search(r"\[([^\]]*)\]\s+Load weight begin\.\s+avail mem=([\d.]+)\s+GB", line)
    if m:
        return MemCheckpoint(
            rank=_tp_rank(m.group(1)),
            label="load_weight_begin",
            avail_gb=float(m.group(2)),
        )
    return None


def parse_memory_profiling(line: str) -> Optional[MemoryProfiling]:
    """Parse: [timestamp TP0] Memory profiling: available_gpu_memory=57.01 GB, total_gpu_memory=93.58 GB, mem_fraction_static=0.60, rest_memory=19.58 GB"""
    m = re.search(
        r"\[([^\]]*)\]\s+Memory profiling:\s+"
        r"available_gpu_memory=([\d.]+)\s+GB,\s+"
        r"total_gpu_memory=([\d.]+)\s+GB,\s+"
        r"mem_fraction_static=([\d.]+),\s+"
        r"rest_memory=([\d.]+)\s+GB",
        line,
    )
    if m:
        return MemoryProfiling(
            rank=_tp_rank(m.group(1)),
            available_gpu_memory_gb=float(m.group(2)),
            total_gpu_memory_gb=float(m.group(3)),
            mem_fraction_static=float(m.group(4)),
            rest_memory_gb=float(m.group(5)),
        )
    return None


def parse_sw_kv_memory_calc(line: str) -> Optional[SwKvMemoryCalc]:
    """Parse: [timestamp TP0] SW KV memory calculation: bytes_per_full_token=15955.85, available_bytes=19.58 GB, full_token=1317632

    Also matches legacy format: [timestamp TP0] DSv4 memory calculation: ...
    """
    if re.search(r"(?:DSV4|SW KV) memory calculation:", line, re.I):
        fields = dict(
            re.findall(
                r"(bytes_per_full_token|available_bytes|full_token)=([\d.]+)", line
            )
        )
        if len(fields) == 3:
            return SwKvMemoryCalc(
                rank=_tp_rank(line),
                bytes_per_full_token=float(fields["bytes_per_full_token"]),
                available_bytes_gb=float(fields["available_bytes"]),
                full_token=int(fields["full_token"]),
                fixed_reservations_gib={
                    name: float(value)
                    for name, value in re.findall(
                        r"\b(\w+_fixed)=([\d.]+)\s+GB\b", line
                    )
                },
            )
    return None


def parse_memory_pool_end(line: str) -> Optional[MemCheckpoint]:
    """Parse: [timestamp TP0] Memory pool end. avail mem=10.18 GB"""
    m = re.search(r"\[([^\]]*)\]\s+Memory pool end\.\s+avail mem=([\d.]+)\s+GB", line)
    if m:
        return MemCheckpoint(
            rank=_tp_rank(m.group(1)),
            label="memory_pool_end",
            avail_gb=float(m.group(2)),
        )
    return None


def parse_cuda_graph_end(line: str) -> Optional[CudaGraphInfo]:
    """Parse: [timestamp TP0] Capture cuda graph end. Time elapsed: 54.61 s. mem usage=1.93 GB. avail mem=8.16 GB."""
    if re.search(r"Capture .*cuda graph end\.", line, re.I):
        elapsed = re.search(r"(?:Time elapsed:|elapsed=)\s*([\d.]+)\s*s", line)
        usage = re.search(r"mem usage=([\d.]+)\s*GB", line)
        avail = re.search(r"avail mem=([\d.]+)\s*GB", line)
        if elapsed and usage and avail:
            return CudaGraphInfo(
                _tp_rank(line), float(usage[1]), float(avail[1]), float(elapsed[1])
            )
    return None


def parse_max_total_tokens(line: str) -> Optional[FinalInfo]:
    """Parse: [timestamp TP0] max_total_num_tokens=3080960, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=256, context_len=1048576, available_gpu_mem=8.16 GB"""
    m = re.search(
        r"max_total_num_tokens=(\d+),\s+"
        r"chunked_prefill_size=(-?\d+),\s+"
        r"max_prefill_tokens=(\d+),\s+"
        r"max_running_requests=(\d+),\s+"
        r"context_len=(\d+),\s+"
        r"available_(?:gpu|cpu)_mem=([\d.]+)\s+GB",
        line,
    )
    if m:
        return FinalInfo(
            max_total_num_tokens=int(m.group(1)),
            chunked_prefill_size=int(m.group(2)),
            max_prefill_tokens=int(m.group(3)),
            max_running_requests=int(m.group(4)),
            context_len=int(m.group(5)),
            available_gpu_mem_gb=float(m.group(6)),
        )
    return None


def parse_vllm_memory_line(
    line: str, info: VllmMemoryInfo, include_device: bool = True
) -> bool:
    """Parse one current vLLM startup-memory line into ``info``."""
    matched = False
    if "non-default args:" in line:
        try:
            # The dictionary can contain reprs such as ProfilerConfig(...).
            # Read explicit admission settings without evaluating unrelated values.
            config = ast.parse(
                line.split("non-default args:", 1)[1].strip(), mode="eval"
            ).body
            if isinstance(config, ast.Dict):
                caps = {}
                for key, value in zip(config.keys, config.values):
                    if not isinstance(key, ast.Constant) or key.value not in (
                        "max_num_seqs",
                        "max_num_active_seqs",
                    ):
                        continue
                    if (
                        isinstance(value, ast.Constant)
                        and type(value.value) is int
                        and value.value > 0
                    ):
                        caps[key.value] = value.value
                info.max_num_seqs = caps.get("max_num_seqs")
                info.max_num_active_seqs = caps.get("max_num_active_seqs")
        except (ValueError, SyntaxError):
            pass
    m = re.search(r"(\b\w+(?: \+ host)?) KV cache size:\s*([\d,]+)\s*tokens", line)
    if m:
        info.kv_capacity_scope = m.group(1)
        info.gpu_kv_cache_tokens = int(m.group(2).replace(",", ""))
        matched = True

    m = re.search(
        r"Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*" r"([\d.]+)x",
        line,
    )
    if m:
        info.max_model_len = int(m.group(1).replace(",", ""))
        info.maximum_concurrency = float(m.group(2))
        matched = True

    if not include_device:
        return matched

    m = re.search(
        r"Free memory on device \(([\d.]+)/([\d.]+) GiB\).*?utilization is \(([\d.]+), ([\d.]+) GiB\).*?([\d.]+) GiB for CUDAGraph memory.*?in use is ([\d.]+) GiB",
        line,
    )
    if m:
        consumed = re.search(
            r"Actual usage is ([\d.]+) GiB for consumed memory.*?([\d.]+) GiB for peak activation",
            line,
        )
        if consumed:
            info.consumed_gib, info.peak_activation_gib = map(float, consumed.groups())
        (
            info.initial_free_gib,
            info.total_memory_gib,
            info.requested_utilization,
            info.requested_memory_gib,
            info.cuda_graph_gib,
            info.available_kv_cache_gib,
        ) = map(float, m.groups())
        matched = True
    m = re.search(
        r"Initial free memory ([\d.]+) GiB, reserved ([\d.]+) GiB memory for KV Cache",
        line,
    )
    if m:
        info.initial_free_gib, info.available_kv_cache_gib = map(float, m.groups())
        matched = True
    m = re.search(r"CUDA graph pool memory: ([\d.]+) GiB \(actual\)", line)
    if m:
        info.cuda_graph_gib = float(m[1])
        matched = True

    m = re.search(
        r"Initial free memory:\s*([\d.]+)\s*GiB;\s*"
        r"Requested memory:\s*([\d.]+)\s*\(util\),\s*([\d.]+)\s*GiB",
        line,
    )
    if m:
        info.initial_free_gib = float(m.group(1))
        info.requested_utilization = float(m.group(2))
        info.requested_memory_gib = float(m.group(3))
        matched = True

    m = re.search(
        r"Model loading took\s*([\d.]+)\s*GiB(?:\s+memory)?(?:\s+and|\b)",
        line,
    )
    if m:
        info.model_loading_gib = float(m.group(1))
        matched = True

    m = re.search(r"Available KV cache memory:\s*([\d.]+)\s*GiB", line)
    if m:
        info.available_kv_cache_gib = float(m.group(1))
        matched = True

    m = re.search(
        r"Graph capturing finished in\s*[\d.]+\s*secs?,\s*took\s*([\d.]+)\s*GiB",
        line,
    )
    if m:
        info.cuda_graph_gib = float(m.group(1))
        matched = True

    return matched


def parse_nvidia_smi(text: str) -> List[NvidiaSmiEntry]:
    """Parse nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader output."""
    entries = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                idx = int(parts[0])
                used = int(re.sub(r"\s*MiB", "", parts[1]))
                free = int(re.sub(r"\s*MiB", "", parts[2]))
                entries.append(
                    NvidiaSmiEntry(
                        index=idx, memory_used_mib=used, memory_free_mib=free
                    )
                )
            except (ValueError, IndexError):
                continue
    return entries


# ---------------------------------------------------------------------------
# Log processing
# ---------------------------------------------------------------------------


@dataclass
class ParsedLog:
    """All extracted data from a serving log."""

    server_args: Optional[ServerArgs] = None
    startup_warning: Optional[str] = None
    sglang_worker: Optional[str] = None
    kv_page_size: Optional[int] = None
    checkpoints: List[MemCheckpoint] = field(default_factory=list)
    memory_profilings: List[MemoryProfiling] = field(default_factory=list)
    sw_kv_calcs: List[SwKvMemoryCalc] = field(default_factory=list)
    cuda_graphs: List[CudaGraphInfo] = field(default_factory=list)
    final_info: Optional[FinalInfo] = None
    weight_allocations: Dict[int, float] = field(default_factory=dict)
    kv_allocations: Dict[int, float] = field(default_factory=dict)
    kv_storage_dtypes: dict[int, set[str]] = field(default_factory=dict)
    qsa_indexer_dtypes: dict[int, tuple[str, str]] = field(default_factory=dict)
    mamba_allocations: Dict[int, float] = field(default_factory=dict)
    gdn_ring_allocations: Dict[int, float] = field(default_factory=dict)
    post_capture_allocations: Dict[int, float] = field(default_factory=dict)
    kv_va_ranks: set = field(default_factory=set)
    framework: str = "unknown"  # "sglang" or "vllm"
    vllm: VllmMemoryInfo = field(default_factory=VllmMemoryInfo)

    def sw_kv_for_rank(self, rank: int) -> Optional[SwKvMemoryCalc]:
        return next((entry for entry in self.sw_kv_calcs if entry.rank == rank), None)

    def memory_profile_for_rank(self, rank: int) -> Optional[MemoryProfiling]:
        return next(
            (entry for entry in self.memory_profilings if entry.rank == rank), None
        )


VLLM_WORKER_PREFIX = re.compile(r"\((Worker(?:_(?:DP|PP|PCP|TP|DCP|EP)\d+)+) pid=\d+\)")


def vllm_worker_tp(worker: str) -> int:
    match = re.search(r"_TP(\d+)(?:_|$)", worker)
    return int(match[1]) if match else 0


# The scheduler prints the parallel coordinates at the end of its logger prefix.
SGLANG_COORD = r"(?:DP|PP|ATTN_CP|MOE_DP|TP|EP)\d+"
SGLANG_WORKER = re.compile(
    rf"(?:\[|[ \t])({SGLANG_COORD}(?:[ \t]+{SGLANG_COORD})*)(?:[ \t]+PID\d+)?\]"
)


def sglang_capacity_group(worker: str) -> tuple[str, ...]:
    # The scheduler logs capacity on TP0 of each pipeline stage and replica.
    return tuple(axis for axis in worker.split() if axis.startswith(("DP", "PP")))


SGLANG_STARTUP_ARGS = re.compile(
    r"^(?:\[[^\]]+\]\s*)?server_args=(?:ServerArgs\(|\{)"
)
SGLANG_MEMORY_EVENTS = (
    "Load weight begin.",
    "Load weight end.",
    "Memory profiling:",
    "SW KV memory calculation:",
    "DSV4 memory calculation:",
    "Memory pool end.",
    "KV Cache is allocated.",
    "KV Cache VA upper bound.",
    "QSA compressed indexer cache dtype:",
    "Mamba Cache is allocated.",
    "GDN ReplaySSM ring buffers allocated",
    "Lossless GDN tuple cache is on:",
    "Post-capture KV sizing:",
    "max_total_num_tokens=",
)


def has_sglang_memory_event(text: str) -> bool:
    lowered = text.lower()
    return any(event.lower() in lowered for event in SGLANG_MEMORY_EVENTS) or bool(
        re.search(r"Capture .*cuda graph end\.", text, re.I)
    )


def is_sglang_startup_args(line: str) -> bool:
    return bool(
        SGLANG_STARTUP_ARGS.match(line.strip()) and not SGLANG_WORKER.search(line)
    )


def select_sglang_startup(text: str) -> tuple[str, Optional[str]]:
    """Select the last service-level startup marker, rejecting ambiguous workers."""
    lines = text.splitlines(keepends=True)
    markers = [i for i, line in enumerate(lines) if is_sglang_startup_args(line)]
    if markers:
        lines = lines[markers[-1] :]

    pids_by_worker: Dict[str, set[str]] = {}
    for line in lines:
        if not has_sglang_memory_event(line):
            continue
        prefix = re.match(r"\[([^\]]+)\]", line)
        if not prefix:
            continue
        pid = re.search(r"\bPID(\d+)\b", prefix[1])
        if pid:
            worker = SGLANG_WORKER.search(line)
            coordinate = " ".join(worker[1].split()) if worker else ""
            pids_by_worker.setdefault(coordinate, set()).add(pid[1])
    if any(len(pids) > 1 for pids in pids_by_worker.values()):
        raise ValueError(
            "Ambiguous SGLang startup boundaries: multiple process IDs for the "
            "same worker. Please provide the latest startup log separately."
        )

    warning = None
    if not markers:
        warning = (
            "SGLang startup boundary could not be verified; the supplied log may "
            "contain incomplete or multiple startups."
        )
    return "".join(lines), warning


def parse_log(
    text: str,
    target_rank: int = 0,
    vllm_worker: Optional[str] = None,
    sglang_worker: Optional[str] = None,
) -> ParsedLog:
    """Parse an entire serving log and extract all memory-related data points."""
    result = ParsedLog()
    if not vllm_worker and not VLLM_WORKER_PREFIX.search(text) and (
        any(is_sglang_startup_args(line) for line in text.splitlines())
        or has_sglang_memory_event(text)
        or (
            not re.search(r"\bvllm\b", text, re.I)
            and ("sglang" in text.lower() or "server_args=" in text)
        )
    ):
        text, result.startup_warning = select_sglang_startup(text)
    workers = set(VLLM_WORKER_PREFIX.findall(text))
    selected = [name for name in workers if vllm_worker_tp(name) == target_rank]
    if vllm_worker:
        selected = [vllm_worker] if vllm_worker in workers else []
    if (workers or vllm_worker) and len(selected) != 1:
        raise ValueError(
            f"Select one vLLM worker with --vllm-worker. Recorded worker prefixes: {', '.join(sorted(workers)) or 'none'}"
        )
    if selected:
        result.vllm.worker = selected[0]

    coordinates = {" ".join(match[1].split()) for match in SGLANG_WORKER.finditer(text)}
    matching = [name for name in coordinates if _tp_rank(name) == target_rank]
    if sglang_worker:
        matching = [sglang_worker] if sglang_worker in coordinates else []
    has_parallel_coordinates = any(
        axis.startswith(("DP", "PP", "MOE_DP", "ATTN_CP", "EP"))
        for worker in coordinates
        for axis in worker.split()
    )
    scoped = bool(sglang_worker or has_parallel_coordinates)
    if len(matching) > 1 or (scoped and not matching):
        raise ValueError(
            "Select one SGLang worker with --sglang-worker. Recorded prefixes: "
            + (", ".join(sorted(coordinates)) or "none")
        )
    if scoped:
        result.sglang_worker = matching[0]

    for line in text.splitlines():
        tag = SGLANG_WORKER.search(line) if result.sglang_worker else None
        if tag:
            source = " ".join(tag[1].split())
            if source != result.sglang_worker:
                if (
                    _tp_rank(source) == 0
                    and sglang_capacity_group(source)
                    == sglang_capacity_group(result.sglang_worker)
                    and "max_total_num_tokens=" in line
                ):
                    fi = parse_max_total_tokens(line)
                    if fi:
                        result.final_info = fi
                continue
        # Detect framework
        if result.framework == "unknown":
            if (
                "sglang" in line.lower()
                or "server_args=" in line
                or has_sglang_memory_event(line)
            ):
                result.framework = "sglang"
        if result.framework == "unknown":
            if "vllm" in line.lower() or "vllm_engine" in line.lower():
                result.framework = "vllm"

        worker = VLLM_WORKER_PREFIX.search(line)
        if worker is None or worker[1] == result.vllm.worker:
            parse_vllm_memory_line(
                line,
                result.vllm,
                include_device=worker is not None or (not workers and target_rank == 0),
            )

        # server_args (only parse once, from the first occurrence)
        if result.server_args is None and "server_args=" in line:
            result.server_args = parse_server_args(line)
            page_size = result.server_args.page_size
            if type(page_size) is int and page_size > 0:
                result.kv_page_size = page_size

        override = re.search(
            r"changing page_size from (?:None|\d+) to ([1-9]\d*)\b", line
        )
        if override:
            result.kv_page_size = int(override[1])

        if result.sglang_worker and not tag:
            continue  # Untagged allocations cannot identify a device in a multiplexed log.
        rank = _tp_rank(line)
        if "KV Cache VA upper bound." in line:
            result.kv_va_ranks.add(rank)
        if "Load weight end." in line:
            m = re.search(r"mem usage=([\d.]+) GB", line)
            if m:
                result.weight_allocations[rank] = result.weight_allocations.get(
                    rank, 0
                ) + float(m[1])
        if "QSA compressed indexer cache dtype:" in line:
            indexer = re.search(
                r"QSA compressed indexer cache dtype: torch\.(\w+) \(pending ring torch\.(\w+)\)",
                line,
            )
            if indexer:
                result.qsa_indexer_dtypes[rank] = (indexer[1], indexer[2])
        if "KV Cache is allocated." in line:
            sizes = re.findall(r"(?:KV|K|V) size: ([\d.]+)\s*GB", line)
            if sizes:
                result.kv_allocations[rank] = result.kv_allocations.get(rank, 0) + sum(
                    map(float, sizes)
                )
        if "KV Cache is allocated." in line or "Post-capture KV sizing:" in line:
            dtype = re.search(r"dtype:\s*(?:torch\.)?([\w]+)", line)
            if dtype:
                result.kv_storage_dtypes.setdefault(rank, set()).add(dtype[1])
        if "Mamba Cache is allocated." in line:
            sizes = re.findall(
                r"\b(?:conv_state|ssm_state|intermediate_ssm_state_cache|"
                r"intermediate_conv_window_cache) size: ([\d.]+)\s*GB",
                line,
            )
            if sizes:
                result.mamba_allocations[rank] = result.mamba_allocations.get(
                    rank, 0
                ) + sum(map(float, sizes))
        if (
            "GDN ReplaySSM ring buffers allocated" in line
            or "Lossless GDN tuple cache is on:" in line
        ):
            sizes = re.findall(
                r"(?:\b(?:d|k|g|rawv|rawk|beta)=|\(u, k, g\) ring )([\d.]+)\s*GB", line
            )
            if sizes:
                result.gdn_ring_allocations[rank] = result.gdn_ring_allocations.get(
                    rank, 0
                ) + sum(map(float, sizes))
        if "Post-capture KV sizing:" in line:
            m = re.search(r"KV size: ([\d.]+) GB", line)
            if m:
                if "draft KV cache allocated." in line:
                    # DFlash-family pools follow the target resize. Each
                    # distinct backing owner emits one additional draft line.
                    result.post_capture_allocations[rank] = (
                        result.post_capture_allocations.get(rank, 0) + float(m[1])
                    )
                else:
                    # A target summary begins a new resize round. Do not add
                    # it to a previous round's target/draft allocations.
                    result.post_capture_allocations[rank] = float(m[1])

        # Load weight begin
        ck = parse_load_weight_begin(line)
        if ck:
            result.checkpoints.append(ck)

        # Memory profiling (newer sglang)
        mp = parse_memory_profiling(line)
        if mp:
            result.memory_profilings.append(mp)

        # SW KV memory calculation
        dc = parse_sw_kv_memory_calc(line)
        if dc:
            result.sw_kv_calcs.append(dc)

        # Memory pool end
        ck = parse_memory_pool_end(line)
        if ck:
            result.checkpoints.append(ck)

        # CUDA graph end
        cg = parse_cuda_graph_end(line)
        if cg:
            result.cuda_graphs.append(cg)

        # max_total_num_tokens
        fi = parse_max_total_tokens(line)
        if fi:
            result.final_info = fi

    if result.framework == "unknown" and result.vllm.gpu_kv_cache_tokens is not None:
        result.framework = "vllm"
    if (
        result.framework == "vllm"
        and result.vllm.gpu_kv_cache_tokens is not None
        and result.vllm.maximum_concurrency is not None
    ):
        result.final_info = FinalInfo(
            max_total_num_tokens=result.vllm.gpu_kv_cache_tokens,
            max_running_requests=result.vllm.max_num_active_seqs
            or result.vllm.max_num_seqs,
            context_len=result.vllm.max_model_len or 0,
            available_gpu_mem_gb=result.vllm.available_kv_cache_gib or 0.0,
        )

    return result


# ---------------------------------------------------------------------------
# Model config loader
# ---------------------------------------------------------------------------


def load_model_config(config_json_path: str) -> ModelConfig:
    """Load model parameters from a HuggingFace config.json."""
    with open(config_json_path) as f:
        cfg = json.load(f)

    outer_model_type = cfg.get("model_type")
    cfg = cfg.get("text_config") or cfg
    mc = ModelConfig()
    mc.num_hidden_layers = cfg.get("num_hidden_layers", 0)
    mc.hidden_size = cfg.get("hidden_size", 0)
    mc.num_attention_heads = cfg.get("num_attention_heads", 0)
    mc.num_key_value_heads = cfg.get("num_key_value_heads", mc.num_attention_heads)
    mc.head_dim = cfg.get(
        "head_dim", cfg.get("hidden_size", 0) // cfg.get("num_attention_heads", 1)
    )
    mc.moe = cfg.get("is_moe", False) or "num_experts" in cfg
    mc.num_experts = cfg.get("num_experts", 0)
    mc.num_experts_per_tok = cfg.get(
        "num_experts_per_tok", cfg.get("num_selected_experts", 0)
    )

    # MLA (DeepSeek-V3 style)
    mc.qk_rope_head_dim = cfg.get("qk_rope_head_dim", 0)
    mc.kv_lora_rank = cfg.get("kv_lora_rank", 0)
    if mc.kv_lora_rank > 0:
        mc.attention_type = "mla"

    # SWA/CSA/HCA
    mc.compress_ratios = cfg.get("compress_ratios", [])
    if mc.compress_ratios:
        mc.attention_type = "csa_hca"
    mc.mhc_bottleneck_dim = cfg.get("mhc_bottleneck_dim", 0)

    model_type = cfg.get("model_type", outer_model_type)
    qwen4_types = {
        "qwen4",
        "qwen4_moe",
        "qwen4_exp",
        "qwen4_text",
        "qwen4_moe_text",
        "qwen4_exp_text",
    }
    if model_type in qwen4_types or model_type in {
        "qwen3_next",
        "qwen3_5_text",
        "qwen3_5_moe_text",
        "qwen3_5",
        "qwen3_5_moe",
    }:
        mc.attention_type = "hybrid_gdn"
        if model_type in qwen4_types and cfg.get("indexer_n_heads") is not None:
            mc.attention_type = "hybrid_gdn_qsa"
            mc.qsa_indexer_budget = cfg.get("indexer_budget")
            mc.qsa_compress_ratio = cfg.get("indexer_compress_ratio")
        layer_types = cfg.get("layer_types") if model_type in qwen4_types else None
        if layer_types is None:
            interval = cfg.get("full_attention_interval")
            if type(interval) is int and interval > 0:
                mc.full_attention_layers = mc.num_hidden_layers // interval
        elif isinstance(layer_types, list) and len(layer_types) == mc.num_hidden_layers:
            full = {
                "attention",
                "full_attention",
                "qwen_sparse_attention",
                "indexed_attention",
            }
            if all(
                isinstance(layer, str) and layer in full | {"linear_attention"}
                for layer in layer_types
            ):
                mc.full_attention_layers = sum(layer in full for layer in layer_types)

    return mc


# ---------------------------------------------------------------------------
# KV cache byte calculation
# ---------------------------------------------------------------------------


def kv_dtype_bytes(dtype_str: str) -> float:
    """Return bytes per element for a KV cache dtype string."""
    dtype_str = dtype_str.lower().strip("'\"")
    if "fp4" in dtype_str:
        return 0.5  # payload only; scales and alignment need log-derived sizing
    if "fp8" in dtype_str or "e4m3" in dtype_str or "e5m2" in dtype_str:
        return 1
    if (
        "fp16" in dtype_str
        or "bf16" in dtype_str
        or "float16" in dtype_str
        or "bfloat16" in dtype_str
    ):
        return 2
    if "fp32" in dtype_str or "float32" in dtype_str:
        return 4
    return 2  # default to bf16


def calc_kv_bytes_per_token(
    mc: ModelConfig,
    tp_size: int,
    kv_dtype_bytes: int = 2,
) -> float:
    """Calculate per-token KV cache bytes (per GPU card) based on model architecture.

    Returns bytes per token per GPU.
    """
    L = mc.num_hidden_layers
    if mc.attention_type == "hybrid_gdn":
        L = mc.full_attention_layers or 0

    if mc.attention_type == "mla":
        # MLA: KV is the compressed latent, replicated when kv_heads < tp
        # One latent plus RoPE key per layer; replicated across TP ranks
        per_token = L * (mc.kv_lora_rank + mc.qk_rope_head_dim) * kv_dtype_bytes
        return per_token  # MLA latent is replicated, no TP division

    if mc.attention_type == "hybrid_gdn_qsa":
        # Full KV, block scales, compressed index keys and per-slot state use different layouts.
        return 0.0
    if mc.attention_type == "csa_hca":
        # SWA/CSA/HCA: the actual per-token bytes are calculated by the framework
        # with SWA compression ratios. We cannot accurately compute this without
        # the full compress_ratios and SWA window sizes. Return 0 to indicate
        # that the log's bytes_per_full_token should be used instead.
        return 0.0

    # Standard GQA/MHA:
    # per_token = 2 * L * kv_heads * head_dim * dtype_bytes / tp_size
    # Replicate individual KV heads when TP exceeds the number of heads.
    # Each rank stores one head, not the whole set of KV heads.
    kv_heads_per_gpu = max(1, mc.num_key_value_heads // tp_size)

    per_token = 2 * L * kv_heads_per_gpu * mc.head_dim * kv_dtype_bytes
    return per_token


def hybrid_kv_payload(parsed: ParsedLog, mc: ModelConfig, rank: int) -> Optional[float]:
    """Size the per-token attention payload when the log identifies its layout."""
    sa = parsed.server_args
    if (
        mc.attention_type != "hybrid_gdn"
        or not sa
        or sa.pp_size != 1
        or sa.dcp_size != 1
        or mc.full_attention_layers is None
        or min(mc.num_hidden_layers, mc.num_key_value_heads, mc.head_dim) <= 0
    ):
        return None
    dtypes = parsed.kv_storage_dtypes.get(rank) or {sa.kv_cache_dtype}
    if len(dtypes) != 1:
        return None
    dtype = next(iter(dtypes))
    if dtype not in {
        "float32",
        "fp32",
        "float16",
        "fp16",
        "bfloat16",
        "bf16",
        "float8_e4m3fn",
        "float8_e5m2",
        "fp8_e4m3",
        "fp8_e5m2",
    }:
        return None
    attn_dp_size = sa.attn_dp_size or (sa.dp_size if sa.enable_dp_attention else 1)
    attn_tp = sa.tp_size // attn_dp_size // (sa.attn_cp_size or 1)
    return (
        calc_kv_bytes_per_token(mc, attn_tp, kv_dtype_bytes(dtype))
        if attn_tp > 0
        else None
    )


# ---------------------------------------------------------------------------
# Memory decomposition
# ---------------------------------------------------------------------------


@dataclass
class MemoryBreakdown:
    """Decomposed GPU memory for a single rank."""

    rank: int = 0

    # Source data
    gpu_hbm_gib: float = 0.0  # total GPU HBM from spec
    gpu_hbm_mib: float = 0.0  # total GPU HBM in MiB

    # Decomposed categories (GiB)
    framework_overhead_gib: float = 0.0
    model_weights_gib: float = 0.0
    kv_pool_gib: float = 0.0
    cuda_graph_gib: float = 0.0
    other_gib: float = 0.0
    attention_kv_gib: Optional[float] = None
    recurrent_state_gib: Optional[float] = None
    gdn_ring_gib: Optional[float] = None
    logged_pool_lower_bound_gib: Optional[float] = None
    partial_pool_basis: Optional[str] = None

    # nvidia-smi actual (MiB)
    smi_used_mib: int = 0
    smi_free_mib: int = 0

    # Derived
    total_used_gib: float = 0.0
    weight_pct: float = 0.0
    kv_pool_pct: float = 0.0
    cuda_graph_pct: float = 0.0
    framework_pct: float = 0.0
    other_pct: float = 0.0

    # Derivation notes
    derivation: Dict[str, str] = field(default_factory=dict)
    unavailable: set[str] = field(default_factory=set)
    warnings: List[str] = field(default_factory=list)


def decompose_memory(
    parsed: ParsedLog,
    gpu_hbm_gib: float,
    smi_entries: Optional[List[NvidiaSmiEntry]] = None,
    target_rank: int = 0,
    gpu_index: Optional[int] = None,
) -> MemoryBreakdown:
    """Decompose GPU memory into categories for a target rank.

    Two code paths depending on whether 'Memory profiling' lines exist.
    """
    bd = MemoryBreakdown()
    bd.rank = target_rank
    # TP alone does not identify a physical GPU in a colocated PP/DP launch.
    if gpu_index is None and not parsed.sglang_worker:
        gpu_index = target_rank

    if parsed.vllm.total_memory_gib is not None:
        gpu_hbm_gib = parsed.vllm.total_memory_gib
    elif smi_entries:
        card = next((e for e in smi_entries if e.index == gpu_index), None)
        if card:
            gpu_hbm_gib = (card.memory_used_mib + card.memory_free_mib) / 1024
    bd.gpu_hbm_gib = gpu_hbm_gib
    bd.gpu_hbm_mib = gpu_hbm_gib * 1024

    # Find nvidia-smi data for this rank
    if smi_entries:
        for e in smi_entries:
            if e.index == gpu_index:
                bd.smi_used_mib = e.memory_used_mib
                bd.smi_free_mib = e.memory_free_mib
                break

    if parsed.framework == "vllm":
        info = parsed.vllm
        if info.initial_free_gib is not None and gpu_hbm_gib > 0:
            bd.framework_overhead_gib = max(0.0, gpu_hbm_gib - info.initial_free_gib)
            bd.derivation["framework_overhead"] = (
                f"{gpu_hbm_gib:.2f} - {info.initial_free_gib:.2f} "
                "(HBM - initial free memory)"
            )
        else:
            bd.derivation["framework_overhead"] = "total or initial free memory unknown"
        if info.model_loading_gib is not None:
            bd.model_weights_gib = info.model_loading_gib
            bd.derivation["model_weights"] = "vLLM Model loading took"
        else:
            bd.derivation["model_weights"] = "model loading memory not found"
        if info.available_kv_cache_gib is not None:
            bd.kv_pool_gib = info.available_kv_cache_gib
            bd.derivation["kv_pool"] = "vLLM Available KV cache memory"
        else:
            bd.derivation["kv_pool"] = "available KV cache memory not found"
        if info.cuda_graph_gib is not None:
            bd.cuda_graph_gib = info.cuda_graph_gib
            bd.derivation["cuda_graph"] = "vLLM Graph capturing finished"
        else:
            bd.derivation["cuda_graph"] = "CUDA graph memory not found"

        known_total = (
            bd.framework_overhead_gib
            + bd.model_weights_gib
            + bd.kv_pool_gib
            + bd.cuda_graph_gib
        )
        if bd.smi_used_mib > 0:
            smi_used_gib = bd.smi_used_mib / 1024.0
            bd.other_gib = max(0.0, smi_used_gib - known_total)
            bd.total_used_gib = smi_used_gib
            bd.derivation["other"] = "nvidia-smi used memory minus known vLLM fields"
        else:
            bd.total_used_gib = known_total
            bd.derivation["other"] = "nvidia-smi data not available"

        total = bd.total_used_gib if bd.total_used_gib > 0 else 1.0
        bd.weight_pct = bd.model_weights_gib / total * 100
        bd.kv_pool_pct = bd.kv_pool_gib / total * 100
        bd.cuda_graph_pct = bd.cuda_graph_gib / total * 100
        bd.framework_pct = bd.framework_overhead_gib / total * 100
        bd.other_pct = bd.other_gib / total * 100
        return bd

    # Find load_weight_begin for target rank
    avail_before_weight = None
    for ck in parsed.checkpoints:
        if ck.label == "load_weight_begin" and ck.rank == target_rank:
            avail_before_weight = ck.avail_gb
            break

    # Find memory_pool_end for target rank
    avail_after_pool = None
    for ck in parsed.checkpoints:
        if ck.label == "memory_pool_end" and ck.rank == target_rank:
            avail_after_pool = ck.avail_gb
            break

    # Framework overhead
    if avail_before_weight is not None and gpu_hbm_gib > 0:
        bd.framework_overhead_gib = max(0.0, gpu_hbm_gib - avail_before_weight)
        bd.derivation["framework_overhead"] = (
            f"{gpu_hbm_gib:.2f} - {avail_before_weight:.2f} (HBM - avail_before_weight)"
        )
    else:
        bd.derivation["framework_overhead"] = "total or pre-load free memory unknown"

    # KV pool size
    kv_pool_gb = None

    # Method 1: from Memory profiling line
    mp_info = parsed.memory_profile_for_rank(target_rank)
    if mp_info:
        kv_pool_gb = mp_info.rest_memory_gb
        bd.derivation["kv_pool"] = (
            f"rest_memory from Memory profiling line (rank {mp_info.rank})"
        )

    # Method 2: from SW KV memory calculation
    if kv_pool_gb is None:
        sw_info = parsed.sw_kv_for_rank(target_rank)
        if sw_info:
            kv_pool_gb = sw_info.available_bytes_gb
            bd.derivation["kv_pool"] = (
                f"sizing budget from SW KV memory calculation (rank {sw_info.rank}, estimated)"
            )

    if kv_pool_gb is not None:
        bd.kv_pool_gib = kv_pool_gb

    # Model weights
    if (
        avail_before_weight is not None
        and avail_after_pool is not None
        and kv_pool_gb is not None
    ):
        # weight + kv_pool = avail_before_weight - avail_after_pool
        # weight = (avail_before_weight - avail_after_pool) - kv_pool
        bd.model_weights_gib = (avail_before_weight - avail_after_pool) - kv_pool_gb
        bd.derivation["model_weights"] = (
            f"({avail_before_weight:.2f} - {avail_after_pool:.2f}) - {kv_pool_gb:.2f} "
            f"= (avail_before_weight - avail_after_pool) - kv_pool"
        )
    elif mp_info and avail_before_weight is not None:
        # The profiling field is currently-free memory after loading; the
        # historical total_gpu_memory field is the reservation baseline.
        bd.model_weights_gib = avail_before_weight - mp_info.available_gpu_memory_gb
        bd.derivation["model_weights"] = (
            f"{avail_before_weight:.2f} - {mp_info.available_gpu_memory_gb:.2f} "
            "= avail_before_weight - available_gpu_memory (from Memory profiling)"
        )
    else:
        bd.derivation["model_weights"] = "insufficient data to calculate"

    if (
        target_rank in parsed.kv_allocations
        or target_rank in parsed.mamba_allocations
        or target_rank in parsed.gdn_ring_allocations
        or target_rank in parsed.post_capture_allocations
    ):
        bd.gdn_ring_gib = parsed.gdn_ring_allocations.get(target_rank)
        base_state = parsed.mamba_allocations.get(target_rank)
        if base_state is not None:
            bd.recurrent_state_gib = base_state + (bd.gdn_ring_gib or 0)
        bd.attention_kv_gib = parsed.kv_allocations.get(target_rank)
        if target_rank in parsed.post_capture_allocations:
            # VA bounds are reservations, not physical allocations. Regular
            # allocations beside them belong to independently backed pools;
            # target and resize-coupled drafts are in post_capture_allocations.
            independent = (
                (bd.attention_kv_gib or 0) if target_rank in parsed.kv_va_ranks else 0
            )
            bd.attention_kv_gib = (
                independent + parsed.post_capture_allocations[target_rank]
            )
        logged_pool = (
            (bd.attention_kv_gib or 0) + (base_state or 0) + (bd.gdn_ring_gib or 0)
        )
        missing_hybrid_pool = bd.gdn_ring_gib is not None and (
            base_state is None or bd.attention_kv_gib is None
        )
        if missing_hybrid_pool or target_rank in parsed.qsa_indexer_dtypes:
            # QSA emits the full K/V allocation before allocating index keys and
            # pending rings. Its dtype line carries no allocation size.
            bd.logged_pool_lower_bound_gib = logged_pool
            if kv_pool_gb is not None and kv_pool_gb >= logged_pool:
                bd.partial_pool_basis = "sizing_budget"
            else:
                bd.partial_pool_basis = "logged_allocation_lower_bound"
                bd.kv_pool_gib = logged_pool
                bd.derivation["kv_pool"] = (
                    "logged allocation lower bound (incomplete hybrid pool log)"
                )
        else:
            bd.kv_pool_gib = logged_pool
            bd.derivation["kv_pool"] = (
                "sum of logged pool allocations (post-capture replacement when present)"
            )
    if target_rank in parsed.weight_allocations:
        bd.model_weights_gib = parsed.weight_allocations[target_rank]
        bd.derivation["model_weights"] = (
            "sum of Load weight end mem usage for this rank"
        )
    rank_graphs = [g for g in parsed.cuda_graphs if g.rank == target_rank]
    if rank_graphs:
        bd.cuda_graph_gib = sum(g.mem_usage_gb for g in rank_graphs)
        bd.derivation["cuda_graph"] = "sum of target/draft phase captures for this rank"

    if avail_before_weight is None or gpu_hbm_gib <= 0:
        bd.unavailable.add("framework_overhead_gib")
    if bd.derivation["model_weights"] == "insufficient data to calculate":
        bd.unavailable.add("model_weights_gib")
    if "kv_pool" not in bd.derivation:
        bd.unavailable.add("kv_pool_gib")
    if not rank_graphs:
        bd.unavailable.add("cuda_graph_gib")

    # Total used
    bd.total_used_gib = (
        bd.framework_overhead_gib
        + bd.model_weights_gib
        + bd.kv_pool_gib
        + bd.cuda_graph_gib
    )

    # Other (from nvidia-smi residual)
    if bd.smi_used_mib > 0:
        smi_used_gib = bd.smi_used_mib / 1024.0
        known_total = bd.total_used_gib
        difference = smi_used_gib - known_total
        if difference < 0 or bd.unavailable:
            bd.unavailable.add("other_gib")
        else:
            bd.other_gib = difference
        if difference < -0.05:
            bd.warnings.append(
                f"Logged memory exceeds nvidia-smi by {-difference:.2f} GiB; "
                "sampling times, overlapping categories or log parsing may differ."
            )
        bd.total_used_gib = smi_used_gib
        bd.derivation["other"] = (
            f"{smi_used_gib:.2f} - {known_total:.2f} = {difference:.2f} "
            "(smi_used - sum_of_known)"
        )
    else:
        bd.unavailable.add("other_gib")
        bd.unavailable.add("total_used_gib")
        bd.derivation["other"] = "nvidia-smi data not available"

    # Percentages
    total = bd.total_used_gib if bd.total_used_gib > 0 else 1.0
    bd.weight_pct = bd.model_weights_gib / total * 100
    bd.kv_pool_pct = bd.kv_pool_gib / total * 100
    bd.cuda_graph_pct = bd.cuda_graph_gib / total * 100
    bd.framework_pct = bd.framework_overhead_gib / total * 100
    bd.other_pct = bd.other_gib / total * 100

    return bd


# ---------------------------------------------------------------------------
# Concurrency estimation
# ---------------------------------------------------------------------------


@dataclass
class ConcurrencyEstimate:
    """Max concurrent request estimates under different scenarios."""

    request_tokens: int
    allocated_tokens: int
    token_limit: int
    max_total_num_tokens: int
    max_running_requests: Optional[int]
    max_concurrent: (
        int  # min(max_total_num_tokens / request_tokens, max_running_requests)
    )
    kv_pool_gib: Optional[float]
    bytes_per_full_token: float
    kv_dtype: str
    exceeds_context: bool = False

    @property
    def binding_constraint(self) -> str:
        if self.exceeds_context:
            return "context_length"
        if self.max_running_requests is None:
            return "kv_upper_bound"
        if self.max_running_requests == self.token_limit:
            return "kv_and_request_limit"
        return (
            "request_limit"
            if self.max_running_requests < self.token_limit
            else "kv_limit"
        )

    @property
    def padding_slots(self) -> int:
        return self.max_concurrent * (self.allocated_tokens - self.request_tokens)

    @property
    def unallocated_slots(self) -> int:
        return self.max_total_num_tokens - self.max_concurrent * self.allocated_tokens


def estimate_concurrency(
    final_info: FinalInfo,
    kv_pool_gib: Optional[float],
    bytes_per_full_token: float,
    kv_dtype: str,
    request_tokens_list: Optional[List[int]] = None,
    page_size: int = 1,
) -> List[ConcurrencyEstimate]:
    """Estimate max concurrent requests for different token lengths."""
    if request_tokens_list is None:
        request_tokens_list = [4096, 6144, 8192]

    if page_size < 1 or any(rt <= 0 for rt in request_tokens_list):
        raise ValueError("page size and request lengths must be positive")
    results = []
    for rt in request_tokens_list:
        # Independent requests cannot share the unused tail of a KV page.
        allocated = ((rt + page_size - 1) // page_size) * page_size
        token_limit = final_info.max_total_num_tokens // allocated
        exceeds_context = final_info.context_len > 0 and rt > final_info.context_len
        max_conc = (
            min(token_limit, final_info.max_running_requests)
            if final_info.max_running_requests is not None
            else token_limit
        )
        results.append(
            ConcurrencyEstimate(
                request_tokens=rt,
                allocated_tokens=allocated,
                token_limit=token_limit,
                max_total_num_tokens=final_info.max_total_num_tokens,
                max_running_requests=final_info.max_running_requests,
                max_concurrent=0 if exceeds_context else max_conc,
                exceeds_context=exceeds_context,
                kv_pool_gib=kv_pool_gib,
                bytes_per_full_token=bytes_per_full_token,
                kv_dtype=kv_dtype,
            )
        )
    return results


# ---------------------------------------------------------------------------
# GPU identification
# ---------------------------------------------------------------------------


def infer_gpu_from_log(
    parsed: ParsedLog, gpu_specs: Dict, target_rank: int = 0
) -> Optional[str]:
    """Try to infer the GPU model from the log content."""
    # If avail_before_weight is known, try to match GPU HBM
    avail_before = None
    for ck in parsed.checkpoints:
        if ck.label == "load_weight_begin" and ck.rank == target_rank:
            avail_before = ck.avail_gb
            break

    if avail_before is not None:
        for gpu_key, spec in gpu_specs.items():
            hbm = spec.get("hbm_gb", 0)
            # avail should be slightly less than HBM (framework overhead ~2GB)
            if abs(hbm - avail_before) < 5.0 and hbm > avail_before:
                return gpu_key

    if parsed.vllm.initial_free_gib is not None:
        for gpu_key, spec in gpu_specs.items():
            hbm = spec.get("hbm_gb", 0)
            if abs(hbm - parsed.vllm.initial_free_gib) < 5.0:
                return gpu_key

    return None


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def format_breakdown_table(bd: MemoryBreakdown) -> str:
    """Format memory breakdown as a text table."""
    lines = []
    lines.append("=" * 90)
    lines.append(f"Memory Breakdown — Rank {bd.rank}")
    lines.append("=" * 90)
    lines.append("")
    lines.append(f"{'Category':<28} {'GiB':>8} {'MiB':>10} {'%':>7}  {'Derivation'}")
    lines.append("-" * 90)

    rows = [
        (
            "Model Weights",
            "model_weights_gib",
            bd.model_weights_gib,
            bd.derivation.get("model_weights", ""),
        ),
        (
            "KV Cache Pool",
            "kv_pool_gib",
            bd.kv_pool_gib,
            bd.derivation.get("kv_pool", ""),
        ),
        (
            "CUDA Graph",
            "cuda_graph_gib",
            bd.cuda_graph_gib,
            bd.derivation.get("cuda_graph", ""),
        ),
        (
            "Framework/NCCL/Driver",
            "framework_overhead_gib",
            bd.framework_overhead_gib,
            bd.derivation.get("framework_overhead", ""),
        ),
        (
            "Other (DeepGEMM etc.)",
            "other_gib",
            bd.other_gib,
            bd.derivation.get("other", ""),
        ),
    ]

    for name, key, gib, deriv in rows:
        if key in bd.unavailable:
            lines.append(f"{name:<28} {'N/A':>8} {'N/A':>10} {'N/A':>7}  {deriv}")
        else:
            mib = gib * 1024
            if "total_used_gib" in bd.unavailable:
                pct = "N/A"
            else:
                percentage = (
                    gib / bd.total_used_gib * 100 if bd.total_used_gib > 0 else 0
                )
                pct = f"{percentage:.1f}%"
            lines.append(f"{name:<28} {gib:>8.2f} {mib:>10.0f} {pct:>7}  {deriv}")

    lines.append("-" * 90)
    if "total_used_gib" in bd.unavailable:
        lines.append(f"{'TOTAL':<28} {'N/A':>8} {'N/A':>10} {'N/A':>7}")
    else:
        lines.append(
            f"{'TOTAL':<28} {bd.total_used_gib:>8.2f} {bd.total_used_gib * 1024:>10.0f} {'100.0%':>7}"
        )
    if bd.smi_used_mib > 0:
        lines.append(
            f"  nvidia-smi used: {bd.smi_used_mib} MiB = {bd.smi_used_mib / 1024:.2f} GiB"
        )
    hbm_total = f"{bd.gpu_hbm_gib:.2f} GiB" if bd.gpu_hbm_gib else "unknown"
    lines.append(f"  GPU HBM total:   {hbm_total}")
    lines.append(
        f"  GPU HBM free:    {bd.smi_free_mib / 1024:.2f} GiB"
        if bd.smi_free_mib > 0
        else ""
    )
    lines.append("")
    return "\n".join(lines)


def format_smi_table(smi_entries: List[NvidiaSmiEntry]) -> str:
    """Format nvidia-smi per-rank data as a text table."""
    if not smi_entries:
        return ""

    lines = []
    lines.append("=" * 60)
    lines.append("nvidia-smi Per-Rank Comparison")
    lines.append("=" * 60)
    lines.append("")
    lines.append(
        f"{'Rank':>4}  {'Used (MiB)':>12}  {'Used (GiB)':>12}  {'Free (MiB)':>12}"
    )
    lines.append("-" * 60)

    for e in smi_entries:
        lines.append(
            f"{e.index:>4}  {e.memory_used_mib:>12}  {e.memory_used_mib / 1024:>12.2f}  {e.memory_free_mib:>12}"
        )

    lines.append("-" * 60)
    avg = sum(e.memory_used_mib for e in smi_entries) / len(smi_entries)
    lines.append(f"{'Avg':>4}  {avg:>12.0f}  {avg / 1024:>12.2f}")
    lines.append("")
    return "\n".join(lines)


def format_vllm_evidence(info: VllmMemoryInfo) -> str:
    """Format fields that vLLM explicitly reported during startup."""

    def show(value: object, suffix: str = "") -> str:
        return f"{value}{suffix}" if value is not None else "unknown"

    lines = [
        "=" * 80,
        "vLLM Startup Evidence",
        "=" * 80,
        "",
        f"  Initial free memory:       {show(info.initial_free_gib, ' GiB')}",
        f"  Requested utilization:     {show(info.requested_utilization)}",
        f"  Requested memory:          {show(info.requested_memory_gib, ' GiB')}",
        f"  Model loading memory:      {show(info.model_loading_gib, ' GiB')}",
        f"  Available KV cache memory: {show(info.available_kv_cache_gib, ' GiB')}",
        f"  CUDA graph memory:         {show(info.cuda_graph_gib, ' GiB')}",
        f"  KV capacity ({info.kv_capacity_scope or 'device'}): {show(info.gpu_kv_cache_tokens, ' tokens')}",
        f"  Reported max model length: {show(info.max_model_len)}",
        f"  KV concurrency at max len: {show(info.maximum_concurrency, 'x')}",
        f"  Runner slots (max_num_seqs): {show(info.max_num_seqs)}",
        f"  Explicit active-sequence cap: {show(info.max_num_active_seqs)}",
        "",
    ]
    if info.worker:
        lines.insert(3, f"  Worker: {info.worker}")
    return "\n".join(lines)


def format_concurrency_table(
    estimates: List[ConcurrencyEstimate], kv_dtype: str
) -> str:
    """Format concurrency estimates as a text table."""
    lines = []
    lines.append("=" * 80)
    lines.append(f"Max Concurrent Requests Estimate (KV dtype: {kv_dtype})")
    lines.append("=" * 80)
    lines.append("")
    lines.append(
        f"{'Req Tokens':>12}  {'Token Limit':>12}  {'Req Limit':>12}  {'Max Concurrent':>15}"
    )
    lines.append("-" * 60)

    for est in estimates:
        req_limit = (
            str(est.max_running_requests)
            if est.max_running_requests is not None
            else "unknown"
        )
        lines.append(
            f"{est.request_tokens:>12}  {est.token_limit:>12}  {req_limit:>12}  {est.max_concurrent:>15}"
            + (
                f"  occupies {est.allocated_tokens} KV slots"
                if est.allocated_tokens > est.request_tokens
                else ""
            )
            + ("  exceeds context length" if est.exceeds_context else "")
            + f"  [{est.binding_constraint}] padding={est.padding_slots}, unallocated={est.unallocated_slots} slots"
        )

    lines.append("")
    if estimates:
        e0 = estimates[0]
        lines.append(f"  max_total_num_tokens = {e0.max_total_num_tokens}")
        lines.append(
            f"  max_running_requests = {e0.max_running_requests if e0.max_running_requests is not None else 'unknown; estimates are token-capacity upper bounds'}"
        )
        if e0.bytes_per_full_token > 0:
            lines.append(
                f"  bytes_per_full_token = {e0.bytes_per_full_token:.2f} ({e0.bytes_per_full_token / 1024:.2f} KB)"
            )
        kv_size = (
            f"{e0.kv_pool_gib:.2f} GiB" if e0.kv_pool_gib is not None else "N/A"
        )
        lines.append(f"  KV pool size         = {kv_size}")
    lines.append("")
    return "\n".join(lines)


def format_kv_pool_detail(
    parsed: ParsedLog,
    bd: MemoryBreakdown,
    mc: Optional[ModelConfig],
    kv_dtype: str,
    tp_size: int,
) -> str:
    """Format KV pool configuration detail."""
    lines = []
    lines.append("=" * 80)
    lines.append("KV Cache Pool Detail")
    lines.append("=" * 80)
    lines.append("")

    dc = parsed.sw_kv_for_rank(bd.rank)
    mp = parsed.memory_profile_for_rank(bd.rank)
    if dc:
        lines.append(f"  Framework:          SGLang (SWA mode)")
        lines.append(
            f"  bytes_per_full_token: {dc.bytes_per_full_token:.2f} bytes ({dc.bytes_per_full_token / 1024:.2f} KB)"
        )
        lines.append(f"  KV sizing budget:   {dc.available_bytes_gb:.2f} GiB")
        for name, gib in dc.fixed_reservations_gib.items():
            lines.append(f"  {name}: {gib:.2f} GiB")
        lines.append(f"  full_token count:   {dc.full_token}")
        lines.append(f"  KV dtype:           {kv_dtype}")
        if mc:
            lines.append(f"  Attention type:     {mc.attention_type}")
            if mc.compress_ratios:
                lines.append(
                    f"  compress_ratios:    {mc.compress_ratios[:10]}{'...' if len(mc.compress_ratios) > 10 else ''}"
                )
                lines.append(
                    f"  (SWA compression: theoretical KV >> actual due to sliding window)"
                )
    elif mp:
        lines.append(f"  Framework:          SGLang")
        lines.append(f"  mem_fraction_static: {mp.mem_fraction_static}")
        lines.append(
            f"  available_gpu_mem:  {mp.available_gpu_memory_gb:.2f} GiB (after weight loading)"
        )
        lines.append(f"  rest_memory (KV):   {mp.rest_memory_gb:.2f} GiB")
        lines.append(f"  KV dtype:           {kv_dtype}")
    else:
        kv_size = (
            f"{bd.kv_pool_gib:.2f} GiB (from log)"
            if "kv_pool_gib" not in bd.unavailable
            else "N/A"
        )
        lines.append(f"  KV Pool size:       {kv_size}")
        lines.append(f"  KV dtype:           {kv_dtype}")

    if bd.attention_kv_gib is not None and (
        bd.recurrent_state_gib is not None or bd.gdn_ring_gib is not None
    ):
        lines.append(f"  Attention KV allocation: {bd.attention_kv_gib:.2f} GiB")
    if bd.recurrent_state_gib is not None:
        lines.append(f"  Recurrent state allocation: {bd.recurrent_state_gib:.2f} GiB")
    if bd.gdn_ring_gib is not None:
        lines.append(f"  GDN ring allocation: {bd.gdn_ring_gib:.3f} GiB")
    if bd.logged_pool_lower_bound_gib is not None:
        lines.append(
            f"  Logged pool allocation lower bound: {bd.logged_pool_lower_bound_gib:.3f} GiB (incomplete hybrid pool log)"
        )

    if indexer_dtypes := parsed.qsa_indexer_dtypes.get(bd.rank):
        lines.append(
            f"  Compressed QSA index keys: {indexer_dtypes[0]}, pending ring: {indexer_dtypes[1]}"
        )
    if mc and mc.attention_type == "hybrid_gdn_qsa":
        if mc.full_attention_layers is not None:
            lines.append(
                f"  Target backbone: {mc.num_hidden_layers - mc.full_attention_layers} GDN layers, "
                f"{mc.full_attention_layers} QSA layers"
            )
        if mc.qsa_indexer_budget is not None:
            lines.append(f"  QSA indexer token budget: {mc.qsa_indexer_budget}")
        if mc.qsa_compress_ratio is not None:
            lines.append(f"  QSA indexer compression ratio: {mc.qsa_compress_ratio}")
        lines.append(
            "  Use the logged token capacity. A per-token GQA formula omits index and slot state."
        )
        return "\n".join(lines)
    if mc and mc.attention_type == "hybrid_gdn":
        if dtypes := parsed.kv_storage_dtypes.get(bd.rank):
            lines.append(f"  Logged KV storage dtype: {', '.join(sorted(dtypes))}")
        if mc.full_attention_layers is not None:
            lines.append(
                f"  Full-attention KV layers: {mc.full_attention_layers} of {mc.num_hidden_layers}"
            )
        payload = hybrid_kv_payload(parsed, mc, bd.rank)
        if payload is not None:
            lines.append(
                f"  Theoretical per-token attention KV: {payload:.0f} bytes per rank"
            )
        return "\n".join(lines)

    # KV head replication
    if mc and mc.num_key_value_heads > 0:
        lines.append("")
        lines.append(f"  kv_heads:           {mc.num_key_value_heads}")
        lines.append(f"  tp_size:            {tp_size}")
        if mc.num_key_value_heads < tp_size:
            replication = tp_size // mc.num_key_value_heads
            lines.append(
                f"  Replication factor: {replication}x (each KV head replicated across a subgroup of TP ranks)"
            )
        else:
            lines.append(f"  KV split across TP ranks (kv_heads >= tp_size)")

    # Manual KV bytes calculation
    if mc and mc.attention_type not in ("csa_hca",):
        kv_bytes = kv_dtype_bytes(kv_dtype)
        per_token = calc_kv_bytes_per_token(mc, tp_size, kv_bytes)
        if per_token > 0:
            lines.append("")
            lines.append(
                f"  Theoretical per-token KV: {per_token:.0f} bytes ({per_token / 1024:.2f} KB)"
            )
            if mc.attention_type == "mla":
                lines.append(
                    f"    = {mc.num_hidden_layers} layers x ({mc.kv_lora_rank} latent + {mc.qk_rope_head_dim} RoPE key) x {kv_bytes} bytes"
                )
            else:
                lines.append(
                    f"    = 2 x {mc.num_hidden_layers} layers x kv_heads_per_gpu x {mc.head_dim} head_dim x {kv_bytes} bytes"
                )

    lines.append("")
    return "\n".join(lines)


def format_tuning_suggestions(
    bd: MemoryBreakdown,
    parsed: ParsedLog,
    kv_dtype: str,
    gpu_hbm_gib: float,
    mc: Optional[ModelConfig] = None,
    tp_size: int = 1,
) -> str:
    """Format tuning suggestions."""
    lines = []
    lines.append("=" * 80)
    lines.append("Tuning Suggestions")
    lines.append("=" * 80)
    lines.append("")

    avail_free_gib = bd.smi_free_mib / 1024.0 if bd.smi_free_mib > 0 else 0
    mfs = parsed.server_args.mem_fraction_static if parsed.server_args else None

    suggestions = []

    # Check if there's significant free memory
    if avail_free_gib > 10:
        if parsed.framework == "vllm":
            current = parsed.vllm.requested_utilization
            current_text = f"{current:.2f}" if current is not None else "unknown"
            suggestions.append(
                f"1. Free GPU memory: {avail_free_gib:.2f} GiB — review "
                "--gpu-memory-utilization\n"
                f"   Current reported utilization={current_text}; increase it only "
                "after accounting for runtime headroom"
            )
        elif mfs is not None:
            suggestions.append(
                f"1. Free GPU memory: {avail_free_gib:.2f} GiB — consider "
                "increasing --mem-fraction-static\n"
                f"   Current mfs={mfs}, suggest trying "
                f"mfs={min(mfs + 0.1, 0.95):.2f}\n"
                f"   Expected KV pool increase: ~{avail_free_gib * 0.8:.1f} GiB"
            )

    # FP8 KV suggestion
    if (
        kv_dtype.lower() in {"bf16", "bfloat16", "fp16", "float16"}
        and not parsed.sw_kv_calcs
        and bd.rank not in parsed.mamba_allocations
        and bd.gdn_ring_gib is None
        and not (mc and mc.attention_type in ("hybrid_gdn", "hybrid_gdn_qsa"))
    ):
        est_tokens = (
            parsed.final_info.max_total_num_tokens * 2 if parsed.final_info else "N/A"
        )
        suggestions.append(
            f"2. Switch to fp8 KV cache (--kv-cache-dtype fp8_e4m3)\n"
            f"   Current KV dtype: {kv_dtype}\n"
            f"   FP8 KV would roughly double the KV pool capacity\n"
            f"   Expected max_total_num_tokens: ~{est_tokens}"
        )

    # KV head replication
    if mc and mc.num_key_value_heads > 0 and mc.num_key_value_heads < tp_size:
        suggestions.append(
            "3. KV head replication detected (kv_heads < tp_size, each head replicated across a TP subgroup)\n"
            "   Consider EP (Expert Parallelism) to reduce TP size and KV replication overhead"
        )

    if suggestions:
        for s in suggestions:
            lines.append("")
            lines.append(s)
    else:
        lines.append("")
        lines.append("  No tuning estimate from the supplied log.")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main report
# ---------------------------------------------------------------------------


def generate_report(
    parsed: ParsedLog,
    bd: MemoryBreakdown,
    smi_entries: List[NvidiaSmiEntry],
    mc: Optional[ModelConfig],
    concurrency: List[ConcurrencyEstimate],
    gpu_key: str,
    gpu_hbm_gib: float,
) -> str:
    """Generate the full text report."""
    sections = []

    # Header
    sa = parsed.server_args
    header = []
    header.append("=" * 80)
    header.append("LLM Serving Capacity Analysis Report")
    header.append("=" * 80)
    header.append("")
    header.append(f"  Framework:          {parsed.framework}")
    if parsed.framework == "sglang":
        for warning in sglang_report_warnings(parsed, bd):
            header.append(f"  WARNING: {warning}")
    if parsed.sglang_worker:
        header.append(f"  Scheduler worker:   {parsed.sglang_worker}")
    header.append(f"  Model:              {sa.model_path if sa else 'N/A'}")
    hbm = f"{gpu_hbm_gib:.2f} GiB HBM" if gpu_hbm_gib else "HBM unknown"
    header.append(f"  GPU:                {gpu_key} ({hbm})")
    if sa:
        header.append(f"  TP / PP / EP:       {sa.tp_size}/{sa.pp_size}/{sa.ep_size}")
        header.append(f"  mem-fraction-static: {sa.mem_fraction_static}")
        header.append(f"  kv-cache-dtype:     {sa.kv_cache_dtype}")
    if parsed.final_info and parsed.final_info.context_len > 0:
        header.append(f"  Context length:     {parsed.final_info.context_len} tokens")
    if sa and sa.disable_radix_cache:
        header.append(f"  radix-cache:        disabled")
    header.append("")

    sections.append("\n".join(header))

    # Memory breakdown
    sections.append(format_breakdown_table(bd))

    if parsed.framework == "vllm":
        sections.append(format_vllm_evidence(parsed.vllm))

    # Per-rank comparison
    if smi_entries:
        sections.append(format_smi_table(smi_entries))

    # Sizing evidence can be present even when the log starts after server_args.
    if (
        sa
        or parsed.sw_kv_for_rank(bd.rank)
        or parsed.memory_profile_for_rank(bd.rank)
        or bd.recurrent_state_gib is not None
        or bd.gdn_ring_gib is not None
    ):
        sections.append(
            format_kv_pool_detail(
                parsed,
                bd,
                mc if sa else None,
                kv_dtype=sa.kv_cache_dtype if sa else "unknown",
                tp_size=sa.tp_size if sa else 1,
            )
        )

    # Concurrency
    if concurrency:
        sections.append(
            format_concurrency_table(
                concurrency, kv_dtype=sa.kv_cache_dtype if sa else "unknown"
            )
        )

    # Tuning suggestions
    sections.append(
        format_tuning_suggestions(
            bd,
            parsed,
            sa.kv_cache_dtype if sa else "unknown",
            gpu_hbm_gib,
            mc,
            sa.tp_size if sa else 1,
        )
    )

    return "\n".join(sections)


def sglang_report_warnings(parsed: ParsedLog, bd: MemoryBreakdown) -> List[str]:
    warnings = list(bd.warnings)
    if parsed.startup_warning:
        warnings.insert(0, parsed.startup_warning)
    if bd.unavailable - {"other_gib", "total_used_gib"}:
        warnings.append("Some memory data is missing; startup status is unknown.")
    return warnings


def generate_json_report(
    parsed: ParsedLog,
    bd: MemoryBreakdown,
    smi_entries: List[NvidiaSmiEntry],
    mc: Optional[ModelConfig],
    concurrency: List[ConcurrencyEstimate],
    gpu_key: str,
    gpu_hbm_gib: float,
) -> str:
    """Generate JSON report."""
    def available(key: str, value: float, digits: int = 2) -> Optional[float]:
        return None if key in bd.unavailable else round(value, digits)

    report = {
        "framework": parsed.framework,
        "model": parsed.server_args.model_path if parsed.server_args else None,
        "gpu": gpu_key,
        "gpu_hbm_gib": gpu_hbm_gib,
        "tp_size": parsed.server_args.tp_size if parsed.server_args else None,
        "pp_size": parsed.server_args.pp_size if parsed.server_args else None,
        "ep_size": parsed.server_args.ep_size if parsed.server_args else None,
        "mem_fraction_static": (
            parsed.server_args.mem_fraction_static if parsed.server_args else None
        ),
        "kv_cache_dtype": (
            parsed.server_args.kv_cache_dtype if parsed.server_args else None
        ),
        "memory_breakdown": {
            "rank": bd.rank,
            "model_weights_gib": available("model_weights_gib", bd.model_weights_gib),
            "kv_pool_gib": available("kv_pool_gib", bd.kv_pool_gib),
            "cuda_graph_gib": available("cuda_graph_gib", bd.cuda_graph_gib),
            "framework_overhead_gib": available(
                "framework_overhead_gib", bd.framework_overhead_gib
            ),
            "other_gib": available("other_gib", bd.other_gib),
            "total_used_gib": available("total_used_gib", bd.total_used_gib),
            "weight_pct": (
                available("model_weights_gib", bd.weight_pct, 1)
                if "total_used_gib" not in bd.unavailable
                else None
            ),
            "kv_pool_pct": (
                available("kv_pool_gib", bd.kv_pool_pct, 1)
                if "total_used_gib" not in bd.unavailable
                else None
            ),
        },
        "nvidia_smi": [
            {
                "rank": e.index,
                "used_mib": e.memory_used_mib,
                "free_mib": e.memory_free_mib,
            }
            for e in smi_entries
        ],
        "kv_pool": {},
        "concurrency": [],
        "vllm": {
            "initial_free_gib": parsed.vllm.initial_free_gib,
            "requested_utilization": parsed.vllm.requested_utilization,
            "requested_memory_gib": parsed.vllm.requested_memory_gib,
            "model_loading_gib": parsed.vllm.model_loading_gib,
            "available_kv_cache_gib": parsed.vllm.available_kv_cache_gib,
            "cuda_graph_gib": parsed.vllm.cuda_graph_gib,
            "gpu_kv_cache_tokens": parsed.vllm.gpu_kv_cache_tokens,
            "kv_capacity_scope": parsed.vllm.kv_capacity_scope,
            "max_num_seqs": parsed.vllm.max_num_seqs,
            "max_num_active_seqs": parsed.vllm.max_num_active_seqs,
            "max_model_len": parsed.vllm.max_model_len,
            "maximum_concurrency": parsed.vllm.maximum_concurrency,
            "mem_fraction_static": None,
            "cuda_graph_max_bs": None,
        },
    }

    if parsed.framework == "sglang":
        report["warnings"] = sglang_report_warnings(parsed, bd)
    if parsed.sglang_worker:
        report["sglang_worker"] = parsed.sglang_worker
    if parsed.vllm.worker:
        report["vllm"]["worker"] = parsed.vllm.worker

    dc = parsed.sw_kv_for_rank(bd.rank)
    mp = parsed.memory_profile_for_rank(bd.rank)
    if dc:
        report["kv_pool"] = {
            "bytes_per_full_token": dc.bytes_per_full_token,
            "available_bytes_gib": dc.available_bytes_gb,
            "full_token_count": dc.full_token,
        }
        if dc.fixed_reservations_gib:
            report["kv_pool"]["fixed_reservations_gib"] = dc.fixed_reservations_gib
    elif mp:
        report["kv_pool"] = {
            "available_gpu_memory_gib": mp.available_gpu_memory_gb,
            "total_gpu_memory_gib": mp.total_gpu_memory_gb,
            "rest_memory_gib": mp.rest_memory_gb,
        }

    if bd.recurrent_state_gib is not None:
        report["kv_pool"]["recurrent_state_gib"] = round(bd.recurrent_state_gib, 2)
    if bd.attention_kv_gib is not None and (
        bd.recurrent_state_gib is not None or bd.gdn_ring_gib is not None
    ):
        report["kv_pool"]["attention_kv_gib"] = round(bd.attention_kv_gib, 2)
    if bd.gdn_ring_gib is not None:
        report["kv_pool"]["gdn_ring_gib"] = round(bd.gdn_ring_gib, 3)
    if bd.logged_pool_lower_bound_gib is not None:
        report["kv_pool"]["logged_allocation_lower_bound_gib"] = round(
            bd.logged_pool_lower_bound_gib, 3
        )
        report["kv_pool"]["reported_size_basis"] = bd.partial_pool_basis

    if parsed.final_info:
        report["max_total_num_tokens"] = parsed.final_info.max_total_num_tokens
        report["max_running_requests"] = parsed.final_info.max_running_requests
        report["context_len"] = parsed.final_info.context_len or None

    for est in concurrency:
        row = {
            "request_tokens": est.request_tokens,
            "max_concurrent": est.max_concurrent,
            "allocated_kv_tokens_per_request": est.allocated_tokens,
            "kv_token_limit": est.token_limit,
            "binding_constraint": est.binding_constraint,
            "padding_slots": est.padding_slots,
            "unallocated_slots": est.unallocated_slots,
        }
        if est.exceeds_context:
            row["reason"] = "exceeds_context_length"
        report["concurrency"].append(row)

    if indexer_dtypes := parsed.qsa_indexer_dtypes.get(bd.rank):
        (
            report["kv_pool"]["qsa_indexer_dtype"],
            report["kv_pool"]["qsa_pending_ring_dtype"],
        ) = indexer_dtypes

    if mc:
        report["model_config"] = {
            "num_hidden_layers": mc.num_hidden_layers,
            "hidden_size": mc.hidden_size,
            "num_key_value_heads": mc.num_key_value_heads,
            "head_dim": mc.head_dim,
            "attention_type": mc.attention_type,
        }
        if mc.attention_type == "hybrid_gdn_qsa":
            report["model_config"].update(
                qsa_layers=mc.full_attention_layers,
                gdn_layers=(
                    mc.num_hidden_layers - mc.full_attention_layers
                    if mc.full_attention_layers is not None
                    else None
                ),
                indexer_budget=mc.qsa_indexer_budget,
                indexer_compress_ratio=mc.qsa_compress_ratio,
            )
            if dtypes := parsed.kv_storage_dtypes.get(bd.rank):
                report["kv_pool"]["storage_dtypes"] = sorted(dtypes)
        if mc.attention_type == "hybrid_gdn":
            report["model_config"]["full_attention_layers"] = mc.full_attention_layers
            if dtypes := parsed.kv_storage_dtypes.get(bd.rank):
                report["kv_pool"]["storage_dtypes"] = sorted(dtypes)
            report["kv_pool"]["theoretical_attention_bytes_per_token"] = (
                hybrid_kv_payload(parsed, mc, bd.rank)
            )

    return json.dumps(report, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="LLM Serving Capacity Analyzer — parse serving logs, decompose GPU memory, estimate max concurrency",
    )
    parser.add_argument(
        "--log-file", required=True, help="Path to SGLang/vLLM startup log file"
    )
    parser.add_argument(
        "--nvidia-smi-file",
        default=None,
        help="Path to nvidia-smi CSV output file (optional)",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type (e.g. h20, h100, h200, b200). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--config-json",
        default=None,
        help="Path to model config.json for KV cache byte estimation",
    )
    parser.add_argument(
        "--request-tokens",
        default=None,
        help="Comma-separated total request lengths (prompt + output tokens) for concurrency estimate (default: 4096,6144,8192)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--gpu-index",
        type=int,
        help="Physical nvidia-smi index for the selected worker",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--sglang-worker", help="Exact scheduler coordinates, e.g. 'PP1 TP0'"
    )
    selection.add_argument(
        "--vllm-worker", help="Exact decorated worker such as Worker_DP1_TP0"
    )
    selection.add_argument(
        "--target-rank",
        type=int,
        default=0,
        help="Target TP rank for breakdown (default: 0)",
    )

    args = parser.parse_args()
    request_tokens_list = None
    if args.request_tokens is not None:
        try:
            request_tokens_list = [int(x) for x in args.request_tokens.split(",")]
            if any(x <= 0 for x in request_tokens_list):
                raise ValueError
        except ValueError:
            parser.error("--request-tokens expects comma-separated positive integers")

    # Read log file
    if not os.path.exists(args.log_file):
        print(f"Error: log file not found: {args.log_file}", file=sys.stderr)
        sys.exit(1)

    with open(args.log_file) as f:
        log_text = f.read()

    # Parse log
    if args.vllm_worker:
        args.target_rank = vllm_worker_tp(args.vllm_worker)
    if args.sglang_worker:
        args.target_rank = _tp_rank(args.sglang_worker)
    try:
        parsed = parse_log(
            log_text, args.target_rank, args.vllm_worker, args.sglang_worker
        )
    except ValueError as exc:
        parser.error(str(exc))

    # Load nvidia-smi
    smi_entries = []
    if args.nvidia_smi_file and os.path.exists(args.nvidia_smi_file):
        with open(args.nvidia_smi_file) as f:
            smi_text = f.read()
        smi_entries = parse_nvidia_smi(smi_text)

    # Load GPU specs
    gpu_specs = load_gpu_specs()

    # Determine GPU type
    gpu_key = None
    if args.gpu:
        gpu_key = GPU_ALIAS.get(args.gpu.lower(), args.gpu.lower())
    else:
        gpu_key = infer_gpu_from_log(parsed, gpu_specs, args.target_rank)

    # decompose_memory prefers a logged/measured total over the SKU fallback.
    gpu_hbm_gib = gpu_specs.get(gpu_key, {}).get("hbm_gb", 0.0)

    # Load model config
    mc = None
    if args.config_json and os.path.exists(args.config_json):
        mc = load_model_config(args.config_json)

    # Decompose memory
    bd = decompose_memory(
        parsed, gpu_hbm_gib, smi_entries, args.target_rank, args.gpu_index
    )
    gpu_hbm_gib = bd.gpu_hbm_gib  # use the measured/logged total in every report
    if gpu_hbm_gib == 0:
        print(
            "Warning: Could not determine GPU HBM size. Supply --nvidia-smi-file or --gpu.",
            file=sys.stderr,
        )

    # Concurrency estimation
    concurrency = []
    if parsed.final_info:
        kv_pool_gib = (
            bd.kv_pool_gib if "kv_pool_gib" not in bd.unavailable else None
        )
        calc = parsed.sw_kv_for_rank(args.target_rank)
        bytes_per_full_token = calc.bytes_per_full_token if calc else 0.0

        kv_dtype = parsed.server_args.kv_cache_dtype if parsed.server_args else "bf16"

        concurrency = estimate_concurrency(
            parsed.final_info,
            kv_pool_gib,
            bytes_per_full_token,
            kv_dtype,
            request_tokens_list,
            page_size=parsed.kv_page_size or 1,
        )

    # Output
    if args.format == "json":
        print(
            generate_json_report(
                parsed,
                bd,
                smi_entries,
                mc,
                concurrency,
                gpu_key or "unknown",
                gpu_hbm_gib,
            )
        )
    else:
        print(
            generate_report(
                parsed,
                bd,
                smi_entries,
                mc,
                concurrency,
                gpu_key or "unknown",
                gpu_hbm_gib,
            )
        )


if __name__ == "__main__":
    main()
