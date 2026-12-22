"""Tests for llm-serving-capacity-planner/scripts/capacity_analyzer.py"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Add scripts dir to path
SCRIPT_DIR = Path(__file__).resolve().parents[1] / "skills" / "llm-serving-capacity-planner" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from capacity_analyzer import (
    GPU_ALIAS,
    GPU_SPECS_PATH,
    FinalInfo,
    ModelConfig,
    calc_kv_bytes_per_token,
    decompose_memory,
    estimate_concurrency,
    kv_dtype_bytes,
    load_gpu_specs,
    parse_sw_kv_memory_calc,
    parse_cuda_graph_end,
    parse_load_weight_begin,
    parse_log,
    parse_max_total_tokens,
    parse_memory_pool_end,
    parse_memory_profiling,
    parse_nvidia_smi,
    parse_server_args,
)

# ---------------------------------------------------------------------------
# Sample log fixtures
# ---------------------------------------------------------------------------

# SGLang log with mem-fraction-static=0.88 (bf16 KV, no Memory profiling line)
SGLANG_LOG_MFS088 = """\
[2026-05-15 08:39:19] INFO server_args.py:1217: Setting swa_full_tokens_ratio to 0.1 for DeepseekV4ForCausalLM.
[2026-05-15 08:39:19] server_args=ServerArgs(model_path='/root/workspace/models/DeepSeek-V4-Flash-Base', tp_size=8, pp_size=1, dp_size=1, ep_size=1, mem_fraction_static=0.88, kv_cache_dtype='bf16', cuda_graph_max_bs=320, disable_radix_cache=True, page_size=256)
[2026-05-15 08:39:36 TP0] Load weight begin. avail mem=93.61 GB
[2026-05-15 08:39:36 TP1] Load weight begin. avail mem=93.56 GB
[2026-05-15 08:39:36 TP2] Load weight begin. avail mem=93.56 GB
[2026-05-15 08:39:36 TP3] Load weight begin. avail mem=93.56 GB
[2026-05-15 08:39:36 TP4] Load weight begin. avail mem=93.56 GB
[2026-05-15 08:39:36 TP5] Load weight begin. avail mem=93.56 GB
[2026-05-15 08:39:36 TP6] Load weight begin. avail mem=93.56 GB
[2026-05-15 08:39:36 TP7] Load weight begin. avail mem=93.79 GB
[2026-05-15 08:39:53 TP0] DSv4 memory calculation: bytes_per_full_token=15955.85, available_bytes=45.78 GB, full_token=3080960
[2026-05-15 08:39:53 TP1] DSv4 memory calculation: bytes_per_full_token=15955.85, available_bytes=45.78 GB, full_token=3080960
[2026-05-15 08:39:53 TP0] Memory pool end. avail mem=10.18 GB
[2026-05-15 08:39:53 TP1] Memory pool end. avail mem=10.12 GB
[2026-05-15 08:40:32 TP0] Capture cuda graph end. Time elapsed: 54.61 s. mem usage=1.93 GB. avail mem=8.16 GB.
[2026-05-15 08:40:32 TP1] Capture cuda graph end. Time elapsed: 54.53 s. mem usage=1.93 GB. avail mem=8.11 GB.
[2026-05-15 08:40:32 TP0] max_total_num_tokens=3080960, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=256, context_len=1048576, available_gpu_mem=8.16 GB
[2026-05-15 08:40:33] The server is fired up and ready to roll!
"""

# SGLang log with mem-fraction-static=0.6 (fp8 KV, with Memory profiling line)
SGLANG_LOG_MFS060 = """\
[2026-05-15 09:09:21] INFO server_args.py:1217: Setting swa_full_tokens_ratio to 0.1 for DeepseekV4ForCausalLM.
[2026-05-15 09:09:22] server_args=ServerArgs(model_path='/root/workspace/models/DeepSeek-V4-Flash-Base', tp_size=8, pp_size=1, dp_size=1, ep_size=1, mem_fraction_static=0.60, kv_cache_dtype='fp8_e4m3', cuda_graph_max_bs=320, disable_radix_cache=True, page_size=256)
[2026-05-15 09:09:36 TP0] Load weight begin. avail mem=93.61 GB
[2026-05-15 09:09:36 TP1] Load weight begin. avail mem=93.56 GB
[2026-05-15 09:09:53 TP0] Memory profiling: available_gpu_memory=57.01 GB, total_gpu_memory=93.58 GB, mem_fraction_static=0.60, rest_memory=19.58 GB
[2026-05-15 09:09:53 TP1] Memory profiling: available_gpu_memory=57.01 GB, total_gpu_memory=93.58 GB, mem_fraction_static=0.60, rest_memory=19.58 GB
[2026-05-15 09:09:53 TP0] DSv4 memory calculation: bytes_per_full_token=15955.85, available_bytes=19.58 GB, full_token=1317632
[2026-05-15 09:09:53 TP1] DSv4 memory calculation: bytes_per_full_token=15955.85, available_bytes=19.58 GB, full_token=1317632
[2026-05-15 09:09:53 TP0] Memory pool end. avail mem=36.31 GB
[2026-05-15 09:09:54 TP1] Memory pool end. avail mem=36.26 GB
[2026-05-15 09:10:49 TP0] Capture cuda graph end. Time elapsed: 55.46 s. mem usage=1.93 GB. avail mem=34.28 GB.
[2026-05-15 09:10:49 TP1] Capture cuda graph end. Time elapsed: 55.46 s. mem usage=1.93 GB. avail mem=34.24 GB.
[2026-05-15 09:10:50 TP0] max_total_num_tokens=1317632, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=256, context_len=1048576, available_gpu_mem=34.28 GB
[2026-05-15 09:10:53] The server is fired up and ready to roll!
"""

VLLM_LOG = """\
INFO vllm engine starting
Initial free memory: 79.20 GiB; Requested memory: 0.900000 (util), 72.00 GiB
Model loading took 14.50 GiB memory and 12.000000 seconds
Available KV cache memory: 52.25 GiB
Graph capturing finished in 8 secs, took 1.25 GiB
GPU KV cache size: 1,572,864 tokens
Maximum concurrency for 8,192 tokens per request: 192.00x
"""

NVIDIA_SMI_MFS088 = """\
0, 89846 MiB, 7522 MiB
1, 89942 MiB, 7426 MiB
2, 89942 MiB, 7426 MiB
3, 89942 MiB, 7426 MiB
4, 89942 MiB, 7426 MiB
5, 89942 MiB, 7426 MiB
6, 89942 MiB, 7426 MiB
7, 89462 MiB, 7906 MiB
"""

NVIDIA_SMI_MFS060 = """\
0, 63092 MiB, 34276 MiB
1, 63188 MiB, 34180 MiB
2, 63188 MiB, 34180 MiB
3, 63188 MiB, 34180 MiB
4, 63188 MiB, 34180 MiB
5, 63188 MiB, 34180 MiB
6, 63188 MiB, 34180 MiB
7, 62708 MiB, 34660 MiB
"""


# ---------------------------------------------------------------------------
# Test: individual line parsers
# ---------------------------------------------------------------------------

class TestLineParsers:
    def test_parse_server_args(self):
        line = "server_args=ServerArgs(model_path='/root/workspace/models/DeepSeek-V4-Flash-Base', tp_size=8, pp_size=1, dp_size=1, ep_size=1, mem_fraction_static=0.88, kv_cache_dtype='bf16', cuda_graph_max_bs=320, disable_radix_cache=True, page_size=256)"
        sa = parse_server_args(line)
        assert sa.model_path == "/root/workspace/models/DeepSeek-V4-Flash-Base"
        assert sa.tp_size == 8
        assert sa.mem_fraction_static == 0.88
        assert sa.kv_cache_dtype == "bf16"
        assert sa.disable_radix_cache is True
        assert sa.cuda_graph_max_bs == 320

    def test_parse_server_args_fp8(self):
        line = "server_args=ServerArgs(model_path='test', tp_size=4, mem_fraction_static=0.60, kv_cache_dtype='fp8_e4m3', disable_radix_cache=False)"
        sa = parse_server_args(line)
        assert sa.tp_size == 4
        assert sa.mem_fraction_static == 0.60
        assert sa.kv_cache_dtype == "fp8_e4m3"
        assert sa.disable_radix_cache is False

    def test_parse_load_weight_begin(self):
        line = "[2026-05-15 08:39:36 TP0] Load weight begin. avail mem=93.61 GB"
        ck = parse_load_weight_begin(line)
        assert ck is not None
        assert ck.rank == 0
        assert ck.avail_gb == 93.61
        assert ck.label == "load_weight_begin"

    def test_parse_memory_profiling(self):
        line = "[2026-05-15 09:09:53 TP0] Memory profiling: available_gpu_memory=57.01 GB, total_gpu_memory=93.58 GB, mem_fraction_static=0.60, rest_memory=19.58 GB"
        mp = parse_memory_profiling(line)
        assert mp is not None
        assert mp.rank == 0
        assert mp.available_gpu_memory_gb == 57.01
        assert mp.total_gpu_memory_gb == 93.58
        assert mp.mem_fraction_static == 0.60
        assert mp.rest_memory_gb == 19.58

    def test_parse_sw_kv_memory_calc_legacy(self):
        """Legacy format: 'DSv4 memory calculation:' should still be parsed."""
        line = "[2026-05-15 09:09:53 TP0] DSv4 memory calculation: bytes_per_full_token=15955.85, available_bytes=19.58 GB, full_token=1317632"
        dc = parse_sw_kv_memory_calc(line)
        assert dc is not None
        assert dc.rank == 0
        assert dc.bytes_per_full_token == 15955.85
        assert dc.available_bytes_gb == 19.58
        assert dc.full_token == 1317632

    def test_parse_sw_kv_memory_calc_new_format(self):
        """New format: 'SW KV memory calculation:' should be parsed."""
        line = "[2026-05-15 09:09:53 TP0] SW KV memory calculation: bytes_per_full_token=15955.85, available_bytes=19.58 GB, full_token=1317632"
        dc = parse_sw_kv_memory_calc(line)
        assert dc is not None
        assert dc.rank == 0
        assert dc.bytes_per_full_token == 15955.85
        assert dc.available_bytes_gb == 19.58
        assert dc.full_token == 1317632

    def test_parse_memory_pool_end(self):
        line = "[2026-05-15 08:39:53 TP0] Memory pool end. avail mem=10.18 GB"
        ck = parse_memory_pool_end(line)
        assert ck is not None
        assert ck.rank == 0
        assert ck.avail_gb == 10.18
        assert ck.label == "memory_pool_end"

    def test_parse_cuda_graph_end(self):
        line = "[2026-05-15 08:40:32 TP0] Capture cuda graph end. Time elapsed: 54.61 s. mem usage=1.93 GB. avail mem=8.16 GB."
        cg = parse_cuda_graph_end(line)
        assert cg is not None
        assert cg.rank == 0
        assert cg.elapsed_s == 54.61
        assert cg.mem_usage_gb == 1.93
        assert cg.avail_gb == 8.16

    def test_parse_max_total_tokens(self):
        line = "[2026-05-15 08:40:32 TP0] max_total_num_tokens=3080960, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=256, context_len=1048576, available_gpu_mem=8.16 GB"
        fi = parse_max_total_tokens(line)
        assert fi is not None
        assert fi.max_total_num_tokens == 3080960
        assert fi.max_running_requests == 256
        assert fi.context_len == 1048576
        assert fi.available_gpu_mem_gb == 8.16

    def test_parse_nvidia_smi(self):
        entries = parse_nvidia_smi(NVIDIA_SMI_MFS088)
        assert len(entries) == 8
        assert entries[0].index == 0
        assert entries[0].memory_used_mib == 89846
        assert entries[0].memory_free_mib == 7522
        assert entries[7].index == 7
        assert entries[7].memory_used_mib == 89462


# ---------------------------------------------------------------------------
# Test: full log parsing
# ---------------------------------------------------------------------------

class TestLogParsing:
    def test_parse_mfs088_log(self):
        parsed = parse_log(SGLANG_LOG_MFS088)
        assert parsed.framework == "sglang"
        assert parsed.server_args is not None
        assert parsed.server_args.mem_fraction_static == 0.88
        assert parsed.server_args.kv_cache_dtype == "bf16"
        assert len(parsed.checkpoints) == 10  # 8 load_weight_begin + 2 memory_pool_end
        assert len(parsed.sw_kv_calcs) == 2
        assert len(parsed.cuda_graphs) == 2
        assert parsed.final_info is not None
        assert parsed.final_info.max_total_num_tokens == 3080960
        # No Memory profiling lines in this log
        assert len(parsed.memory_profilings) == 0

    def test_parse_mfs060_log(self):
        parsed = parse_log(SGLANG_LOG_MFS060)
        assert parsed.framework == "sglang"
        assert parsed.server_args is not None
        assert parsed.server_args.mem_fraction_static == 0.60
        assert parsed.server_args.kv_cache_dtype == "fp8_e4m3"
        assert len(parsed.memory_profilings) == 2
        assert len(parsed.sw_kv_calcs) == 2
        assert parsed.final_info is not None
        assert parsed.final_info.max_total_num_tokens == 1317632

    def test_parse_current_vllm_capacity_evidence(self):
        parsed = parse_log(VLLM_LOG)
        assert parsed.framework == "vllm"
        assert parsed.server_args is None
        assert parsed.vllm.initial_free_gib == 79.20
        assert parsed.vllm.requested_utilization == 0.9
        assert parsed.vllm.requested_memory_gib == 72.0
        assert parsed.vllm.model_loading_gib == 14.5
        assert parsed.vllm.available_kv_cache_gib == 52.25
        assert parsed.vllm.cuda_graph_gib == 1.25
        assert parsed.vllm.gpu_kv_cache_tokens == 1_572_864
        assert parsed.vllm.max_model_len == 8192
        assert parsed.vllm.maximum_concurrency == 192.0


# ---------------------------------------------------------------------------
# Test: memory decomposition
# ---------------------------------------------------------------------------

class TestMemoryDecomposition:
    def test_decompose_mfs088_no_smi(self):
        """Test decomposition for mfs=0.88 log without nvidia-smi data."""
        parsed = parse_log(SGLANG_LOG_MFS088)
        # H20 has 96 GiB HBM (approx 95.58 GiB actual)
        gpu_hbm = 95.58
        bd = decompose_memory(parsed, gpu_hbm, target_rank=0)

        # Framework overhead
        assert abs(bd.framework_overhead_gib - (95.58 - 93.61)) < 0.01

        # KV pool from SW KV calc
        assert abs(bd.kv_pool_gib - 45.78) < 0.01

        # Model weights = (93.61 - 10.18) - 45.78 = 37.65
        assert abs(bd.model_weights_gib - 37.65) < 0.01

        # CUDA graph
        assert abs(bd.cuda_graph_gib - 1.93) < 0.01

    def test_decompose_mfs060_with_smi(self):
        """Test decomposition for mfs=0.60 log with nvidia-smi data."""
        parsed = parse_log(SGLANG_LOG_MFS060)
        smi_entries = parse_nvidia_smi(NVIDIA_SMI_MFS060)
        gpu_hbm = 95.58
        bd = decompose_memory(parsed, gpu_hbm, smi_entries, target_rank=0)

        # Framework overhead
        assert abs(bd.framework_overhead_gib - ((smi_entries[0].memory_used_mib + smi_entries[0].memory_free_mib) / 1024 - 93.61)) < 0.01

        # KV pool from Memory profiling rest_memory
        assert abs(bd.kv_pool_gib - 19.58) < 0.01

        # Model weights via Memory profiling: avail_before_weight - total_gpu_memory
        # 93.61 - 93.58 = 0.03? No, that's wrong.
        # Actually with both Memory profiling and pool_end, we use the pool_end method
        # weight = (avail_before_weight - avail_after_pool) - kv_pool
        # = (93.61 - 36.31) - 19.58 = 37.72
        # But with Memory profiling: weight = avail_before_weight - total_gpu_memory = 93.61 - 93.58 = 0.03
        # The code should prefer the more reliable method
        assert bd.model_weights_gib > 30  # Weights should be ~37 GB

        # CUDA graph
        assert abs(bd.cuda_graph_gib - 1.93) < 0.01

        # nvidia-smi data
        assert bd.smi_used_mib == 63092

    def test_decompose_mfs088_with_smi(self):
        """Test decomposition for mfs=0.88 log with nvidia-smi, checking totals."""
        parsed = parse_log(SGLANG_LOG_MFS088)
        smi_entries = parse_nvidia_smi(NVIDIA_SMI_MFS088)
        gpu_hbm = 95.58
        bd = decompose_memory(parsed, gpu_hbm, smi_entries, target_rank=0)

        # Total used should match nvidia-smi
        assert abs(bd.total_used_gib - 89846 / 1024.0) < 0.1

        # Percentages should sum to ~100%
        total_pct = bd.weight_pct + bd.kv_pool_pct + bd.cuda_graph_pct + bd.framework_pct + bd.other_pct
        assert abs(total_pct - 100.0) < 1.0


# ---------------------------------------------------------------------------
# Test: KV cache byte calculation
# ---------------------------------------------------------------------------

class TestKVBytesCalculation:
    def test_kv_dtype_bytes(self):
        assert kv_dtype_bytes("bf16") == 2
        assert kv_dtype_bytes("fp8_e4m3") == 1
        assert kv_dtype_bytes("fp8_e5m2") == 1
        assert kv_dtype_bytes("float32") == 4
        assert kv_dtype_bytes("auto") == 2  # default

    def test_gqa_kv_bytes(self):
        """Standard GQA: per_token = 2 * L * kv_heads * head_dim * dtype_bytes / tp_size"""
        mc = ModelConfig(
            num_hidden_layers=32,
            num_key_value_heads=8,
            head_dim=128,
            attention_type="gqa",
        )
        # GQA with kv_heads=8, tp=8: kv_heads_per_gpu=1
        per_token = calc_kv_bytes_per_token(mc, tp_size=8, kv_dtype_bytes=2)
        expected = 2 * 32 * 1 * 128 * 2  # 16384 bytes
        assert abs(per_token - expected) < 1

    def test_gqa_kv_bytes_replication(self):
        """GQA with kv_heads < tp_size: KV is replicated."""
        mc = ModelConfig(
            num_hidden_layers=32,
            num_key_value_heads=1,
            head_dim=512,
            attention_type="gqa",
        )
        # kv_heads=1 < tp=8: replicated, kv_heads_per_gpu = 1 (not 1/8)
        per_token = calc_kv_bytes_per_token(mc, tp_size=8, kv_dtype_bytes=2)
        expected = 2 * 32 * 1 * 512 * 2  # 65536 bytes
        assert abs(per_token - expected) < 1

    def test_mla_kv_bytes(self):
        """MLA stores one latent and one RoPE key per layer."""
        mc = ModelConfig(
            num_hidden_layers=61,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            attention_type="mla",
        )
        per_token = calc_kv_bytes_per_token(mc, tp_size=8, kv_dtype_bytes=2)
        expected = 61 * (512 + 64) * 2  # 70272 bytes
        assert abs(per_token - expected) < 1

    def test_csa_hca_returns_zero(self):
        """CSA/HCA models cannot be calculated without SWA parameters."""
        mc = ModelConfig(
            num_hidden_layers=43,
            attention_type="csa_hca",
            compress_ratios=[0, 0, 4, 128],
        )
        per_token = calc_kv_bytes_per_token(mc, tp_size=8, kv_dtype_bytes=2)
        assert per_token == 0.0  # Should return 0, indicating log data should be used


# ---------------------------------------------------------------------------
# Test: GPU spec aliases
# ---------------------------------------------------------------------------

class TestGpuSpecs:
    def test_local_gpu_aliases_resolve_to_specs(self):
        specs = load_gpu_specs()
        assert "llm-serving-capacity-planner" in GPU_SPECS_PATH
        for alias, canonical in {
            "h100": "h100-sxm-80gb",
            "h200": "h200-sxm-141gb",
            "b200": "b200-sxm-180gb",
        }.items():
            assert GPU_ALIAS[alias] == canonical
            assert canonical in specs
            assert specs[canonical]["hbm_gb"] > 0


# ---------------------------------------------------------------------------
# Test: concurrency estimation
# ---------------------------------------------------------------------------

class TestConcurrencyEstimation:
    def test_basic_concurrency(self):
        fi = FinalInfo(
            max_total_num_tokens=3080960,
            max_running_requests=256,
        )
        estimates = estimate_concurrency(
            fi, kv_pool_gib=45.78, bytes_per_full_token=15955.85, kv_dtype="bf16",
            request_tokens_list=[6144],
        )
        assert len(estimates) == 1
        est = estimates[0]
        # 3080960 / 6144 = 501.3, min(501, 256) = 256
        assert est.max_concurrent == 256
        assert est.request_tokens == 6144

    def test_concurrency_token_limited(self):
        fi = FinalInfo(
            max_total_num_tokens=1317632,
            max_running_requests=256,
        )
        estimates = estimate_concurrency(
            fi, kv_pool_gib=19.58, bytes_per_full_token=15955.85, kv_dtype="fp8_e4m3",
            request_tokens_list=[6144],
        )
        est = estimates[0]
        # 1317632 / 6144 = 214.5, min(214, 256) = 214
        assert est.max_concurrent == 214

    def test_concurrency_multiple_lengths(self):
        fi = FinalInfo(
            max_total_num_tokens=3080960,
            max_running_requests=512,
        )
        estimates = estimate_concurrency(
            fi, kv_pool_gib=45.78, bytes_per_full_token=15955.85, kv_dtype="bf16",
            request_tokens_list=[4096, 6144, 8192],
        )
        assert len(estimates) == 3
        # 3080960 / 4096 = 752.2, min(752, 512) = 512
        assert estimates[0].max_concurrent == 512
        # 3080960 / 6144 = 501.3, min(501, 512) = 501
        assert estimates[1].max_concurrent == 501
        # 3080960 / 8192 = 376.0, min(376, 512) = 376
        assert estimates[2].max_concurrent == 376


# ---------------------------------------------------------------------------
# Test: end-to-end with actual log files
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_mfs088_text_output(self):
        """Test full text output for mfs=0.88 log."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(SGLANG_LOG_MFS088)
            log_path = f.name

        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"),
                 "--log-file", log_path, "--gpu", "h20", "--format", "text"],
                capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == 0, f"Script failed: {result.stderr}"
            output = result.stdout
            assert "Memory Breakdown" in output
            assert "KV Cache Pool" in output
            assert "Model Weights" in output
            assert "CUDA Graph" in output
            assert "37.65" in output  # model weights
            assert "45.78" in output  # KV pool
            assert "1.93" in output   # CUDA graph
            assert "3080960" in output  # max_total_num_tokens
        finally:
            os.unlink(log_path)

    def test_mfs060_text_output(self):
        """Test full text output for mfs=0.60 log."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(SGLANG_LOG_MFS060)
            log_path = f.name

        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"),
                 "--log-file", log_path, "--gpu", "h20", "--format", "text"],
                capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == 0, f"Script failed: {result.stderr}"
            output = result.stdout
            assert "Memory Breakdown" in output
            assert "19.58" in output   # KV pool (rest_memory)
            assert "1317632" in output  # max_total_num_tokens
        finally:
            os.unlink(log_path)

    def test_mfs060_json_output(self):
        """Test JSON output for mfs=0.60 log."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(SGLANG_LOG_MFS060)
            log_path = f.name

        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"),
                 "--log-file", log_path, "--gpu", "h20", "--format", "json"],
                capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == 0, f"Script failed: {result.stderr}"
            data = json.loads(result.stdout)
            assert data["framework"] == "sglang"
            assert data["kv_cache_dtype"] == "fp8_e4m3"
            assert data["max_total_num_tokens"] == 1317632
            assert "memory_breakdown" in data
            assert abs(data["memory_breakdown"]["kv_pool_gib"] - 19.58) < 0.01
        finally:
            os.unlink(log_path)

    def test_with_nvidia_smi_file(self):
        """Test with nvidia-smi file input."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(SGLANG_LOG_MFS088)
            log_path = f.name

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(NVIDIA_SMI_MFS088)
            smi_path = f.name

        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"),
                 "--log-file", log_path, "--nvidia-smi-file", smi_path,
                 "--gpu", "h20", "--format", "text"],
                capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == 0, f"Script failed: {result.stderr}"
            output = result.stdout
            assert "Per-Rank Comparison" in output
            assert "89846" in output  # TP0 used MiB
        finally:
            os.unlink(log_path)
            os.unlink(smi_path)

    def test_custom_request_tokens(self):
        """Test with custom request token lengths."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(SGLANG_LOG_MFS088)
            log_path = f.name

        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"),
                 "--log-file", log_path, "--gpu", "h20",
                 "--request-tokens", "2048,4096,16384"],
                capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == 0, f"Script failed: {result.stderr}"
            output = result.stdout
            assert "2048" in output
            assert "16384" in output
        finally:
            os.unlink(log_path)

    def test_vllm_json_output_contains_only_proven_evidence(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write(VLLM_LOG)
            log_path = f.name

        try:
            import subprocess

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "capacity_analyzer.py"),
                    "--log-file",
                    log_path,
                    "--gpu",
                    "h100",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert result.returncode == 0, f"Script failed: {result.stderr}"
            data = json.loads(result.stdout)
            assert data["framework"] == "vllm"
            assert data["vllm"]["gpu_kv_cache_tokens"] == 1_572_864
            assert data["vllm"]["maximum_concurrency"] == 192.0
            assert data["vllm"]["mem_fraction_static"] is None
            assert data["vllm"]["cuda_graph_max_bs"] is None
        finally:
            os.unlink(log_path)


def test_weight_estimate_uses_free_memory_not_reservation_baseline():
    log = "\n".join(
        line for line in SGLANG_LOG_MFS060.splitlines()
        if "Memory pool end" not in line
    )
    bd = decompose_memory(parse_log(log), 96.0, target_rank=0)
    assert abs(bd.model_weights_gib - (93.61 - 57.01)) < 1e-6


def test_head_sglang_config_pool_and_phase_capture():
    log = """[time] server_args={'model_path': 'test', 'tp_size': 1, 'mem_fraction_static': 0.75, 'kv_cache_dtype': 'nvfp4'}
[time] Load weight begin. avail mem=80 GB
[time] Load weight end. elapsed=1 s, type=Model, avail mem=60 GB, mem usage=20 GB.
[time] KV Cache is allocated. dtype: bf16, #tokens: 128, K size: 10 GB, V size: 5 GB
[time] Capture target decode CUDA graph end. elapsed=2 s, mem usage=1 GB, avail mem=44 GB.
[time] Capture draft decode CUDA graph end. elapsed=1 s, mem usage=0.5 GB, avail mem=43.5 GB.
[time] max_total_num_tokens=128, chunked_prefill_size=-1, max_prefill_tokens=128, max_running_requests=8, context_len=8192, available_cpu_mem=43.5 GB"""
    parsed = parse_log(log)
    assert parsed.framework == "sglang"
    assert parsed.server_args.mem_fraction_static == .75
    assert parsed.final_info.chunked_prefill_size == -1
    bd = decompose_memory(parsed, 80)
    assert (bd.model_weights_gib, bd.kv_pool_gib, bd.cuda_graph_gib) == (20, 15, 1.5)
    assert kv_dtype_bytes("nvfp4") == .5


def test_head_rank_tags_dsv4_keys_and_vllm_scheduler_cap():
    line = "[time TP2 EP2] DSV4 memory calculation: unified=True, bytes_per_full_token=528, available_bytes=12 GB, c128_state_fixed=1 GB, full_token=100"
    calc = parse_sw_kv_memory_calc(line)
    assert (calc.rank, calc.full_token) == (2, 100)
    parsed = parse_log("vllm non-default args: {'max_num_seqs': 512}\nXPU KV cache size: 1,572,864 tokens, Maximum concurrency for 8,192 tokens per request: 192.00x")
    assert parsed.final_info.max_running_requests == 512
    assert parsed.final_info.max_total_num_tokens // 4096 == 384
    unknown = parse_log("vllm\nGPU KV cache size: 1,572,864 tokens, Maximum concurrency for 8,192 tokens per request: 192.00x")
    assert unknown.final_info.max_running_requests is None
    estimates = estimate_concurrency(unknown.final_info, 0, 0, "auto", [4096])
    assert estimates[0].max_concurrent == 384


def test_vllm_info_memory_total_and_explicit_kv_budget():
    parsed = parse_log("vllm Free memory on device (75.0/80.0 GiB) on startup. Desired GPU memory utilization is (0.9, 72.0 GiB). Actual usage is 20.0 GiB for consumed memory (weights + non-torch), 2.0 GiB for peak activation, and 1.0 GiB for CUDAGraph memory. Current kv cache memory in use is 49.0 GiB.")
    bd = decompose_memory(parsed, 96)
    assert bd.gpu_hbm_gib == 80
    assert bd.kv_pool_gib == 49
    explicit = parse_log("vllm Initial free memory 75.0 GiB, reserved 40.0 GiB memory for KV Cache as specified by kv_cache_memory_bytes config and skipped memory profiling")
    assert explicit.vllm.available_kv_cache_gib == 40


def test_partial_kv_head_replication_uses_one_head_per_rank():
    # Both upstream ModelConfig.get_num_kv_heads use max(1, heads // TP).
    mc = ModelConfig(num_hidden_layers=32, num_key_value_heads=4, head_dim=128)
    assert calc_kv_bytes_per_token(mc, 8, 2) == 2 * 32 * 128 * 2


def test_mamba_physical_allocations_survive_post_capture_kv_replacement():
    # Exact main Mamba emitter has no space before GB and includes intermediate
    # speculative buffers. Post-capture resizes KV only, not these state buffers.
    parsed = parse_log('''server_args={'tp_size': 1}
[TP0] Load weight end. elapsed=1.00 s, mem usage=10.00 GB.
[TP0] Load weight end. elapsed=1.00 s, mem usage=2.00 GB.
[TP0] Mamba Cache is allocated. max_mamba_cache_size: 512, conv_state size: 0.20GB, ssm_state size: 0.50GB intermediate_ssm_state_cache size: 0.10GB intermediate_conv_window_cache size: 0.05GB
[TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 10000, K size: 3.00 GB, V size: 3.00 GB
[TP0] Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 10000, KV size: 4.00 GB, avail mem=50.00 GB
''')
    bd = decompose_memory(parsed, 80)
    assert abs(bd.kv_pool_gib - 4.85) < 1e-8
    assert bd.model_weights_gib == 12


def test_mla_report_formula_matches_latent_storage():
    from capacity_analyzer import MemoryBreakdown, ParsedLog, format_kv_pool_detail
    mc = ModelConfig(num_hidden_layers=61, kv_lora_rank=512, qk_rope_head_dim=64, attention_type='mla')
    report = format_kv_pool_detail(ParsedLog(), MemoryBreakdown(), mc, 'bf16', 8)
    assert '70272 bytes' in report
    assert '(512 latent + 64 RoPE key)' in report
    assert '= 2 x 61 layers' not in report


def test_post_capture_target_va_bound_preserves_independent_draft_pool():
    # Legacy EAGLE logs: the target emits a VA bound while the independent
    # draft pool is physically allocated before the target's final resize.
    parsed = parse_log('''server_args={'tp_size': 1, 'speculative_algorithm': 'EAGLE'}
[TP0] KV Cache VA upper bound. dtype: torch.bfloat16, #tokens: 10000, K size: 20.00 GB, V size: 20.00 GB
[TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 10000, K size: 1.00 GB, V size: 1.00 GB
[TP0] Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 10000, KV size: 30.00 GB, avail mem=40.00 GB
[TP0] Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 9000, KV size: 28.00 GB, avail mem=42.00 GB
''')
    assert decompose_memory(parsed, 80).kv_pool_gib == 30


def test_post_capture_dflash_drafts_add_to_target_and_reset_each_round():
    log = '''server_args={'tp_size': 2, 'speculative_algorithm': 'DFLASH'}
[TP0] KV Cache VA upper bound. dtype: torch.bfloat16, #tokens: 10000, KV size: 40.00 GB
[TP0] Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 10000, KV size: 30.00 GB, avail mem=40.00 GB
[TP0] Post-capture KV sizing: draft KV cache allocated. dtype: torch.bfloat16, #tokens: 10000, KV size: 2.00 GB
[TP1] Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 9000, KV size: 27.00 GB, avail mem=42.00 GB
[TP1] Post-capture KV sizing: draft KV cache allocated. dtype: torch.bfloat16, #tokens: 9000, KV size: 1.50 GB
'''
    assert decompose_memory(parse_log(log), 80).kv_pool_gib == 32
    log += '''[TP0] Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 9000, KV size: 28.00 GB, avail mem=42.00 GB
[TP0] Post-capture KV sizing: draft KV cache allocated. dtype: torch.bfloat16, #tokens: 9000, KV size: 1.80 GB
[TP0] Post-capture KV sizing: draft KV cache allocated. dtype: torch.bfloat16, #tokens: 9000, KV size: 0.20 GB
'''
    parsed = parse_log(log)
    assert decompose_memory(parsed, 80).kv_pool_gib == 30
    assert decompose_memory(parsed, 80, target_rank=1).kv_pool_gib == 28.5


def test_dsv4_capacity_reports_follow_selected_tp_rank(tmp_path):
    import subprocess

    log = tmp_path / "interleaved.log"
    log.write_text(
        "sglang\n"
        "[TP1] DSV4 memory calculation: bytes_per_full_token=400, available_bytes=11.25 GB, c128_state_fixed=0.50 GB, full_token=800\n"
        "[TP0] DSV4 memory calculation: bytes_per_full_token=512, available_bytes=9 GB, swa_fixed=1 GB, full_token=512\n"
        "[TP0] max_total_num_tokens=512, chunked_prefill_size=-1, max_prefill_tokens=512, max_running_requests=2, context_len=512, available_gpu_mem=2 GB\n"
    )
    cmd = [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"), "--log-file", str(log), "--gpu", "h200"]
    for rank, budget, full_tokens, byte_cost, fixed in [
        (0, 9, 512, 512, {"swa_fixed": 1}),
        (1, 11.25, 800, 400, {"c128_state_fixed": 0.50}),
    ]:
        rank_cmd = [*cmd, "--target-rank", str(rank)]
        report = json.loads(subprocess.check_output([*rank_cmd, "--format", "json"], text=True))
        assert report["memory_breakdown"]["kv_pool_gib"] == budget
        assert report["kv_pool"] == {
            "available_bytes_gib": budget, "full_token_count": full_tokens,
            "bytes_per_full_token": byte_cost, "fixed_reservations_gib": fixed,
        }
        table = subprocess.check_output(rank_cmd, text=True)
        assert f"bytes_per_full_token = {byte_cost:.2f}" in table
        assert f"full_token count:   {full_tokens}" in table

    missing = json.loads(subprocess.check_output([*cmd, "--target-rank", "2", "--format", "json"], text=True))
    assert missing["kv_pool"] == {}
    assert missing["memory_breakdown"]["kv_pool_gib"] is None


def test_vllm_profiler_repr_preserves_top_level_cap_and_context_boundary(tmp_path):
    import subprocess

    log = tmp_path / "startup.log"
    log.write_text(
        "vllm non-default args: {'profiler_config': ProfilerConfig(profiler='torch'), "
        "'nested': {'max_num_seqs': 99}, 'max_num_seqs': 4}\n"
        "Free memory on device (266.87/267.68 GiB) on startup. Desired GPU memory "
        "utilization is (0.15, 40.15 GiB). Actual usage is 1.04 GiB for consumed "
        "memory (weights + non-torch), 0.07 GiB for peak activation, and 0.0 GiB "
        "for CUDAGraph memory. Current kv cache memory in use is 39.04 GiB.\n"
        "GPU + host KV cache size: 3,334,144 tokens, "
        "Maximum concurrency for 512 tokens per request: 6512.00x\n"
    )
    cmd = [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"),
           "--log-file", str(log), "--request-tokens", "128,512,513"]
    result = subprocess.run(cmd + ["--format", "json"], capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    assert data["gpu_hbm_gib"] == 267.68
    assert not result.stderr
    assert data["context_len"] == 512 and data["max_running_requests"] == 4
    assert data["vllm"]["kv_capacity_scope"] == "GPU + host"
    assert data["vllm"]["maximum_concurrency"] == 6512
    assert [row["max_concurrent"] for row in data["concurrency"]] == [4, 4, 0]
    assert data["concurrency"][-1]["reason"] == "exceeds_context_length"
    text = subprocess.check_output(cmd, text=True)
    assert "exceeds context length" in text and "GPU + host" in text


def test_scheduler_cap_ignores_nested_and_noninteger_settings():
    for fields in ["'nested': {'max_num_seqs': 4}", "'max_num_seqs': True",
                   "'max_num_seqs': '4'", "'max_num_seqs': unknown(4)", "'max_num_seqs': -1"]:
        parsed = parse_log("vllm non-default args: {" + fields + "}\n" + VLLM_LOG)
        assert parsed.final_info.max_running_requests is None


def test_sglang_total_length_gate_keeps_unknown_context_usable():
    fi = parse_log(SGLANG_LOG_MFS060).final_info
    fi.context_len = 2048
    assert [e.max_concurrent for e in estimate_concurrency(fi, 1, 0, "auto", [2048, 2049])] == [256, 0]
    fi.context_len = 0
    assert estimate_concurrency(fi, 1, 0, "auto", [2049])[0].max_concurrent == 256


def test_free_memory_alone_cannot_supply_total_hbm(tmp_path):
    import subprocess

    log = tmp_path / "startup.log"
    log.write_text("[time TP0] Load weight begin. avail mem=266.90 GB\n")
    cmd = [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"), "--log-file", str(log)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "HBM unknown" in result.stdout and "total or pre-load free memory unknown" in result.stdout
    assert "Could not determine GPU HBM size" in result.stderr
    smi = tmp_path / "smi.txt"
    smi.write_text("0, 1024 MiB, 273088 MiB\n")
    result = subprocess.run(cmd + ["--nvidia-smi-file", str(smi), "--format", "json"],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["gpu_hbm_gib"] == (1024 + 273088) / 1024
    assert not result.stderr


def test_vllm_running_admission_limit_with_or_without_explicit_runner_slots():
    # A trimmed startup fragment may lack the vLLM banner.
    capacity = "GPU KV cache size: 16,384 tokens, Maximum concurrency for 512 tokens per request: 32.00x"
    for settings in ["'max_num_active_seqs': 3", "'max_num_active_seqs': 3, 'max_num_seqs': 8"]:
        parsed = parse_log("non-default args: {" + settings + "}\n" + capacity)
        assert parsed.framework == "vllm"
        assert parsed.vllm.max_num_active_seqs == 3
        assert parsed.final_info.max_running_requests == 3
        assert estimate_concurrency(parsed.final_info, 0, 0, "auto", [512])[0].max_concurrent == 3


def test_qwen_hybrid_counts_full_attention_layers_and_separates_recurrent_state(tmp_path):
    from capacity_analyzer import generate_json_report, generate_report, hybrid_kv_payload, load_model_config

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"text_config": {
        "model_type": "qwen3_5_moe_text", "num_hidden_layers": 48,
        "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 256,
        "full_attention_interval": 4,
    }}))
    mc = load_model_config(str(config))
    log = """server_args={'tp_size': 2, 'kv_cache_dtype': 'auto'}
[TP0] Mamba Cache is allocated. max_mamba_cache_size: 740, conv_state size: 0.92GB, ssm_state size: 26.05GB
[TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 2621190, K size: 15.00 GB, V size: 15.00 GB
[TP1] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 2621190, K size: 7.50 GB, V size: 7.50 GB
"""
    parsed = parse_log(log)
    bd = decompose_memory(parsed, 140, [], 0)
    report = json.loads(generate_json_report(parsed, bd, [], mc, [], "h200", 140))
    assert report["memory_breakdown"]["kv_pool_gib"] == 56.97
    assert report["kv_pool"] == {
        "attention_kv_gib": 30.0, "recurrent_state_gib": 26.97,
        "storage_dtypes": ["bfloat16"],
        "theoretical_attention_bytes_per_token": 12288,
    }
    assert report["model_config"]["full_attention_layers"] == 12
    text = generate_report(parsed, bd, [], mc, [], "h200", 140)
    assert "Full-attention KV layers: 12 of 48" in text
    assert "Theoretical per-token attention KV: 12288 bytes per rank" in text

    assert hybrid_kv_payload(parsed, mc, 1) == 6144
    assert hybrid_kv_payload(parsed, mc, 2) is None  # Only requested dtype "auto" is known.
    parsed.server_args = parse_server_args(
        "server_args=ServerArgs(attn_dp_size=1, dp_size=4, tp_size=4, enable_dp_attention=True)"
    )
    assert parsed.server_args.dp_size == 4 and hybrid_kv_payload(parsed, mc, 0) == 12288
    parsed.server_args.attn_dp_size = None
    assert hybrid_kv_payload(parsed, mc, 0) == 24576
    parsed.server_args.pp_size = 2
    assert hybrid_kv_payload(parsed, mc, 0) is None


def test_gdn_ring_buffers_stay_with_recurrent_state_on_their_own_rank():
    log = """[TP0] Mamba Cache is allocated. max_mamba_cache_size: 256, conv_state size: 0.25GB, ssm_state size: 2.00GB
[TP0] GDN ReplaySSM ring buffers allocated (record_len=4, fold=2, slots=32, request_ring=True): d=0.010GB, k=0.020GB, g=0.030GB rawv=0.040GB, rawk=0.050GB, beta=0.060GB
[TP1] Lossless GDN tuple cache is on: (u, k, g) ring 0.125GB for 17 spec slots x 3 draft tokens.
[TP0] Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 512, KV size: 1.00 GB, avail mem=9.00 GB
"""
    parsed = parse_log(log)
    a = decompose_memory(parsed, 10, [], 0)
    b = decompose_memory(parsed, 10, [], 1)
    assert (a.attention_kv_gib, a.recurrent_state_gib, a.kv_pool_gib) == (1.0, 2.46, 3.46)
    assert a.logged_pool_lower_bound_gib is None and a.gdn_ring_gib == .21
    assert (b.recurrent_state_gib, b.logged_pool_lower_bound_gib, b.gdn_ring_gib) == (None, .125, .125)
    assert b.kv_pool_gib == .125 and b.partial_pool_basis == "logged_allocation_lower_bound"


def test_partial_gdn_pool_evidence_preserves_sizing_budget_and_labels_physical_lower_bound():
    from capacity_analyzer import generate_json_report, generate_report

    sizing = "[TP0] Memory profiling: available_gpu_memory=57.01 GB, total_gpu_memory=93.58 GB, mem_fraction_static=0.60, rest_memory=19.58 GB"
    ring = "[TP0] Lossless GDN tuple cache is on: (u, k, g) ring 0.125GB for 17 spec slots x 3 draft tokens."
    attention = "[TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 128, K size: 2.00 GB, V size: 2.00 GB"
    mamba = "[TP0] Mamba Cache is allocated. max_mamba_cache_size: 8, conv_state size: 0.25GB, ssm_state size: 2.00GB"
    for prefix, allocations, reported, lower_bound, basis in [
        (sizing, [], 19.58, .125, "sizing_budget"),
        (sizing, [attention], 19.58, 4.125, "sizing_budget"),
        (sizing, [mamba], 19.58, 2.375, "sizing_budget"),
        ("", [attention], 4.125, 4.125, "logged_allocation_lower_bound"),
        (sizing.replace("19.58", "3.00"), [attention], 4.125, 4.125, "logged_allocation_lower_bound"),
    ]:
        parsed = parse_log("\n".join([prefix, ring, *allocations]))
        bd = decompose_memory(parsed, 140, [], 0)
        report = json.loads(generate_json_report(parsed, bd, [], None, [], "h200", 140))
        assert report["memory_breakdown"]["kv_pool_gib"] == round(reported, 2)
        details = report["kv_pool"]
        assert details["reported_size_basis"] == basis
        assert details["logged_allocation_lower_bound_gib"] == lower_bound
        assert details["gdn_ring_gib"] == .125
        assert ("recurrent_state_gib" in details) == (mamba in allocations)
        assert ("attention_kv_gib" in details) == (attention in allocations)
        assert f"Logged pool allocation lower bound: {lower_bound:.3f} GiB" in generate_report(
            parsed, bd, [], None, [], "h200", 140
        )


def test_cold_requests_occupy_integral_kv_pages(tmp_path):
    import subprocess

    text = (
        "[test] server_args={'page_size': 16}\n"
        "[test] backend changing page_size from 16 to 64.\n"
        "[test] max_total_num_tokens=257, chunked_prefill_size=128, max_prefill_tokens=256, "
        "max_running_requests=8, context_len=128, available_gpu_mem=1.25 GB\n"
    )
    log = tmp_path / "serving.log"
    log.write_text(text)
    cmd = [sys.executable, str(SCRIPT_DIR / "capacity_analyzer.py"), "--log-file", str(log),
           "--request-tokens", "64,65,129", "--gpu", "b300"]
    rows = json.loads(subprocess.check_output([*cmd, "--format", "json"]))["concurrency"]
    assert [row["max_concurrent"] for row in rows] == [4, 2, 0]
    assert [r["binding_constraint"] for r in rows] == ["kv_limit", "kv_limit", "context_length"]
    assert [r["padding_slots"] for r in rows] == [0, 126, 0]
    assert [r["unallocated_slots"] for r in rows] == [1, 1, 257]
    assert "padding=126, unallocated=1" in subprocess.check_output(cmd, text=True)
    for lengths in ("0", "-3", "5,x", "42,"):
        bad = subprocess.run([*cmd, "--request-tokens", lengths], capture_output=True, text=True)
        assert bad.returncode == 2 and "positive integers" in bad.stderr
    assert rows[1]["allocated_kv_tokens_per_request"] == 128
    assert rows[1]["kv_token_limit"] == 2
    assert rows[2]["reason"] == "exceeds_context_length"
    assert "occupies 128 KV slots" in subprocess.check_output(cmd, text=True)


def test_vllm_worker_capacity_isolated_and_engine_report_kept():
    import pytest
    text = (
        "(APIServer pid=9) vllm non-default args: {'max_num_seqs': 12}\n"
        "(Worker_DP0_TP0 pid=1) Model loading took 14.0 GiB memory and 2 seconds\n"
        "(Worker_DP0_TP1 pid=2) Model loading took 11.0 GiB memory and 2 seconds\n"
        "(EngineCore pid=5) GPU KV cache size: 1,024 tokens\n"
        "(EngineCore pid=5) Maximum concurrency for 128 tokens per request: 8.00x\n"
    )
    assert parse_log(text).vllm.model_loading_gib == 14
    rank1 = parse_log(text, target_rank=1)
    assert rank1.vllm.model_loading_gib == 11
    assert rank1.final_info.max_total_num_tokens == 1024
    assert rank1.final_info.max_running_requests == 12
    with pytest.raises(ValueError, match="Recorded worker prefixes"):
        parse_log(text, target_rank=2)
    text += "(Worker_DP1_TP1 pid=3) Model loading took 9.0 GiB memory and 1 seconds"
    with pytest.raises(ValueError, match="--vllm-worker"):
        parse_log(text, target_rank=1)
    assert parse_log(text, vllm_worker="Worker_DP1_TP1").vllm.model_loading_gib == 9


def test_pipeline_workers_do_not_share_allocations_or_another_stages_capacity():
    import pytest

    log = "server_args={'pp_size': 2, 'tp_size': 2}\n"
    for pp, tp, weight in [(0, 0, 8.0), (1, 0, 12.0), (1, 1, 11.0)]:
        log += f"[2026-12-08 10:30:00 PP{pp} TP{tp} PID32] Load weight end. mem usage={weight} GB\n"
    log += "Load weight end. mem usage=9.00 GB\n"
    for pp, tokens in [(1, 384), (0, 256)]:
        log += (f"[PP{pp} TP0] max_total_num_tokens={tokens}, chunked_prefill_size=128, "
                "max_prefill_tokens=256, max_running_requests=8, context_len=128, available_gpu_mem=1.25 GB\n")
    with pytest.raises(ValueError, match="PP0 TP0, PP1 TP0"):
        parse_log(log)
    selected = parse_log(log, sglang_worker="PP1 TP0")
    assert selected.weight_allocations == {0: 12}
    assert selected.final_info.max_total_num_tokens == 384
    tp1 = parse_log(log, target_rank=1)
    assert tp1.sglang_worker == "PP1 TP1"
    assert tp1.weight_allocations == {1: 11}
    assert tp1.final_info.max_total_num_tokens == 384
    with pytest.raises(ValueError, match="Recorded prefixes"):
        parse_log(log, sglang_worker="PP2 TP0")


def test_missing_tp_rank_in_multi_replica_log_rejects_other_workers_capacity():
    import pytest

    info = ("chunked_prefill_size=1024, max_prefill_tokens=8192, "
            "max_running_requests=16, context_len=8192, available_gpu_mem=40.0 GB")
    log = f"[DP0 TP0] max_total_num_tokens=1000, {info}\n[DP1 TP0] max_total_num_tokens=2000, {info}"
    with pytest.raises(ValueError, match="DP0 TP0, DP1 TP0"):
        parse_log(log, target_rank=7)
    assert parse_log(log, sglang_worker="DP0 TP0").final_info.max_total_num_tokens == 1000
    assert parse_log(log, sglang_worker="DP1 TP0").final_info.max_total_num_tokens == 2000

def test_qwen4_sparse_backbone_keeps_logged_capacity_and_distinct_pool_dtypes(tmp_path):
    from capacity_analyzer import generate_json_report, generate_report, load_model_config

    cfg = {"model_type": "qwen4_moe_text", "num_hidden_layers": 40, "num_attention_heads": 16,
           "num_key_value_heads": 2, "head_dim": 256, "full_attention_interval": 4,
           "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10,
           "indexer_n_heads": 4, "indexer_budget": 2048, "indexer_compress_ratio": 4}
    path = tmp_path / "config.json"

    def load():
        path.write_text(json.dumps({"model_type": "qwen4_moe", "text_config": cfg}))
        return load_model_config(str(path))

    mc = load()
    parsed = parse_log("""server_args={'tp_size': 1, 'kv_cache_dtype': 'fp4_e4m3_block16'}
[PID3016] Mamba Cache is allocated. max_mamba_cache_size: 3102, conv_state size: 4.26GB, ssm_state size: 90.91GB
[PID3016] KV Cache is allocated. dtype: torch.float4_e2m1fn_x2, #tokens: 18676160, K size: 50.09 GB, V size: 50.09 GB
[PID3016] QSA compressed indexer cache dtype: torch.float8_e4m3fn (pending ring torch.bfloat16)
[PID3016] max_total_num_tokens=18676160, chunked_prefill_size=512, max_prefill_tokens=16384, max_running_requests=4, context_len=4096, available_gpu_mem=26.56 GB""")
    bd = decompose_memory(parsed, 268, [], 0)
    j = json.loads(generate_json_report(parsed, bd, [], mc, [], "b300", 268))
    assert (j["model_config"]["attention_type"], j["model_config"]["qsa_layers"], j["model_config"]["gdn_layers"]) == ("hybrid_gdn_qsa", 10, 30)
    assert (j["max_total_num_tokens"], j["max_running_requests"], j["context_len"]) == (18676160, 4, 4096)
    assert j["kv_pool"]["qsa_indexer_dtype"] == "float8_e4m3fn"
    assert j["kv_pool"]["qsa_pending_ring_dtype"] == "bfloat16"
    assert j["kv_pool"]["logged_allocation_lower_bound_gib"] == 195.35
    assert calc_kv_bytes_per_token(mc, 1, 2) == 0
    text = generate_report(parsed, bd, [], mc, [], "b300", 268)
    assert "30 GDN layers, 10 QSA layers" in text and "Theoretical per-token KV:" not in text

    # Explicit scheduler aliases can differ from the periodic default.
    cfg["layer_types"][:2] = ["qwen_sparse_attention", "indexed_attention"]
    assert load().full_attention_layers == 12
    cfg["layer_types"].pop()
    assert load().full_attention_layers is None
    del cfg["layer_types"]
    assert load().full_attention_layers == 10
    cfg["model_type"] = "llama"
    plain = load()
    assert plain.attention_type == "gqa"
    assert calc_kv_bytes_per_token(plain, 1, 2) == 81920


def test_scheduler_cap_and_unknown_request_limit():
    for cap, label, remaining in [(2, "request_limit", 129), (4, "kv_and_request_limit", 1),
                                  (None, "kv_upper_bound", 1)]:
        fi = FinalInfo(max_total_num_tokens=257, max_running_requests=cap)
        short, long = estimate_concurrency(fi, 1, 0, "auto", [64, 65], page_size=64)
        assert short.binding_constraint == label
        assert short.unallocated_slots == remaining
        for row in [short, long]:
            assert row.request_tokens * row.max_concurrent + row.padding_slots + row.unallocated_slots == 257


def test_sglang_latest_startup_keeps_only_latest_configuration_and_allocations():
    log = """[2026-12-21 06:45:00] server_args={'tp_size': 1, 'model_path': 'old'}
[2026-12-21 06:45:44 PID284] Load weight begin. avail mem=82.41 GB
[2026-12-21 06:45:53 PID284] Load weight end. mem usage=51.05 GB.
[2026-12-21 06:45:55 PID284] KV Cache is allocated. K size: 3.39 GB, V size: 3.39 GB
[2026-12-22 03:00:00] server_args={'tp_size': 1, 'model_path': 'new'}
[2026-12-22 03:00:40 PID2794] Load weight begin. avail mem=80.00 GB
[2026-12-22 03:00:50 PID2794] Load weight end. mem usage=40.00 GB.
[2026-12-22 03:00:51 PID2794] KV Cache is allocated. K size: 2.00 GB, V size: 2.00 GB
"""
    parsed = parse_log(log)
    bd = decompose_memory(parsed, 83)
    assert parsed.server_args.model_path == "new"
    assert bd.model_weights_gib == 40
    assert bd.kv_pool_gib == 4
    assert bd.framework_overhead_gib == 3


def test_sglang_ambiguous_pid_restart_requires_log_trimming():
    log = """[2026-12-21 PID284] Load weight begin. avail mem=82.41 GB
[2026-12-21 PID284] Load weight end. mem usage=51.05 GB.
[2026-12-22 PID2794] Load weight begin. avail mem=82.41 GB
[2026-12-22 PID2794] Load weight end. mem usage=51.05 GB.
"""
    try:
        parse_log(log)
    except ValueError as exc:
        assert "startup" in str(exc).lower()
    else:
        raise AssertionError("ambiguous startup boundaries must not be merged")


def test_sglang_incomplete_latest_startup_reports_missing_values():
    from capacity_analyzer import generate_json_report, generate_report

    log = """[2026-12-21] server_args={'tp_size': 1}
[2026-12-21 PID284] Load weight end. mem usage=51.05 GB.
[2026-12-21 PID284] KV Cache is allocated. KV size: 6.78 GB
[2026-12-22] server_args={'tp_size': 1}
[2026-12-22 PID2794] Load weight end. mem usage=40.00 GB.
"""
    parsed = parse_log(log)
    bd = decompose_memory(parsed, 83)
    report = json.loads(generate_json_report(parsed, bd, [], None, [], "unknown", 83))
    assert report["memory_breakdown"]["model_weights_gib"] == 40
    assert report["memory_breakdown"]["kv_pool_gib"] is None
    assert report["memory_breakdown"]["cuda_graph_gib"] is None
    assert "N/A" in generate_report(parsed, bd, [], None, [], "unknown", 83)


def test_sglang_inconsistent_smi_reports_unknown_other_and_real_difference():
    from capacity_analyzer import NvidiaSmiEntry, generate_json_report, generate_report

    parsed = parse_log("""server_args={'tp_size': 1}
[PID1] Load weight end. mem usage=70.00 GB.
[PID1] KV Cache is allocated. KV size: 10.00 GB
""")
    smi = [NvidiaSmiEntry(index=0, memory_used_mib=60 * 1024, memory_free_mib=20 * 1024)]
    bd = decompose_memory(parsed, 80, smi)
    report = json.loads(generate_json_report(parsed, bd, smi, None, [], "unknown", 80))
    assert report["memory_breakdown"]["other_gib"] is None
    assert report["warnings"]
    text = generate_report(parsed, bd, smi, None, [], "unknown", 80)
    assert "WARNING" in text
    assert "60.00 - 80.00" in text


def test_sglang_parallel_workers_share_latest_startup_and_keep_same_process_loads():
    log = """[2026-12-21] server_args={'pp_size': 2, 'tp_size': 2, 'model_path': 'old'}
[time PP0 TP0 PID1] Load weight end. mem usage=99.00 GB.
[time PP0 TP0 PID1] max_total_num_tokens=99, chunked_prefill_size=128, max_prefill_tokens=256, max_running_requests=8, context_len=128, available_gpu_mem=1.25 GB
[2026-12-22] server_args={'pp_size': 2, 'tp_size': 2, 'model_path': 'new'}
[time PP1 TP0 PID2] Load weight begin. avail mem=80 GB
[time PP1 TP0 PID2] max_total_num_tokens=384, chunked_prefill_size=128, max_prefill_tokens=256, max_running_requests=8, context_len=128, available_gpu_mem=1.25 GB
[time PP1 TP1 PID3] Load weight begin. avail mem=80 GB
[time PP1 TP1 PID3] Load weight end. mem usage=10.00 GB.
[time PP1 TP1 PID3] Load weight begin. avail mem=70 GB
[time PP1 TP1 PID3] Load weight end. mem usage=2.00 GB.
"""
    parsed = parse_log(log, sglang_worker="PP1 TP1")
    assert parsed.server_args.model_path == "new"
    assert parsed.weight_allocations == {1: 12}
    assert parsed.final_info.max_total_num_tokens == 384
    try:
        parse_log(log, sglang_worker="PP0 TP0")
    except ValueError as exc:
        assert "PP1 TP1" in str(exc)
    else:
        raise AssertionError("an absent latest worker must not use a previous startup")


def test_sglang_missing_startup_marker_reports_uncertain_boundary():
    from capacity_analyzer import generate_json_report

    parsed = parse_log("[time PID1] Load weight begin. avail mem=80 GB\n")
    bd = decompose_memory(parsed, 80)
    report = json.loads(generate_json_report(parsed, bd, [], None, [], "unknown", 80))
    assert any("boundary could not be verified" in warning for warning in report["warnings"])


def test_sglang_weight_end_only_log_detects_ambiguous_processes():
    log = """[time PID1] Load weight end. mem usage=51.05 GB.
[time PID2] Load weight end. mem usage=51.05 GB.
"""
    try:
        parse_log(log)
    except ValueError as exc:
        assert "startup" in str(exc).lower()
    else:
        raise AssertionError("weight-only logs with different PIDs are ambiguous")


def test_sglang_weight_end_only_log_reports_unknown_startup_boundary():
    from capacity_analyzer import generate_json_report

    parsed = parse_log("[time PID1] Load weight end. mem usage=51.05 GB.\n")
    bd = decompose_memory(parsed, 80)
    report = json.loads(generate_json_report(parsed, bd, [], None, [], "unknown", 80))
    assert report["framework"] == "sglang"
    assert report["memory_breakdown"]["model_weights_gib"] == 51.05
    assert any("boundary could not be verified" in warning for warning in report["warnings"])


def test_sglang_four_startups_match_latest_extracted_startup():
    starts = []
    for pid in (284, 1278, 2041, 2794):
        starts.append(
            f"[time] server_args={{'tp_size': 1}}\n"
            f"[time PID{pid}] Load weight begin. avail mem=82.41 GB\n"
            f"[time PID{pid}] Load weight end. mem usage=51.05 GB.\n"
            f"[time PID{pid}] KV Cache is allocated. K size: 3.39 GB, V size: 3.39 GB\n"
            f"[time PID{pid}] Capture cuda graph end. Time elapsed: 1 s. "
            "mem usage=2.38 GB. avail mem=10 GB.\n"
        )
    combined = decompose_memory(parse_log("".join(starts)), 83)
    latest = decompose_memory(parse_log(starts[-1]), 83)
    assert combined.model_weights_gib == latest.model_weights_gib == 51.05
    assert combined.kv_pool_gib == latest.kv_pool_gib == 6.78
    assert combined.cuda_graph_gib == latest.cuda_graph_gib == 2.38


def test_sglang_recurrent_cache_only_rejects_multiple_processes():
    log = """sglang
[time PID1] Mamba Cache is allocated. conv_state size: 2GB, ssm_state size: 3GB
[time PID2] Mamba Cache is allocated. conv_state size: 2GB, ssm_state size: 3GB
"""
    try:
        parse_log(log)
    except ValueError as exc:
        assert "startup" in str(exc).lower()
    else:
        raise AssertionError("recurrent cache records from different PIDs are ambiguous")
