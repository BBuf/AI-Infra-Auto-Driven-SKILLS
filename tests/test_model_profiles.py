"""Tests for model_profiles module and profile-aware analysis functions."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPT_DIR = (
    Path(__file__).resolve().parents[1] / "skills" / "llm-pipeline-analysis" / "scripts"
)
SIM_SCRIPT_DIR = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "model-compute-simulation"
    / "scripts"
)
CONFIG_INDEX = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "model-compute-simulation"
    / "references"
    / "model-config-index.json"
)
GPU_SPECS = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "model-compute-simulation"
    / "references"
    / "gpu-specs.json"
)


def _load_module(name, script_path):
    sys.path.insert(0, str(script_path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, script_path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # register so dataclass annotations resolve
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(script_path.parent))


def load_profiles():
    return _load_module("model_profiles", SCRIPT_DIR / "model_profiles.py")


def load_timeline():
    return _load_module(
        "layer_timeline_analyzer", SCRIPT_DIR / "layer_timeline_analyzer.py"
    )


def load_breakdown():
    return _load_module(
        "layer_kernel_breakdown", SCRIPT_DIR / "layer_kernel_breakdown.py"
    )


def load_simulator():
    return _load_module(
        "model_compute_simulator", SIM_SCRIPT_DIR / "model_compute_simulator.py"
    )


def load_compute_extractor():
    return _load_module(
        "extract_compute_flow_from_trace",
        SIM_SCRIPT_DIR / "extract_compute_flow_from_trace.py",
    )


# ---------------------------------------------------------------------------
# Test: ModelProfile data structure and built-in profiles
# ---------------------------------------------------------------------------


class TestModelProfile(unittest.TestCase):
    def setUp(self):
        self.mod = load_profiles()

    def test_unknown_profile_raises(self):
        with self.assertRaises(ValueError):
            self.mod.get_profile("nonexistent")

# ---------------------------------------------------------------------------
# Test: Profile inference
# ---------------------------------------------------------------------------


class TestInferProfile(unittest.TestCase):
    def setUp(self):
        self.mod = load_profiles()

    def test_compress_ratios_infers_dsv4(self):
        config = {"compress_ratios": [0, 0, 4, 128]}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv4_csa_hca")

    def test_kv_lora_rank_infers_dsv3(self):
        config = {"kv_lora_rank": 512}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv3_mla")

    def test_empty_config_infers_generic(self):
        config = {}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "generic")

    def test_normalize_compress_ratios_matches_hidden_layers(self):
        config = {"num_hidden_layers": 4, "compress_ratios": [0, 0, 4, 128]}
        self.assertEqual(self.mod.normalize_compress_ratios(config), [0, 0, 4, 128])

    def test_normalize_compress_ratios_allows_nextn_trailing_ratio(self):
        config = {
            "num_hidden_layers": 4,
            "num_nextn_predict_layers": 1,
            "compress_ratios": [0, 0, 4, 128, 0],
        }
        self.assertEqual(self.mod.normalize_compress_ratios(config), [0, 0, 4, 128])

    def test_normalize_compress_ratios_rejects_unexplained_mismatch(self):
        config = {"num_hidden_layers": 4, "compress_ratios": [0, 0, 4]}
        with self.assertRaises(ValueError):
            self.mod.normalize_compress_ratios(config)

    def test_compress_ratios_takes_priority_over_kv_lora_rank(self):
        config = {"compress_ratios": [0, 4], "kv_lora_rank": 512}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv4_csa_hca")

    def test_empty_compress_ratios_falls_through(self):
        config = {"compress_ratios": [], "kv_lora_rank": 512}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv3_mla")

    def test_zero_kv_lora_rank_falls_through(self):
        config = {"kv_lora_rank": 0}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "generic")


# ---------------------------------------------------------------------------
# Test: Kernel classification with profiles
# ---------------------------------------------------------------------------


class TestClassifyKernel(unittest.TestCase):
    def setUp(self):
        self.mod = load_profiles()
        self.dsv4 = self.mod.get_profile("dsv4_csa_hca")
        self.dsv3 = self.mod.get_profile("dsv3_mla")
        self.generic = self.mod.get_profile("generic")

    def test_dsv4_classifies_mla(self):
        for label_i, key_i, rule in self.dsv4.category_rules:
            if rule("flash_fwd_splitkv_mla_kernel"):
                self.assertEqual(key_i, "mla")
                return
        self.fail("MLA kernel not classified by dsv4 profile")

    def test_dsv4_classifies_mhc(self):
        for label, key, rule in self.dsv4.category_rules:
            if rule("mhc_post_tilelang_kernel"):
                self.assertEqual(key, "mhc_post")
                return
        self.fail("MHC kernel not classified by dsv4 profile")

    def test_generic_does_not_classify_mhc(self):
        for label, key, rule in self.generic.category_rules:
            if rule("mhc_post_tilelang_kernel"):
                self.fail("generic profile should not classify MHC kernels")
        # Should fall to "other"
        self.assertTrue(True)

    def test_generic_classifies_allreduce(self):
        for label, key, rule in self.generic.category_rules:
            if rule("ncclAllReduce_bf16_RING_LL"):
                self.assertEqual(key, "allreduce")
                return
        self.fail("AllReduce kernel not classified by generic profile")

    def test_generic_classifies_rmsnorm(self):
        for label, key, rule in self.generic.category_rules:
            if rule("RMSNormKernel"):
                self.assertEqual(key, "rmsnorm")
                return
        self.fail("RMSNorm kernel not classified by generic profile")

    def test_dsv3_classifies_mla(self):
        for label, key, rule in self.dsv3.category_rules:
            if rule("flash_fwd_splitkv_mla_kernel"):
                self.assertEqual(key, "mla")
                return
        self.fail("MLA kernel not classified by dsv3 profile")


# ---------------------------------------------------------------------------
# Test: detect_num_layers with configurable blocks_per_layer
# ---------------------------------------------------------------------------


class TestDetectNumLayers(unittest.TestCase):
    def setUp(self):
        self.mod = load_timeline()

    def _make_gpu_kernels(self, n_blocks, block_dur=1000):
        """Create fake GPU kernel events with anchor kernels at given indices."""
        kernels = []
        for i in range(n_blocks * 3):  # some filler between anchors
            kernels.append(
                {"name": f"kernel_{i}", "dur": block_dur, "ts": i * block_dur}
            )
        return kernels

    def test_returns_default_when_too_few_blocks(self):
        gpu = [{"name": "k", "dur": 100, "ts": 0}] * 10
        indices = list(range(3))
        result = self.mod.detect_num_layers(
            indices, gpu, blocks_per_layer=2, default_num_layers=43
        )
        self.assertEqual(result, 43)

    def test_default_num_layers_is_configurable(self):
        gpu = [{"name": "k", "dur": 100, "ts": 0}] * 10
        indices = list(range(3))
        result = self.mod.detect_num_layers(
            indices, gpu, blocks_per_layer=1, default_num_layers=7
        )
        self.assertEqual(result, 7)


class TestTimelineSelection(unittest.TestCase):
    def setUp(self):
        self.timeline = load_timeline()
        self.profiles = load_profiles()
        self.breakdown = load_breakdown()

    def test_final_layer_label_wins_over_hash_suffix(self):
        self.assertEqual(
            self.timeline.layer_type_label(3, [0, 0, 128, 128], 4, 2),
            ("FINAL+HCA_C128", 128),
        )
        self.assertEqual(
            self.breakdown._layer_type_label(128, 3, 4, 2),
            "FINAL+HCA_C128",
        )

    def test_select_steady_state_pass_uses_relative_stability(self):
        self.assertEqual(
            self.timeline.select_steady_state_pass([1000.0, 5100.0, 5050.0, 5075.0]),
            1,
        )
        self.assertIsNone(
            self.timeline.select_steady_state_pass([1000.0, 2000.0, 4000.0, 8000.0])
        )

    def test_select_steady_state_pass_rejects_invalid_window(self):
        with self.assertRaises(ValueError):
            self.timeline.select_steady_state_pass([1.0, 1.0], stable_pairs=0)

    def test_generic_rejects_bare_rmsnorm_and_counts_residual_boundaries(self):
        profile = self.profiles.get_profile("generic")
        with self.assertRaises(ValueError):
            self.timeline.find_anchor_kernel([{"name": "rms_norm_kernel"}] * 8, profile)
        anchor = self.timeline.find_anchor_kernel([{"name": "fused_add_rms_norm_kernel"}] * 8, profile)
        self.assertEqual(anchor, "fused_add_rms_norm")
        self.assertEqual(self.profiles.configure_anchor_profile(profile, anchor).blocks_per_layer, 2)

    def test_moe_topk_accepts_num_experts_per_token_alias(self):
        fields = self.breakdown.model_architecture_fields(
            {
                "moe": True,
                "num_experts": 128,
                "num_experts_per_token": 8,
            }
        )
        self.assertEqual(fields["top_k"], 8)


# ---------------------------------------------------------------------------
# Test: get_layer_kernels with configurable blocks_per_layer
# ---------------------------------------------------------------------------


class TestGetLayerKernels(unittest.TestCase):
    def setUp(self):
        self.mod = load_breakdown()
        self.profiles = load_profiles()

    def test_dsv4_two_blocks_per_layer(self):
        profile = self.profiles.get_profile("dsv4_csa_hca")
        # 2 layers, 2 blocks/layer = 4 anchor blocks, plus one more as boundary
        # Create 5 anchor positions (4 blocks + 1 end boundary)
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        anchor_indices = [0, 5, 10, 15, 20]
        # This should not crash
        kernels = self.mod.get_layer_kernels(gpu, anchor_indices, 0, 0, 2, profile)
        self.assertTrue(len(kernels) > 0)
        self.assertEqual([k["idx"] for k in kernels], list(range(10)))
        # Should have both "attn" and "ffn" halves
        halves = set(k["half"] for k in kernels)
        self.assertIn("attn", halves)
        self.assertIn("ffn", halves)

    def test_generic_one_block_per_layer(self):
        profile = self.profiles.get_profile("generic")
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        anchor_indices = [0, 10, 20]
        kernels = self.mod.get_layer_kernels(gpu, anchor_indices, 0, 0, 2, profile)
        self.assertEqual([k["idx"] for k in kernels], list(range(10)))
        # Should have only "full" halves
        halves = set(k["half"] for k in kernels)
        self.assertEqual(halves, {"full"})


class TestHotKernelOutput(unittest.TestCase):
    def setUp(self):
        self.mod = load_breakdown()
        self.profiles = load_profiles()
        self.profile = self.profiles.get_profile("generic")

    def _kernels(self):
        return [
            {"idx": 0, "half": "full", "name": "short", "ts": 0, "dur": 10},
            {"idx": 1, "half": "full", "name": "hot_a", "ts": 10, "dur": 50},
            {"idx": 2, "half": "full", "name": "hot_b", "ts": 20, "dur": 50},
            {"idx": 3, "half": "full", "name": "tiny", "ts": 30, "dur": 5},
        ]

    def test_hot_kernel_order_sorts_by_duration_then_trace_order(self):
        ordered = self.mod.hot_kernel_order(self._kernels())
        self.assertEqual(
            [k["name"] for k in ordered], ["hot_a", "hot_b", "short", "tiny"]
        )

    def test_json_kernel_list_is_hotness_sorted_without_changing_wall_time(self):
        payload = json.loads(
            self.mod.format_json_output(
                self._kernels(),
                layer_id=0,
                fwd_pass=0,
                compress_ratios=[],
                num_layers=1,
                profile=self.profile,
            )
        )

        self.assertEqual(
            [k["name"] for k in payload["kernels"]],
            ["hot_a", "hot_b", "short", "tiny"],
        )
        self.assertEqual([k["ts"] for k in payload["kernels"]], [10, 20, 0, 30])
        self.assertEqual(payload["metadata"]["wall_us"], 70)
        self.assertEqual(payload["metadata"]["total_dur_us"], 115)

    def test_json_comparison_is_one_machine_readable_document(self):
        comparison = [
            {
                "idx": 4,
                "half": "full",
                "name": "comparison_only",
                "ts": 50,
                "dur": 5,
            }
        ]
        payload = json.loads(
            self.mod.format_json_comparison(
                self._kernels(),
                0,
                comparison,
                1,
                2,
                [0, 4],
                2,
                self.profile,
            )
        )
        self.assertEqual(payload["primary"]["metadata"]["layer_id"], 0)
        self.assertEqual(payload["comparison"]["metadata"]["layer_id"], 1)
        self.assertEqual(
            payload["kernel_diff"]["only_comparison"],
            ["comparison_only"],
        )
        self.assertEqual(payload["kernel_diff"]["common_count"], 0)


# ---------------------------------------------------------------------------
# Test: layer timeline classification and half-open boundaries
# ---------------------------------------------------------------------------


class TestLayerTimelineInfo(unittest.TestCase):
    def setUp(self):
        self.mod = load_timeline()
        self.profiles = load_profiles()
        self.profile = self.profiles.get_profile("dsv4_csa_hca")

    def test_get_layer_info_uses_machine_keys_and_half_open_blocks(self):
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        gpu[1]["name"] = "flash_fwd_splitkv_mla_kernel"
        gpu[2]["name"] = "mhc_post_tilelang_kernel"
        gpu[9]["name"] = "ncclAllReduce_bf16_RING_LL"
        gpu[10]["name"] = "ncclAllReduce_bf16_RING_LL"
        anchor_indices = [0, 5, 10, 15, 20]

        info = self.mod.get_layer_info(gpu, anchor_indices, 0, 0, 2, self.profile)

        self.assertEqual(info["kernels"], 10)
        self.assertEqual(info["total"], 100)
        self.assertEqual(info["mla"], 10)
        self.assertEqual(info["mhc_post"], 10)
        self.assertEqual(self.mod.prefix_total(info, "mhc"), 10)
        self.assertEqual(info["ar_count"], 1)
        self.assertEqual(info["allreduce"], 10)

    def test_print_layer_detail_smoke(self):
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        gpu[1]["name"] = "flash_fwd_splitkv_mla_kernel"
        anchor_indices = [0, 5, 10, 15, 20]

        out = io.StringIO()
        with redirect_stdout(out):
            self.mod.print_layer_detail(
                gpu,
                anchor_indices,
                0,
                2,
                [0, 4],
                0,
                0,
                self.profile,
            )

        output = out.getvalue()
        self.assertIn("Forward Pass #0", output)
        self.assertIn("FIRST", output)


# ---------------------------------------------------------------------------
# Test: model config consistency for compress_ratios
# ---------------------------------------------------------------------------


class TestModelConfigIndex(unittest.TestCase):
    def test_new_public_model_configs_have_simulator_dimensions(self):
        configs = json.loads(CONFIG_INDEX.read_text())
        required = {
            "num_hidden_layers",
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "attention_type",
            "moe",
            "num_experts",
            "num_experts_per_tok",
            "routed_expert_intermediate_size",
        }

        for key in ["minimax-m3", "qwen3.6-35b-a3b"]:
            with self.subTest(model=key):
                self.assertIn(key, configs)
                self.assertFalse(required - configs[key].keys())

    def test_minimax_m3_dense_prefix_and_qwen36_hybrid_layers_build(self):
        sim = load_simulator()
        configs = json.loads(CONFIG_INDEX.read_text())

        minimax = configs["minimax-m3"]
        dense_ops = sim.build_layer_ops(minimax, 1, 128, 8, 8, layer_idx=0)
        moe_ops = sim.build_layer_ops(minimax, 1, 128, 8, 8, layer_idx=3)
        self.assertIn("ffn_swiglu", {op.name for op in dense_ops})
        self.assertNotIn("sparse_index_qk_proj", {op.name for op in dense_ops})
        self.assertNotIn("routed_experts_swiglu", {op.name for op in dense_ops})
        self.assertIn("sparse_index_qk_proj", {op.name for op in moe_ops})
        self.assertIn("routed_experts_swiglu", {op.name for op in moe_ops})

        qwen36 = configs["qwen3.6-35b-a3b"]
        linear_ops = sim.build_layer_ops(qwen36, 1, 128, 1, 1, layer_idx=0)
        full_ops = sim.build_layer_ops(qwen36, 1, 128, 1, 1, layer_idx=3)
        self.assertIn("gated_delta_attention", {op.name for op in linear_ops})
        self.assertNotIn("attn_score", {op.name for op in linear_ops})
        self.assertIn("attn_score", {op.name for op in full_ops})
        self.assertEqual(
            next(op for op in linear_ops if op.name == "linear_in_proj_qkvz").shape_out,
            "[1×128×12288]",
        )

    def test_new_model_aliases_resolve_checkpoint_names(self):
        sim = load_simulator()
        configs = json.loads(CONFIG_INDEX.read_text())

        self.assertEqual(
            sim.resolve_model("MiniMaxAI/MiniMax-M3-MXFP8", configs)["display_name"],
            "MiniMax-M3",
        )
        self.assertEqual(
            sim.resolve_model("Qwen/Qwen3.6-35B-A3B-FP8", configs)["display_name"],
            "Qwen3.6-35B-A3B",
        )
        self.assertEqual(
            sim.resolve_model("Qwen/Qwen3.8-27B", configs)["display_name"],
            "Qwen3.8-27B",
        )

    def test_compress_ratios_lengths_are_explained(self):
        configs = json.loads(CONFIG_INDEX.read_text())
        for key, cfg in configs.items():
            ratios = cfg.get("compress_ratios")
            if not ratios:
                continue
            n_layers = cfg["num_hidden_layers"]
            nextn_layers = cfg.get("num_nextn_predict_layers", 0)
            allowed_lengths = {n_layers}
            if nextn_layers:
                allowed_lengths.add(n_layers + nextn_layers)
            self.assertIn(
                len(ratios),
                allowed_lengths,
                f"{key}: compress_ratios length is not explained by hidden/nextn layers",
            )

    def test_simulator_normalizes_nextn_trailing_ratio(self):
        sim = load_simulator()
        cfg = {
            "num_hidden_layers": 4,
            "num_nextn_predict_layers": 1,
            "compress_ratios": [0, 0, 4, 128, 0],
        }
        self.assertEqual(sim.normalize_compress_ratios(cfg), [0, 0, 4, 128])

    def test_gpu_specs_include_local_accelerators(self):
        specs = json.loads(GPU_SPECS.read_text())
        for key in ["h100-sxm-80gb", "h200-sxm-141gb", "b200-sxm-180gb"]:
            self.assertIn(key, specs)
            self.assertGreater(specs[key]["bf16_tflops"], 0)
            self.assertGreater(specs[key]["fp8_tflops"], 0)
            self.assertGreater(specs[key]["memory_bw_tb_s"], 0)
            self.assertGreater(specs[key]["hbm_gb"], 0)

    def test_gpu_aliases_resolve_local_short_names(self):
        sim = load_simulator()
        specs = json.loads(GPU_SPECS.read_text())
        self.assertEqual(
            sim.resolve_gpu("h100", specs)["display_name"], "NVIDIA H100 SXM 80GB"
        )
        self.assertEqual(
            sim.resolve_gpu("h200", specs)["display_name"], "NVIDIA H200 SXM 141GB"
        )
        self.assertEqual(
            sim.resolve_gpu("b200", specs)["display_name"], "NVIDIA B200 SXM 180GB"
        )


class TestMeasuredComputeFlow(unittest.TestCase):
    def test_kernel_flow_drives_summary_mfu_and_keeps_json_pure(self):
        config = json.loads(CONFIG_INDEX.read_text())["deepseek-v4-flash"]
        kernel_flow = {
            "metadata": {
                "total_dur_us": 2000,
                "compress_ratio": 0,
            },
            "category_summary": {
                "gemm_bf16": {
                    "dur_us": 2000,
                    "count": 1,
                }
            },
            "kernels": [
                {
                    "name": "gemm",
                    "simplified_name": "gemm",
                    "dur_us": 2000,
                    "category": "gemm_bf16",
                }
            ],
        }
        result = subprocess.run(
            [
                sys.executable,
                str(SIM_SCRIPT_DIR / "model_compute_simulator.py"),
                "deepseek-v4-flash",
                "--gpu",
                "b200",
                "--kernel-flow",
                json.dumps(kernel_flow),
                "--measured-ms",
                "10",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(
            payload["measured_ms"],
            10.0,
        )
        self.assertIsNotNone(payload["mfu_pct"])
        self.assertEqual(payload["kernel_flow"]["metadata"]["total_dur_us"], 2000)

    def test_trace_template_comparison_uses_semantic_families(self):
        mod = load_compute_extractor()
        self.assertEqual(
            mod.canonical_trace_op_family("aten::mm", "attention"),
            "matmul",
        )
        self.assertEqual(
            mod.canonical_template_op_family("q_proj", "attention"),
            "matmul",
        )
        self.assertEqual(
            mod.canonical_trace_op_family("aten::rms_norm", "norm"),
            "norm",
        )
        self.assertEqual(
            mod.canonical_template_op_family("rmsnorm", "norm"),
            "norm",
        )

    def test_trace_products_follow_aten_broadcast_and_vector_rules(self):
        mod = load_compute_extractor()
        for op, shapes, expected in (
            ("matmul", [[2, 3], [7, 3, 5]], 420),
            ("matmul", [[2, 1, 3, 4], [5, 4, 6]], 1440),
            ("matmul", [[0, 2, 3], [1, 3, 5]], 0),
            ("matmul", [[2, 2, 3], [4, 3, 5]], 0),
            ("mv", [[2, 3], [3]], 12),
            ("dot", [[3], [3]], 6),
            ("linear", [[3], [5, 3], []], 30),
            ("linear", [[3], [5, 4]], 0),
            ("baddbmm", [[5], [7, 2, 3], [7, 3, 5]], 420),
        ):
            with self.subTest(op=op, shapes=shapes):
                self.assertEqual(mod.compute_op_flops("aten::" + op, shapes), expected)

    def test_nested_products_count_once_on_their_own_cpu_thread(self):
        mod = load_compute_extractor()
        def event(name, tid, ts, dur):
            return {"cat": "cpu_op", "pid": 4, "tid": tid, "name": "aten::" + name, "ts": ts, "dur": dur,
                    "args": {"Input Dims": [[2, 2], [2, 2]]}}
        events = [event("mm", 1, 12, 2), event("matmul", 1, 11, 5), event("linear", 1, 10, 10),
                  event("mm", 2, 12, 2), event("mm", 1, 20, 1)]
        ops = mod.extract_compute_flow(events)
        self.assertEqual([o["flops"] for o in ops], [16] * 5)
        self.assertEqual(sum(o.get("accounted_flops", o["flops"]) for o in ops), 48)
        self.assertIn("Total FLOPs: " + mod.fmt_flops(48), mod.format_summary(ops))

    def test_extracts_stage_from_enclosing_host_step_on_same_worker_thread(self):
        mod = load_compute_extractor()
        def span(label, cat, tid):
            return {"cat": cat, "ph": "X", "name": f"step[{label} bs=1]", "pid": 1, "tid": tid, "ts": 10, "dur": 8}
        def op(tid, ts, dur, **args):
            return {"cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": tid, "ts": ts, "dur": dur, "args": args}
        events = [span("DRAFT", "user_annotation", 1), span("VERIFY", "user_annotation", 2),
                  span("DECODE", "gpu_user_annotation", 3), op(1, 11, 1), op(2, 12, 1), op(3, 13, 1),
                  op(1, 14, 1, stage="extend"), op(1, 17, 2), op(2, 18, 1)]
        self.assertEqual([r["stage"] for r in mod.extract_compute_flow(events)],
                         ["draft", "verify", "", "extend", "", ""])

    def test_positive_min_flops_excludes_unknown_zero_flop_ops(self):
        mod = load_compute_extractor()
        events = [
            {
                "cat": "cpu_op",
                "name": "aten::silu",
                "ts": 1,
                "dur": 1,
                "pid": 1,
                "tid": 1,
                "args": {"Input Dims": [[8, 8]]},
            }
        ]
        self.assertEqual(mod.extract_compute_flow(events, min_flops=1), [])


# ---------------------------------------------------------------------------
# Test: simplify_name uses profile rules
# ---------------------------------------------------------------------------


class TestSimplifyName(unittest.TestCase):
    def setUp(self):
        self.mod = load_breakdown()
        self.profiles = load_profiles()

    def test_dsv4_simplifies_mhc(self):
        profile = self.profiles.get_profile("dsv4_csa_hca")
        result = self.mod.simplify_name("mhc_post_tilelang_kernel", profile)
        self.assertEqual(result, "mhc_post_tilelang")

    def test_generic_simplifies_rmsnorm(self):
        profile = self.profiles.get_profile("generic")
        result = self.mod.simplify_name("norm::RMSNormKernel", profile)
        self.assertEqual(result, "RMSNormKernel")

    def test_all_profiles_truncate_long_names(self):
        profile = self.profiles.get_profile("generic")
        long_name = "x" * 100
        result = self.mod.simplify_name(long_name, profile)
        self.assertLessEqual(len(result), 80)


def test_dsv41_does_not_reuse_unfused_v4_layer_anchor():
    profiles = load_profiles()
    profile = profiles.infer_profile(
        {"model_type": "deepseek_v41", "compress_ratios": [4, 128]}
    )
    timeline = _load_module(
        "layer_timeline_analyzer", SCRIPT_DIR / "layer_timeline_analyzer.py"
    )
    # Even a tempting repeated old anchor is not proof of V4.1 boundaries.
    with unittest.TestCase().assertRaisesRegex(ValueError, "once-per-layer"):
        timeline.find_anchor_kernel([{"name": "mhc_post_tilelang"}] * 80, profile)


if __name__ == "__main__":
    unittest.main()


class TestRefreshCorrectness(unittest.TestCase):
    def test_nested_identity_precedes_mla_and_hash_is_prefix(self):
        p = load_profiles()
        for identity, expected in [('deepseek_v41_text','dsv41'),('kimi_k3','kimi_k3'),('glm5_next_text','glm5_next'),('hy_v4','hy_v4'),('glm_moe_dsa','mla_dsa')]:
            config = {'model_type':'wrapper','text_config':{'model_type':identity,'kv_lora_rank':512,'num_hidden_layers':4}}
            self.assertEqual(p.infer_profile(config).name, expected)
            self.assertEqual(p.normalize_model_config(config)['num_hidden_layers'],4)
        self.assertEqual(p.layer_label(0,4,43,3),'FIRST+CSA_C4+HASH')
        self.assertEqual(p.layer_label(2,128,43,3),'HCA_C128+HASH')
        self.assertNotIn('HASH',p.layer_label(42,4,43,3))

    def test_aliases_normalize_raw_hf_expert_dimensions(self):
        p=load_profiles()
        c=p.normalize_model_config({'model_type':'wrapper','text_config':{'num_layers':28,'n_routed_experts':512,'moe_topk':12,'n_shared_experts':2,'moe_intermediate_size':2048}})
        self.assertEqual((c['num_hidden_layers'],c['num_experts'],c['num_experts_per_tok']), (28,512,12))
        self.assertEqual(c['shared_expert_intermediate_size'],4096)
        self.assertTrue(c['moe'])

    def test_anchor_count_residue_and_multirank_are_rejected(self):
        p=load_profiles()
        gpu=[{'name':'anchor','pid':1,'ts':i,'args':{'device':0}} for i in range(7)]
        with self.assertRaisesRegex(ValueError,'residue'):
            p.checked_anchor_indices(gpu,'anchor',2,2)
        gpu.append({'name':'anchor','pid':1,'ts':7,'args':{'device':0}})
        self.assertEqual(p.checked_anchor_indices(gpu,'anchor',2,2),list(range(9)))
        with self.assertRaisesRegex(ValueError,'ranks/devices'):
            p.select_gpu([{'cat':'kernel','pid':1},{'cat':'kernel','pid':2}])
        self.assertEqual(len(p.select_gpu([{'cat':'kernel','pid':1},{'cat':'kernel','pid':2}],pid=2)),1)

    def test_dense_decode_and_causal_prefill_include_context(self):
        sim=load_simulator()
        cfg={'num_hidden_layers':1,'hidden_size':64,'num_attention_heads':4,'num_key_value_heads':2,'head_dim':16,'attention_type':'gqa','moe':False}
        def flop(seq,ctx):
            ops=sim.build_layer_ops(cfg,2,seq,1,1,context_len=ctx)
            return {op.name:op.flops for op in ops}
        self.assertEqual(flop(1,100)['attn_score'],2*2*4*100*16)
        self.assertEqual(flop(1,100)['attn_v'],2*2*4*100*16)
        self.assertEqual(flop(3,10)['attn_score'],2*2*4*(11+12+13)*16)

    def test_mla_projection_and_absorbed_decode_shapes(self):
        sim=load_simulator()
        cfg=json.loads(CONFIG_INDEX.read_text())['deepseek-v3']
        ops={op.name:op for op in sim.build_layer_ops(cfg,1,1,1,1,layer_idx=3,context_len=100)}
        self.assertEqual(ops['q_lora_down'].flops,2*7168*1536)
        self.assertEqual(ops['q_lora_up'].flops,2*1536*128*192)
        self.assertEqual(ops['kv_compress'].flops,2*7168*(512+64))
        self.assertEqual(ops['attn_score'].flops,2*128*100*(512+64))
        self.assertEqual(ops['routed_experts_swiglu'].flops,6*8*7168*2048)
        self.assertNotIn('routed_experts_swiglu',{o.name for o in sim.build_layer_ops(cfg,1,1,1,1,layer_idx=0)})

    def test_v4_indexer_ratio_and_v41_source_roles(self):
        sim=load_simulator();configs=json.loads(CONFIG_INDEX.read_text())
        cfg=configs['deepseek-v4-flash']
        c4={o.name for o in sim.build_layer_ops(cfg,1,1,1,1,compress_ratio=4,layer_idx=3,context_len=1024)}
        c128={o.name for o in sim.build_layer_ops(cfg,1,1,1,1,compress_ratio=128,layer_idx=4,context_len=1024)}
        self.assertIn('indexer_proj',c4);self.assertNotIn('indexer_proj',c128)
        self.assertNotIn('hca_attn_score',c4)
        v41=configs['deepseek-v4.1-flash']
        for i in (2,3):
            names={o.name for o in sim.build_layer_ops(v41,1,1,1,1,compress_ratio=2,layer_idx=i)}
            self.assertEqual('compressor_proj' in names,i==2)
            self.assertEqual('indexer_proj' in names,i==2)

    def test_hybrids_mhc_latent_and_lm_head(self):
        sim=load_simulator();configs=json.loads(CONFIG_INDEX.read_text())
        k3=configs['kimi-k3']
        first={o.name for o in sim.build_layer_ops(k3,1,1,1,1,layer_idx=0)}
        fourth={o.name:o for o in sim.build_layer_ops(k3,1,1,1,1,layer_idx=3)}
        self.assertIn('kda_attention',first);self.assertIn('attn_score',fourth)
        self.assertEqual(fourth['routed_experts_swiglu'].flops,6*16*3584*3072)
        v4=configs['deepseek-v4-flash']
        ops={o.name:o for o in sim.build_layer_ops(v4,1,1,1,1,layer_idx=3)}
        self.assertEqual(ops['mhc_pre_gemm'].flops,4*4*v4['hidden_size']*24)
        r=sim.simulate(v4,'v4',1,128,1,1,1,'b200','bf16')
        self.assertEqual(r.embed_flops,2*v4['hidden_size']*v4['vocab_size'])

    def test_mistral_window_limits_visible_pairs_in_decode_and_prefill(self):
        sim = load_simulator()
        index = sim.load_json(sim.CONFIG_INDEX)
        for version, window in (("v0.1", 4096), ("v0.3", None)):
            cfg = sim.resolve_model(f"mistralai/Mistral-7B-{version}", index)
            for length, prefix in ((1, 8192), (4, 4094)):
                positions = [prefix] if length == 1 else range(prefix + 1, prefix + length + 1)
                expected = sum(min(n, window) if window else n for n in positions)
                ops = {op.name: op for op in sim.build_layer_ops(cfg, 1, length, 1, 1, context_len=prefix)}
                for name in ("attn_score", "attn_v"):
                    self.assertEqual(ops[name].flops, 2 * 32 * 128 * expected)

    def test_json_template_and_mfu_use_the_layer_selected_by_trace(self):
        sim = load_simulator()
        cfg = sim.load_json(sim.CONFIG_INDEX)["qwen3.5-4b"]
        r = sim.simulate(cfg, "qwen", 1, 1, 1, 1, 1, "b200", "bf16",
                         measured_ms=3, trace_layer_id=3)
        doc = json.loads(sim.format_json(r))
        self.assertEqual(doc["layer_template_id"], 3)
        names = [op["name"] for op in doc["layer_template"]]
        self.assertEqual(names, [op["name"] for op in doc["per_op_mfu"]])
        self.assertEqual(names, [op.name for op in r.layers[3].ops])
        self.assertNotEqual(names, [op.name for op in r.layers[0].ops])

    def test_csa2_counts_per_query_groups_and_keeps_owner_roles_separate(self):
        sim = load_simulator()
        cfg = json.loads(CONFIG_INDEX.read_text())["deepseek-v4.1-flash"]
        cfg.update(sliding_window=3, index_topk=2,
                   candidate_block_size=2, candidate_topk_blocks=2)
        def ops(layer, seq, context, batch=1):
            return {op.name: op for op in sim.build_layer_ops(
                cfg, batch, seq, 1, 1, compress_ratio=cfg["compress_ratios"][layer],
                layer_idx=layer, context_len=context,
            )}
        # A chunk extending prefix 1 ends at lengths 2, 3, 4, 5. Ratio 2
        # exposes 1, 1, 2, 2 groups and completes two new keys per request.
        owner = ops(2, 4, 1, batch=2)
        self.assertEqual(owner["indexer_k_proj"].shape_out, "[2×2×128]")
        self.assertEqual(owner["indexer_k_proj"].flops, 2 * 2 * 2 * 512 * 128)
        self.assertEqual(owner["paged_mqa"].flops, 2 * 2 * 32 * 128 * 6)
        expected = 2 * 2 * 64 * 512 * (2 + 3 + 3 + 3 + 1 + 1 + 2 + 2)
        self.assertEqual(owner["csa2_attn_score"].flops, expected)
        self.assertEqual(owner["csa2_attn_v"].flops, expected)
        follower = ops(3, 4, 1, batch=2)
        self.assertNotIn("indexer_k_proj", follower)
        self.assertNotIn("paged_mqa", follower)
        self.assertEqual(follower["csa2_attn_score"].flops, expected)
        odd = ops(2, 1, 1)
        self.assertEqual(odd["indexer_k_proj"].flops, 0)
        self.assertEqual(odd["paged_mqa"].flops, 0)
        self.assertEqual(odd["csa2_attn_score"].flops, 2 * 64 * 512)
        # The publisher scores all eleven keys. A later index source reads
        # at most four from the published blocks and reuses the owner's keys.
        publisher, consumer = ops(20, 1, 11), ops(24, 1, 11)
        self.assertEqual(publisher["paged_mqa"].flops, 2 * 32 * 128 * 11)
        self.assertEqual(consumer["paged_mqa"].flops, 2 * 32 * 128 * 4)
        self.assertNotIn("indexer_k_proj", consumer)

        cfg["candidate_topk_blocks"] = 0
        self.assertEqual(ops(24, 1, 11)["paged_mqa"].flops, 0)
        cfg.pop("candidate_block_size")
        with self.assertRaisesRegex(ValueError, "candidate_block_size"):
            ops(24, 1, 11)
        cfg.pop("candidate_source_layer_id")
        self.assertEqual(ops(24, 1, 11)["paged_mqa"].flops, 2 * 32 * 128 * 11)

    def test_attention_pair_closed_form_matches_token_counts(self):
        sim = load_simulator()
        for seq in (1, 2, 5, 17):
            for prefix in (None, 1, 2, 7, 20):
                end = (prefix or 1) if seq == 1 else (prefix or 0) + seq
                for group in (1, 2, 3, 8):
                    counts = [n // group for n in range(end - seq + 1, end + 1)]
                    for cap in (None, 0, 1, 3, 32):
                        expected = sum(min(n, cap) if cap else n for n in counts)
                        self.assertEqual(sim.attention_pairs(seq, prefix, cap, group), expected)

    def test_all_indexed_models_build_both_phases_and_unknown_peak_refuses_mfu(self):
        sim=load_simulator();configs=json.loads(CONFIG_INDEX.read_text())
        for name,cfg in configs.items():
            for seq in (1,16):
                result=sim.simulate(cfg,name,1,seq,1,1,1,'b200','bf16',context_len=100)
                self.assertEqual(len(result.layers),cfg['num_hidden_layers'])
                self.assertGreater(result.total_flops,0)
        with self.assertRaisesRegex(ValueError,'verified dense'):
            sim.simulate(configs['deepseek-v3'],'v3',1,1,1,1,1,'dgx-spark','bf16',measured_ms=1)
        self.assertEqual(sim.peak_dtype_key('nvfp4'),'fp4_tflops')


def test_compute_skill_is_independently_installable(tmp_path):
    import shutil
    skill = SIM_SCRIPT_DIR.parent
    copied = tmp_path / "standalone"
    shutil.copytree(skill, copied)
    result = subprocess.run([sys.executable, str(copied / "scripts/model_compute_simulator.py"), "deepseek-v3", "--gpu", "b200", "--format", "json"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["num_layers"] == 61
    specs = json.loads(GPU_SPECS.read_text())
    assert specs['h20']['bf16_tflops'] is None
    assert specs['h20']['hbm_gb'] is None


def test_kda_gates_match_full_and_low_rank_source_linears():
    sim = load_simulator()
    base = {'num_hidden_layers': 1, 'hidden_size': 64, 'num_attention_heads': 4,
            'attention_type': 'hybrid_kda_mla', 'model_type': 'kimi_linear',
            'linear_attn_config': {'num_heads': 4, 'head_dim': 8, 'kda_layers': [1],
                                 'short_conv_kernel_size': 3, 'use_full_rank_gate': True}}
    ops = {o.name: o.flops for o in sim.build_layer_ops(base, 2, 3, 1, 1)}
    assert ops['linear_in_proj_qkvz'] == 2 * 6 * 64 * (4 * 32)
    assert ops['linear_in_proj_ba'] == 2 * 6 * 64 * (4 + 8)
    assert ops['linear_forget_gate_up'] == 2 * 6 * 8 * 32
    assert ops['linear_conv1d'] == 2 * 6 * 3 * 32 * 3
    assert 'linear_output_gate_down' not in ops
    base['linear_attn_config']['use_full_rank_gate'] = False
    ops = {o.name: o.flops for o in sim.build_layer_ops(base, 2, 3, 1, 1)}
    assert ops['linear_in_proj_qkvz'] == 2 * 6 * 64 * (3 * 32)
    assert ops['linear_output_gate_down'] == 2 * 6 * 64 * 8
    assert ops['linear_output_gate_up'] == 2 * 6 * 8 * 32


def test_nemotron_shared_relu2_and_hf_shared_width():
    sim = load_simulator()
    cfg = json.loads(CONFIG_INDEX.read_text())['nemotron-3-super-120b-a12b']
    ops = {o.name: o.flops for o in sim.build_layer_ops(cfg, 2, 3, 1, 1, layer_idx=1)}
    assert ops['shared_experts_relu2'] == 4 * 6 * 4096 * 5376
    assert 'shared_experts_swiglu' not in ops
    raw = {'model_type': 'nemotron_h', 'n_shared_experts': 2,
           'moe_shared_expert_intermediate_size': 100}
    assert sim.normalize_model_config(raw)['shared_expert_intermediate_size'] == 200
    assert load_profiles().normalize_model_config(raw)['shared_expert_intermediate_size'] == 200
    assert sim.normalize_model_config(cfg)['shared_expert_intermediate_size'] == 5376


def test_compressor_overlap_and_indexer_projection_work():
    sim = load_simulator()
    cfg = json.loads(CONFIG_INDEX.read_text())['deepseek-v4-flash']
    c4 = {o.name: o.flops for o in sim.build_layer_ops(cfg, 1, 3, 1, 1, compress_ratio=4)}
    c128 = {o.name: o.flops for o in sim.build_layer_ops(cfg, 1, 3, 1, 1, compress_ratio=128)}
    assert c4['compressor_proj'] == 2 * 3 * cfg['hidden_size'] * 4 * cfg['head_dim']
    assert c128['compressor_proj'] == 2 * 3 * cfg['hidden_size'] * 2 * cfg['head_dim']
    assert c4['indexer_compressor_proj'] == 2 * 3 * cfg['hidden_size'] * 4 * cfg['index_head_dim']
    assert c4['indexer_weights_proj'] == 2 * 3 * cfg['hidden_size'] * cfg['index_n_heads']


def test_final_norm_covers_all_tokens_before_selected_logits():
    sim = load_simulator()
    cfg = {'num_hidden_layers': 1, 'hidden_size': 64, 'num_attention_heads': 4,
           'attention_type': 'gqa', 'vocab_size': 100}
    last = sim.simulate(cfg, 'dense', 2, 3, 1, 1, 1, 'b200', 'bf16')
    all_rows = sim.simulate(cfg, 'dense', 2, 3, 1, 1, 1, 'b200', 'bf16', all_token_logits=True)
    assert last.epilogue_flops == all_rows.epilogue_flops == 6 * 2 * 3 * 64
    assert all_rows.embed_flops == 3 * last.embed_flops
    assert 'moe' not in sim.FP8_INTERNAL_KERNEL_CATEGORIES


def test_pipeline_tools_refuse_unknown_layer_count(tmp_path):
    trace = tmp_path / 'trace.json'
    trace.write_text(json.dumps({'traceEvents': [
        {'name': 'fused_add_rms_norm', 'cat': 'kernel', 'ph': 'X',
         'ts': i * 10, 'dur': 2, 'pid': 1, 'tid': 1} for i in range(4)
    ]}))
    for script in ('layer_timeline_analyzer.py', 'layer_kernel_breakdown.py', 'perfetto_time_mapper.py'):
        extra = ['--fwd-pass', '0', '--layer', '0'] if script == 'layer_kernel_breakdown.py' else []
        result = subprocess.run([sys.executable, str(SCRIPT_DIR / script), '--trace', str(trace),
                                 '--anchor-kernel', 'fused_add_rms_norm', *extra], capture_output=True, text=True)
        assert result.returncode != 0
        assert 'Verified layer count required' in result.stderr, (script, result.stderr)


def test_qwen2_native_readout_and_perfetto_ranges(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}))
    plain = "void vllm::rms_norm_kernel<bf16>()"
    fused = "void vllm::fused_add_rms_norm_kernel<bf16>()"
    events = [{"ph": "M", "name": "thread_name", "ts": 0},
              {"ph": "c", "cat": "__metadata", "name": "clock_sync", "ts": 5,
               "pid": 0, "tid": 7, "args": {"sync_id": "host-worker"}},
              {"ph": "i", "ts": 1000000, "name": "capture start"}]
    names = [plain, "attention", fused, "ffn", fused, "sample"]
    for i, name in enumerate(names * 2):
        events.append({"ph": "X", "cat": "kernel", "pid": 0, "tid": 7,
                       "ts": 1000010 + 5 * i, "dur": 2, "name": name})
    events.append({"ph": "i", "ts": 1000210, "name": "capture end"})
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(events))
    base = ["--trace", str(trace), "--config", str(config)]
    def run(script, *options):
        return subprocess.run([sys.executable, str(SCRIPT_DIR / script), *base, *options],
                              capture_output=True, text=True)
    breakdown = "layer_kernel_breakdown.py"
    for idx in (0, 1):
        result = run(breakdown, "--fwd-pass", str(idx), "--layer", "0", "--format", "json")
        assert result.returncode == 0, result.stderr
        rows = json.loads(result.stdout)["kernels"]
        assert [k["name"] for k in rows] == names[:4]
        assert [k["half"] for k in rows] == ["attn", "attn", "ffn", "ffn"]
    for options in (["--layer", "1"], ["--layer", "-1"], ["--layer", "0", "--compare-layer", "1"]):
        assert run(breakdown, "--fwd-pass", "0", *options).returncode != 0
    for script in (breakdown, "layer_timeline_analyzer.py", "perfetto_time_mapper.py"):
        options = ["--layer", "0"] if script == breakdown else []
        assert run(script, "--fwd-pass", "-1", *options).returncode != 0
    mapped = run("perfetto_time_mapper.py", "--fwd-pass", "0")
    assert mapped.returncode == 0, mapped.stderr
    assert "0.000210s" in mapped.stdout
    assert "0.000010s" in mapped.stdout and "0.000027s" in mapped.stdout
    # Removing a pass opener leaves two nominal layers' worth of fused
    # anchors. Those alone would silently attribute sampling to a layer.
    trace.write_text(json.dumps([e for e in events if e.get("ts") != 1000040]))
    result = run(breakdown, "--fwd-pass", "0", "--layer", "0")
    assert result.returncode != 0 and "RMSNorm sequence" in result.stderr


def test_kernel_duration_sum_does_not_become_wall_clock():
    result = subprocess.run([sys.executable, str(SIM_SCRIPT_DIR / "model_compute_simulator.py"),
                             "deepseek-v3", "--gpu", "b200", "--kernel-flow",
                             json.dumps({"metadata": {"total_dur_us": 2000}}), "--format", "json"],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "wall-clock latency" in result.stderr


def test_minicpm5_expanded_query_and_moe_layer_shapes():
    sim = load_simulator()
    index = json.loads(CONFIG_INDEX.read_text())
    dense = sim.resolve_model('openbmb/MiniCPM5-1B', index)
    ops = {op.name: op.flops for op in sim.build_layer_ops(dense, 2, 3, 1, 1)}
    assert ops['q_proj'] == 2 * 6 * 1536 * (16 * 128)
    assert ops['kv_proj'] == 2 * 6 * 1536 * (2 * 2 * 128)
    assert 'attention_gate_proj' not in ops

    moe = sim.resolve_model('openbmb/MiniCPM5-15B-A2.5B', index)
    first = {op.name: op.flops for op in sim.build_layer_ops(moe, 2, 3, 1, 1)}
    later = {op.name: op.flops for op in sim.build_layer_ops(moe, 2, 3, 1, 1, layer_idx=1)}
    assert first['attention_gate_proj'] == later['attention_gate_proj'] == 2 * 6 * 2048 * 4096
    assert later['attention_gate_mul'] == 6 * 4096
    assert first['ffn_swiglu'] == 6 * 6 * 2048 * 8192
    assert 'router' not in first
    assert later['router'] == 2 * 6 * 2048 * 160
    assert later['routed_experts_swiglu'] == 6 * 6 * 16 * 2048 * 512
    assert later['shared_experts_swiglu'] == 6 * 6 * 2048 * 512


def test_minicpm5_measured_gate_and_trace_layer(tmp_path):
    sim = load_simulator()
    cfg = json.loads(CONFIG_INDEX.read_text())['minicpm5-15b-a2.5b']
    ops = sim.build_layer_ops(cfg, 2, 1, 1, 1, layer_idx=1, context_len=2048)
    gate_index = next(i for i, op in enumerate(ops) if op.name == 'attention_gate_mul')
    detail = {
        'metadata': {'layer_id': 1, 'total_dur_us': 14},
        'kernels': [
            {'name': '_attention_gate_kernel', 'category': 'other', 'dur_us': 3},
            {'name': 'copy', 'category': 'other', 'dur_us': 1},
            {'name': 'gemm', 'category': 'gemm_bf16', 'dur_us': 10},
        ],
        'category_summary': {
            'other': {'dur_us': 4, 'count': 2},
            'gemm_bf16': {'dur_us': 10, 'count': 1},
        },
    }
    mapped = sim.map_kernel_detail_to_ops(detail, ops, 1, 1)
    assert mapped['op_measured_us'][gate_index] == 3
    assert mapped['overhead_us'] == 1
    assert 'attention_gate_mul' not in mapped['gemm_distributed']
    assert gate_index not in sim.map_kernel_ms_to_ops({'gemm_bf16': 1}, ops, 1, 1)
    assert sim.map_kernel_ms_to_ops({'attention_gate': 0.003}, ops, 1, 1)[gate_index] == 3

    detail_path = tmp_path / 'layer1.json'
    detail_path.write_text(json.dumps(detail))
    command = [sys.executable, str(SIM_SCRIPT_DIR / 'model_compute_simulator.py'),
               'MiniCPM5-15B-A2.5B', '--gpu', 'b200', '--measured-ms', '2']
    args = ['--kernel-detail', '@' + str(detail_path), '--format', 'json']
    result = json.loads(subprocess.check_output(command + args, text=True))
    per_op = {op['name']: op for op in result['per_op_mfu']}
    assert 'routed_experts_swiglu' in per_op
    assert 'ffn_swiglu' not in per_op
    assert per_op['attention_gate_mul']['measured_us'] == 3
    flow = subprocess.check_output(command + ['--kernel-flow', '@' + str(detail_path)], text=True)
    gate_row = next(line for line in flow.splitlines() if '_attention_gate_kernel' in line)
    assert 'attention_gate_mul' in gate_row
    assert 'SWA_ONLY' not in flow
    assert detail['category_summary']['other']['dur_us'] == 4

    detail['metadata']['layer_id'] = cfg['num_hidden_layers']
    detail_path.write_text(json.dumps(detail))
    invalid = subprocess.run(command + args, capture_output=True, text=True)
    assert invalid.returncode != 0
    assert 'metadata.layer_id' in invalid.stderr


def test_sglang_llama_residual_boundaries_and_operand_types():
    profiles = load_profiles()
    breakdown = load_breakdown()
    timeline = load_timeline()
    config = {"model_type": "llama", "num_hidden_layers": 2}
    profile = profiles.infer_profile(config)

    def norm(mode):
        return f"void sglang::rmsnorm_kernel<bf16, (sglang::RMSNormMode){mode}, 8>()"

    names = ["embedding", norm(0), "fmhaSm103aKernel_QkvBfloat16PagedKv",
             norm(1), "mlp", norm(1), "sglang::fused_rope_kernel", norm(1),
             "mlp", norm(1), "output_head", "sampler"]
    gpu = [{"name": name, "ts": i * 10, "dur": 1} for i, name in enumerate(names * 2)]
    # This launch on another stream finishes after the final launch of L0.
    gpu[2]["dur"] = 24
    view, indices, selected, _ = profiles.resolve_layer_trace(gpu, profile, config, 2, None, None, 0)
    assert indices == list(range(0, 17, 2))
    for fwd in range(2):
        first = breakdown.get_layer_kernels(view, indices, fwd, 0, 2, selected)
        assert [(k["name"], k["half"]) for k in first] == [
            (norm(0), "attn"), (names[2], "attn"), (norm(1), "ffn"), ("mlp", "ffn")]
        second = breakdown.get_layer_kernels(view, indices, fwd, 1, 2, selected)
        assert [k["name"] for k in second] == names[5:9]
        assert [k["idx"] for k in second] == [fwd * len(names) + j for j in range(5, 9)]
    assert timeline.get_layer_info(view, indices, 0, 0, 2, selected)["wall_end_us"] == 44
    cases = {
        names[2]: "attention",
        "BlackwellDualGemmKernel_X_unquantized_tensorptrbf16align_tensorptrbf16align": "gemm_bf16",
        "TgvGemmCuteExtKernel_X_outbfloat16_tensorptrbf16align_tensorptrbf16align": "gemm_bf16",
        "BlackwellDualGemmKernel_X_quantized_tensorptrfp8align_tensorptrbf16align": "quant",
        "TgvGemmCuteExtKernel_X_outbfloat16_tensorptrbf16align_tensorptrfp8align": "other",
    }
    for name, expected in cases.items():
        assert breakdown.classify_kernel_key(name, selected) == expected

    truncated = gpu[:9]
    with unittest.TestCase().assertRaisesRegex(ValueError, "Incomplete or incompatible"):
        profiles.resolve_layer_trace(truncated, profile, config, 2, None, None, 0)
    mixed = [dict(k) for k in gpu]
    mixed[3]["name"] = norm(3)
    with unittest.TestCase().assertRaisesRegex(ValueError, "Incomplete or incompatible"):
        profiles.resolve_layer_trace(mixed, profile, config, 2, None, None, 0)

    # Unknown wrapper, different explicit profile and unrecognized (legacy)
    # backend retain their existing fallback / manually selected anchor.
    nested = profiles.normalize_model_config({"model_type": "wrapper", "text_config": config})
    for cfg, explicit in [(nested, profile), (config, profiles.get_profile("generic"))]:
        with unittest.TestCase().assertRaisesRegex(ValueError, "verified once-per-layer"):
            profiles.resolve_layer_trace(gpu, explicit, cfg, 2, None, None, 0)
    manual, idx, _, desc = profiles.resolve_layer_trace(gpu, profile, config, 2, "mlp", 1, 0)
    assert manual is gpu and idx == [4, 8, 16, 20, 24] and desc == "mlp"
    legacy = [{"name": "fused_add_rms_norm"}] * 4
    original, idx, _, desc = profiles.resolve_layer_trace(legacy, profile, config, 2, None, None, 0)
    assert original is legacy and idx == [0, 1, 2, 3, 4] and desc == "fused_add_rms_norm"


def test_qwen3_raw_and_indexed_widths_include_qk_norm():
    sim = load_simulator()
    index = json.loads(CONFIG_INDEX.read_text())
    for size, width, kv in [
        ("0.6B", 2048, 1024), ("1.7B", 2048, 1024),
        ("4B", 4096, 1024), ("4B-Instruct-2507", 4096, 1024),
        ("8B", 4096, 1024), ("14B", 5120, 1024), ("32B", 8192, 1024),
        ("30B-A3B", 4096, 512), ("30B-A3B-Instruct-2507", 4096, 512),
    ]:
        cfg = sim.resolve_model("Qwen/Qwen3-" + size, index)
        assert cfg["display_name"] == "Qwen3-" + size
        raw = {k: v for k, v in cfg.items() if k not in ("qk_norm", "attention_type", "moe")}
        if cfg["moe"]:
            raw["moe_intermediate_size"] = raw.pop("routed_expert_intermediate_size")
        for seq in (1, 7):
            ops = sim.build_layer_ops(raw, 2, seq, 1, 1)
            assert ops == sim.build_layer_ops(cfg, 2, seq, 1, 1)
            by_name = {op.name: op for op in ops}
            for name, cols in (("q_proj", width), ("kv_proj", 2 * kv)):
                assert by_name[name].shape_out == f"[2×{seq}×{cols}]"
            assert by_name["qk_norm"].flops == 6 * 2 * seq * (width + kv)
            if cfg["moe"]:
                assert by_name["routed_experts_swiglu"].flops == 6 * 2 * seq * 8 * 2048 * 768
            else:
                assert "router" not in by_name
    assert index["qwen3-30b-a3b"]["max_position_embeddings"] == 40960
    assert index["qwen3-30b-a3b-instruct-2507"]["max_position_embeddings"] == 262144


def test_qwen3_sparse_stride_uses_one_based_step_with_zero_based_exclusions():
    sim = load_simulator()
    cfg = json.loads(CONFIG_INDEX.read_text())["qwen3-30b-a3b"]
    cfg.update(decoder_sparse_step=2, mlp_only_layers=[3])
    for layer in range(6):
        ops = sim.build_layer_ops(cfg, 1, 1, 1, 1, layer_idx=layer)
        assert any(op.name == "router" for op in ops) == (layer in [1, 5])
    for step in (0, -1, 1.5, True):
        with unittest.TestCase().assertRaisesRegex(ValueError, "decoder_sparse_step"):
            sim.build_layer_ops(dict(cfg, decoder_sparse_step=step), 1, 1, 1, 1)
    assert sim.normalize_model_config(dict(cfg, attention_type="gqa"))["attention_type"] == "gqa"


def test_qwen35_text_config_counts_gates_on_the_correct_layers():
    sim = load_simulator()
    index = json.loads(CONFIG_INDEX.read_text())
    cfg = dict(sim.resolve_model("Qwen/Qwen3.5-35B-A3B", index))
    # A checkpoint wrapper contains separate text and vision dimensions.
    wrapped = {"model_type": "qwen3_5_moe", "text_config": cfg,
               "vision_config": {"hidden_size": 1152}}
    raw = sim.normalize_model_config(wrapped)
    assert raw["layer_types"][:4] == ["linear_attention"] * 3 + ["full_attention"]
    assert raw["num_shared_experts"] == 1
    linear = {op.name: op for op in sim.build_layer_ops(wrapped, 2, 3, 1, 1, layer_idx=0)}
    full = {op.name: op for op in sim.build_layer_ops(wrapped, 2, 3, 1, 1, layer_idx=3)}
    assert linear["linear_in_proj_qkvz"].shape_out == "[2×3×12288]"
    assert "attention_gate_proj" not in linear
    assert full["attention_gate_proj"].flops == 2 * 6 * 2048 * 4096
    assert full["attention_gate_mul"].flops == 6 * 4096
    assert full["qk_norm"].flops == 6 * 6 * (16 + 2) * 256
    for ops in (linear, full):
        assert ops["shared_experts_swiglu"].flops == 6 * 6 * 2048 * 512
        assert ops["routed_experts_swiglu"].flops == 6 * 6 * 8 * 2048 * 512
        assert ops["shared_expert_gate_proj"].shape_out == "[2×3×1]"
        assert ops["shared_expert_gate_mul"].flops == 6 * 2048

    # The explicit layout takes precedence over the default interval.
    dense = dict(sim.resolve_model("Qwen/Qwen3.5-4B", index),
                 layer_types=["full_attention"] * 32, attn_output_gate=False)
    ops = {op.name for op in sim.build_layer_ops(dense, 1, 1, 1, 1)}
    assert {"qk_norm", "attn_score", "ffn_swiglu"} <= ops
    assert {"attention_gate_proj", "shared_expert_gate_proj", "gated_delta_attention"}.isdisjoint(ops)


def test_kernel_attribution_conserves_work_across_rows_and_dtypes():
    sim = load_simulator()
    ops = [sim.Op(name, flops, "input", "output", "attention") for name, flops in
           [("attn_score", 100), ("attn_v", 100), ("q_proj", 800)]]
    sources = [("attention", "FMHA", 3), ("attention", "FMHB", 1),
               ("gemm_fp8", "FP8", 1), ("gemm_bf16", "BF16", 3),
               ("custom_event", "unmapped", 2)]
    detail = {"kernels": [{"category": cat, "name": name, "dur_us": dur}
                          for cat, name, dur in sources],
              "category_summary": {"attention": {"dur_us": 4}, "gemm_fp8": {"dur_us": 1},
                                   "gemm_bf16": {"dur_us": 3}, "custom_event": {"dur_us": 2}}}
    mapped = sim.map_kernel_detail_to_ops(detail, ops, 2, 1)
    assert mapped["op_measured_us"] == {0: 2, 1: 2, 2: 4}
    assert mapped["overhead_us"] == 2
    assert sim.map_kernel_ms_to_ops({"attention": .004, "gemm_bf16": .003},
                                    ops, 2, 1) == {0: 2, 1: 2, 2: 3}
    flow = sim.format_kernel_flow(detail, ops, 100, 2, 1)
    # TP2. Of the 100 per-GPU attention FLOPs, FMHA gets 3/4 and FMHB 1/4.
    # Both GEMMs together receive the projection's 400 per-GPU FLOPs.
    for name, flops in [("FMHA", 75), ("FMHB", 25), ("FP8", 100), ("BF16", 300)]:
        row = next(line for line in flow.splitlines() if name in line)
        assert str(flops) in row.split()
    assert "N/A" in next(line for line in flow.splitlines() if "unmapped" in line)


def test_kernel_attribution_handles_duplicate_ops_and_unmatched_only():
    sim = load_simulator()
    ops = [sim.Op("rmsnorm", 100, "", "", "norm"), sim.Op("rmsnorm", 300, "", "", "norm")]
    rows = [{"category": "rmsnorm", "dur_us": 1, "name": "NORM_A"},
            {"category": "rmsnorm", "dur_us": 3, "name": "NORM_B"}]
    detail = {"kernels": rows, "category_summary": {"rmsnorm": {"dur_us": 4}}}
    mapping = sim.map_kernel_detail_to_ops(detail, ops, 1, 1)
    assert mapping["op_measured_us"] == {0: 1, 1: 3}
    text = sim.format_kernel_flow(detail, ops, 100, 1, 1)
    for kernel, expected in [("NORM_A", 100), ("NORM_B", 300)]:
        assert str(expected) in next(line for line in text.splitlines() if kernel in line).split()
    unknown = {"kernels": [{"category": "unclassified", "dur_us": 3, "name": "KEEP_ME"}],
               "category_summary": {"unclassified": {"dur_us": 3}}}
    unmapped = sim.map_kernel_detail_to_ops(unknown, ops, 1, 1)
    assert unmapped["overhead_us"] == 3 and not unmapped["op_measured_us"]
    assert "N/A" in next(line for line in sim.format_kernel_flow(unknown, ops, 100, 1, 1).splitlines()
                         if "KEEP_ME" in line)


def test_zero_duration_does_not_claim_a_direct_operator():
    sim = load_simulator()
    ops = [sim.Op("attn_score", 100, "", "", "attention")]
    detail = {"category_summary": {"attention": {"dur_us": 0}, "gemm_bf16": {"dur": 3}}}
    mapping = sim.map_kernel_detail_to_ops(detail, ops, 1, 1)
    assert mapping["direct_matched"] == {}
    assert mapping["category_op_us"] == {"gemm_bf16": {0: 3}}
    assert sim.map_kernel_ms_to_ops({"attention": 0, "gemm_bf16": .003}, ops, 1, 1) == {0: 3}
    assert sim.map_kernel_ms_to_ops({"attention": 0}, ops, 1, 1) == {}


def test_gemma4_shared_kv_and_input_projection():
    sim = load_simulator()
    models = json.loads(CONFIG_INDEX.read_text())
    cfg = models["gemma-4-e2b"]
    shared = cfg["num_hidden_layers"] - cfg["num_kv_shared_layers"]
    def ops(layer):
        return {op.name: op.flops for op in sim.build_layer_ops(cfg, 1, 1, 1, 1, layer_idx=layer)}
    prefix, consumer = ops(shared - 1), ops(shared)
    assert "kv_proj" in prefix and "kv_proj" not in consumer
    assert consumer["ffn_geglu"] == 2 * prefix["ffn_geglu"]
    assert consumer["ple_input_gate"] == consumer["ple_projection"] == 2 * cfg["hidden_size"] * cfg["hidden_size_per_layer_input"]
    dense = models["gemma-4-31b"]
    result = [dict((op.name, op.flops) for op in sim.build_layer_ops(dense, 1, 1, 1, 1, layer_idx=i)) for i in (0,5)]
    assert result[0]["kv_proj"] == 4 * dense["hidden_size"] * dense["num_key_value_heads"] * dense["head_dim"]
    assert result[1]["kv_proj"] == 2 * dense["hidden_size"] * dense["num_global_key_value_heads"] * dense["global_head_dim"]


def test_qwen4_compressed_attention_and_one_based_ple():
    models = json.loads(CONFIG_INDEX.read_text())
    sim = load_simulator()
    cfg = models["qwen4-35b-a3b"]
    def ops(layer):
        return {op.name: op.flops for op in sim.build_layer_ops(cfg, 1, 1, 1, 1, layer_idx=layer, context_len=8195)}
    assert load_profiles().infer_profile({"text_config": cfg}).name == "qwen4_exp"
    assert "ple_key_proj" not in ops(0) and "ple_key_proj" in ops(1)
    qsa = ops(3)
    assert "shared_experts_swiglu" in qsa and "attention_gate_proj" in qsa
    assert qsa["hc_mix_up"] == qsa["hc_mix_down"] == 4 * (4 * 2048) * 256
    assert qsa["hc_inject_proj"] == 4 * (4 * 2048) * 4
    assert "mhc_post_tilelang" not in qsa
    assert sim.build_layer_ops(cfg, 1, 32, 1, 1, layer_idx=3, context_len=0) == sim.build_layer_ops(cfg, 1, 32, 1, 1, layer_idx=3)
    assert qsa["sparse_index_qk_proj"] == 2 * 2048 * (4 + 1) * 128
    assert qsa["sparse_index_scores"] == 2 * 4 * (8195 // 4) * 128
    assert qsa["sparse_attn_score"] == 2 * 16 * (2048 + 3) * 256
    base = [sys.executable, str(SIM_SCRIPT_DIR / "model_compute_simulator.py"), "Qwen/Qwen4-35B-A3B-FP8", "--format", "json"]
    results = [json.loads(subprocess.check_output(base + ["--layer", str(i)])) for i in (1, 3)]
    assert [r["layer_template_id"] for r in results] == [1, 3]
    assert results[0]["total_flops"] == results[1]["total_flops"]
    conflict = subprocess.run(base + ["--layer", "3", "--measured-ms", "4", "--kernel-detail", '{"metadata":{"layer_id":1},"kernels":[]}'], capture_output=True, text=True)
    assert conflict.returncode and "disagrees with trace" in conflict.stderr


def test_post_stack_anchors_exclude_output_and_idle_kernels_from_each_pass():
    profiles = load_profiles()
    one = ["norm", "attention", "norm", "ffn", "norm", "logits", "sample"]
    gpu = [{"name": n, "ts": i, "dur": 1} for i, n in enumerate(one * 2)]
    data, indices, _, _ = profiles.resolve_layer_trace(gpu, profiles.get_profile("kimi_k3"), {}, 1, "norm", 2, 0, 1)
    assert indices == [0,2,4,6,8]
    assert [e["_pipeline_kernel_index"] for e in data] == [0,1,2,3,7,8,9,10]
    with unittest.TestCase().assertRaisesRegex(ValueError,"residue"):
        profiles.resolve_layer_trace(gpu[:-3], profiles.get_profile("kimi_k3"), {}, 1, "norm", 2, 0, 1)


def test_hybrid_layer_roles_follow_full_config_and_survive_anchor_override():
    p = load_profiles()
    configs = json.loads(CONFIG_INDEX.read_text())
    for model, profile, expected in [
        ("qwen4-35b-a3b", "qwen4_exp", {0: "GDN", 1: "GDN+PLE", 3: "QSA"}),
        ("gemma-4-e2b", "gemma4", {4: "GLOBAL", 15: "SWA+KV_REUSE"}),
    ]:
        cfg = configs[model]
        n = cfg["num_hidden_layers"]
        gpu = [{"name": "boundary", "ts": i, "dur": 1} for i in range(n)]
        _, _, effective, _ = p.resolve_layer_trace(gpu, p.get_profile(profile), cfg, n, "boundary", 1, 0)
        assert {i: effective.role(i) for i in expected} == expected
        assert p.configured_layer_roles(effective, cfg, n - 1) == ()


def test_qwen_hc_boundaries_keep_ple_and_exclude_post_stack_mixer():
    p = load_profiles()
    cfg = {"model_type": "qwen4_moe_text", "layer_types": ["linear_attention", "full_attention"], "ple_layer_ids": [2], "indexer_n_heads": 4}
    norm = "sglang::grouped_gemma_rmsnorm_kernel<2048, true>"
    combine = "sglang::hc_combine_kernel<4, 2048, true>"
    names = ["pre", norm, "gdn_decode", combine, norm, "moe", combine,
             "ple_start", norm, norm, norm, norm, "qsa_index_q_prep_kernel", combine,
             norm, "moe", combine, norm, "logits"]
    gpu = [{"name": x} for x in names * 2]
    args = (p.infer_profile(cfg), cfg, 2, None, None, 0)
    data, spans, profile, _ = p.resolve_layer_trace(gpu, *args)
    assert [k["name"] for k in data[spans[2]:spans[3]]] == names[7:14]
    assert len(spans) == 9 and profile.role(1) == "QSA+PLE"
    assert all(k["name"] not in ("pre", "logits") for k in data)
    gpu[12] = {"name": "gdn_decode"}
    with unittest.TestCase().assertRaisesRegex(ValueError, "Incompatible Qwen HC"):
        p.resolve_layer_trace(gpu, *args)
