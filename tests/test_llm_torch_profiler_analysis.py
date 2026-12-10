from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPT_DIR = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "llm-torch-profiler-analysis"
    / "scripts"
)
SCRIPT = SCRIPT_DIR / "analyze_llm_torch_profile.py"


def load_module():
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        spec = importlib.util.spec_from_file_location(
            "analyze_llm_torch_profile", SCRIPT
        )
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPT_DIR))


def duration_event(category: str, name: str, ts: int, dur: int) -> dict:
    return {"cat": category, "name": name, "ph": "X", "ts": ts, "dur": dur, "pid": 0, "tid": 2}


def kernel_trace(name="worker_kernel"):
    return {"traceEvents": [duration_event("kernel", name, 10, 5)]}


class KernelStub:
    def __init__(self, name: str, stage: str) -> None:
        self.name = name
        self.canonical_name = name
        self.category = "compute"
        self.stage = stage
        self.dur = 100.0
        self.ts = 0.0


class LlmTorchProfilerAnalysisTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module()

    def make_args(self, **overrides) -> SimpleNamespace:
        values = {
            "framework": "sglang",
            "num_steps": 5,
            "profile_by_stage": True,
            "merge_profiles": False,
            "probe_requests": 0,
            "probe_prompt": "x",
            "probe_max_new_tokens": None,
            "probe_delay": 0.0,
            "warmup_steps": self.mod.DEFAULT_WARMUP_STEPS,
            "profile_workload": "legacy",
            "prefill_input_len": self.mod.DEFAULT_PREFILL_INPUT_LEN,
            "prefill_output_len": self.mod.DEFAULT_PREFILL_OUTPUT_LEN,
            "decode_input_len": self.mod.DEFAULT_DECODE_INPUT_LEN,
            "decode_output_len": self.mod.DEFAULT_DECODE_OUTPUT_LEN,
            "start_step": None,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_live_capture_requires_new_artifact_and_accepts_overwrite(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            trace = path / "fixed.trace.json"
            trace.write_text(
                json.dumps(
                    {
                        "traceEvents": [
                            {
                                "ph": "X",
                                "cat": "kernel",
                                "name": "old",
                                "ts": 0,
                                "dur": 1,
                            }
                        ]
                    }
                )
            )
            before = common.snapshot_trace_files(path)
            with self.assertRaises(TimeoutError):
                common.wait_for_profiler_artifact(path, timeout_s=0, before=before)
            partial = path / "in-progress.pt.trace.json"
            partial.write_text('{"traceEvents": [')
            with self.assertRaises(TimeoutError):
                common.wait_for_profiler_artifact(path, timeout_s=0, before=before)
            trace.write_text(trace.read_text().replace("old", "new"))
            os.utime(trace, ns=(before[trace][0] + 1000000, before[trace][0] + 1000000))
            self.assertEqual(common.changed_trace_files(path, before), [trace])
            self.assertEqual(
                common.wait_for_profiler_artifact(path, timeout_s=0, before=before),
                path,
            )

    def test_frontend_export_cannot_complete_or_displace_gpu_capture(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker-rank-1.trace.json"
            worker.write_text(json.dumps(kernel_trace()))
            before = common.snapshot_trace_files(root)
            frontend = root / "frontend-rank-0.trace.json"
            launch = duration_event("cuda_runtime", "cudaLaunchKernel", 12, 2)
            launch["args"] = {"stream": 7}
            frontend.write_text(json.dumps({"traceEvents": [
                launch, duration_event("gpu_memcpy", "Memcpy HtoD", 14, 1),
                duration_event("gpu_user_annotation", "forward", 10, 8),
            ]}))
            self.assertEqual(common.changed_trace_files(root, before), [frontend.resolve()])
            with self.assertRaises(TimeoutError):
                common.wait_for_profiler_artifact(root, before=before, timeout_s=0)
            self.assertEqual(common.discover_trace_targets(root, all_traces=False)[0], [worker.resolve()])

    def test_explicit_offline_host_or_empty_trace_keeps_report_and_explains_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "host.trace.json"
            worker = root / "worker.trace.json"
            worker.write_text(json.dumps(kernel_trace()))
            for content in ('{"traceEvents":[]}', '[]', json.dumps({
                "traceEvents": [duration_event("cpu_op", "aten::linear", 1, 2)],
            })):
                path.write_text(content)
                for args in (["--input", str(path)],
                             ["--mapping-input", str(path), "--formal-input", str(worker)]):
                    with self.subTest(content=content, args=args):
                        report, warnings = io.StringIO(), io.StringIO()
                        with contextlib.redirect_stdout(report), contextlib.redirect_stderr(warnings):
                            self.assertEqual(self.mod.main(["--framework", "sglang", *args]), 0)
                        self.assertIn("Kernel Table", report.getvalue())
                        self.assertIn("No timed GPU compute kernels", warnings.getvalue())

            for invalid in ('{"traceEvents":[', '{"config":1}', '{"traceEvents":[42]}'):
                with self.subTest(invalid=invalid):
                    path.write_text(invalid)
                    with self.assertRaisesRegex(ValueError, "Invalid or incomplete"):
                        self.mod.main(["--framework", "sglang", "--input", str(path)])

    def test_native_timestamped_runs_do_not_mix_stages_or_ranks(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old = root / "1793280753.125"
            new = root / "1793281779.125"
            old.mkdir()
            new.mkdir()
            for name in ("TP-0-EXTEND.trace.json", "TP-0-DECODE.trace.json"):
                (old / name).write_text(json.dumps(kernel_trace()))
            fresh = new / "TP-1-DECODE.trace.json"
            fresh.write_text(json.dumps(kernel_trace()))
            self.assertEqual(common.discover_trace_targets(root, False)[0], [fresh])
            fresh.write_text('{"traceEvents":[]}')
            with self.assertRaisesRegex(ValueError, "GPU kernels"):
                common.discover_trace_targets(root, False)

    def test_bare_gpu_event_array_renders_the_same_tables_as_wrapped_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worker.trace.json"
            trace = kernel_trace()
            for args in (["--input", str(path)],
                         ["--mapping-input", str(path), "--formal-input", str(path)]):
                reports = []
                for payload in (trace, trace["traceEvents"]):
                    path.write_text(json.dumps(payload))
                    report = io.StringIO()
                    with contextlib.redirect_stdout(report):
                        self.assertEqual(self.mod.main(["--framework", "sglang", *args]), 0)
                    reports.append(report.getvalue())
                self.assertEqual(reports[0], reports[1])

    def test_server_metadata_distinguishes_sglang_from_its_attention_backend(self):
        detect = sys.modules["profile_common"].detect_framework_from_server_args
        args = {
            "model_path": "/scratch/models/Kimi-K3.1",
            "schedule_policy": "fcfs",
            "chunked_prefill_size": 4096,
            "speculative_draft_attention_backend": "trtllm_mha",
        }
        self.assertEqual(detect(args), "sglang")
        self.assertEqual(detect({**args, "attn_tp_size": 4}), "tokenspeed")
        self.assertEqual(detect({**args, "framework": "vllm"}), "vllm")
        self.assertEqual(detect({**args, "engine": "TensorRT-LLM"}), "trtllm")
        self.assertEqual(detect({**args, "engine": "TokenSpeed"}), "tokenspeed")

    def test_cpu_original_cannot_mask_merged_gpu_capture(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu = root / "frontend.trace.json"
            cpu.write_text(json.dumps({"traceEvents": [duration_event("cpu_op", "aten::mm", 0, 5)]}))
            merged = root / "merged-profile.trace.json"
            merged.write_text(json.dumps(kernel_trace()))
            for all_traces in (False, True):
                self.assertEqual(common.discover_trace_targets(root, all_traces)[0], [merged.resolve()])
            worker = root / "profile-TP-0.trace.json"
            worker.write_text(json.dumps(kernel_trace()))
            for all_traces in (False, True):
                self.assertEqual(common.discover_trace_targets(root, all_traces)[0], [worker.resolve()])

    def test_worker_and_merge_selection_is_per_stage_and_selected_pid(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            original = root / "run-TP-0-EXTEND.trace.json"
            original.write_text(json.dumps(kernel_trace()))
            merges = []
            for stage in ("EXTEND", "DECODE"):
                path = root / f"merged-run-{stage}.trace.json"
                event = {**duration_event("kernel", "compute", 10, 5), "pid": "[TP01] 1"}
                path.write_text(json.dumps({"traceEvents": [event]}))
                merges.append(path)
            self.assertEqual(set(common.discover_trace_targets(root, False)[0]), {original, merges[1]})
            self.assertEqual(set(common.discover_trace_targets(root, False, "[TP01]")[0]), set(merges))
            with self.assertRaisesRegex(ValueError, "pid-substring"):
                common.discover_trace_targets(root, False, "[TP09]")

    def test_nested_worker_in_latest_capture_is_selected_despite_frontend_exports(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            stale = root / "capture-9" / "worker-rank-0.trace.json"
            stale.parent.mkdir()
            stale.write_text(json.dumps(kernel_trace()))
            latest = root / "capture-10"
            worker = latest / "workers" / "rank-1.trace.json"
            worker.parent.mkdir(parents=True)
            worker.write_text(json.dumps(kernel_trace()))
            (worker.parent / "server_args.json").write_text('{"tp_size": 2}')
            for directory in (latest, latest / "frontend"):
                directory.mkdir(exist_ok=True)
                (directory / "frontend.trace.json").write_text('{"traceEvents": []}')
            traces, metadata = common.discover_trace_targets(root, all_traces=False)
            self.assertEqual(traces, [worker])
            self.assertEqual(metadata, {"tp_size": 2})
            worker.unlink()
            with self.assertRaisesRegex(ValueError, "GPU kernels"):
                common.discover_trace_targets(root, all_traces=False)

    def test_probe_failure_retains_json_and_exits_unsuccessfully(self):
        import importlib.util
        path = SCRIPT_DIR / "probe_llm_server.py"
        spec = importlib.util.spec_from_file_location("server_probe", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "probe.json"
            argv = ["probe", "--framework", "sglang", "--url", "http://server", "--requests", "2",
                    "--output", str(result)]
            for response in (RuntimeError("HTTP 500"), {"text": None},
                             {"text": "partial", "meta_info": {"finish_reason": {"type": "abort"}}}):
                with self.subTest(response=response), mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(module, "post_json", side_effect=[{"text": "valid"}, response]), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(module.main(), 1)
                    self.assertFalse(json.loads(result.read_text())["passed"])

    def test_probe_writes_discovery_failure_without_sending_generations(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("server_probe", SCRIPT_DIR / "probe_llm_server.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "discovery.json"
            argv = ["probe", "--framework", "vllm", "--url", "http://server", "--output", str(result)]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(module, "get_json", return_value={"data": []}) as get,
                mock.patch.object(module, "post_json") as post,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(module.main(), 1)
                get.assert_called_once()
                post.assert_not_called()
            report = json.loads(result.read_text())
            self.assertFalse(report["passed"])
            self.assertEqual(report["success"], 0)
            self.assertEqual(report["error_samples"][0]["phase"], "model_discovery")

    def test_openai_endpoint_alone_does_not_identify_vllm(self):
        common = sys.modules["profile_common"]
        for owner, expected in [
            (None, None),
            ("tensorrt_llm", "trtllm"),
            ("vllm", "vllm"),
        ]:
            with (
                self.subTest(owner=owner),
                mock.patch.object(
                    common,
                    "try_get_json",
                    side_effect=[None, {"data": [{"id": "model", "owned_by": owner}]}],
                ),
            ):
                self.assertEqual(
                    common.detect_framework_from_url("http://server"), expected
                )

    def test_staged_capture_returns_only_this_runs_labeled_copies(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory(prefix="old-prefill-") as tmp:
            root = Path(tmp).resolve()
            (root / "old-rank-0.trace.json").write_text('{"traceEvents": []}')
            fixed = root / "worker-rank-0.trace.json"
            rounds = iter(["prefill-new", "decode-new"])

            def post(url, payload=None, **kwargs):
                if url.endswith("/stop_profile"):
                    fixed.write_text(json.dumps(kernel_trace(next(rounds))))

            with (
                mock.patch.object(common, "post_json", side_effect=post),
                mock.patch.object(common, "discover_openai_model", return_value="model"),
                mock.patch.object(common, "send_probe_requests"),
                mock.patch.object(common.time, "sleep"),
            ):
                captured = common.run_profiler(
                    "http://server", str(root), 5, False, False, None,
                    1, "x", 1, 0, framework="trtllm", warmup_steps=0,
                )
            self.assertNotEqual(captured, root)
            selected, _ = common.discover_trace_targets(captured, all_traces=False)
            self.assertEqual([common.parse_stage(p) for p in selected], ["extend", "decode"])
            self.assertEqual(
                [json.loads(p.read_text())["traceEvents"][0]["name"] for p in selected],
                ["prefill-new", "decode-new"],
            )
            self.assertEqual(len(common.discover_trace_files(captured, recursive=True)), 2)
            self.assertTrue(fixed.exists())

    def test_trtllm_rank_selection_prefers_rank_zero(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            for rank in [0, 1]:
                trace = path / f"trtllm-trace-run-rank-{rank}.json"
                trace.write_text(json.dumps(kernel_trace()))
            selected, _ = common.discover_trace_targets(path, all_traces=False)
            self.assertEqual(
                [p.name for p in selected], ["trtllm-trace-run-rank-0.json"]
            )

    def test_tp_zero_selection_keeps_dp_and_pp_zero(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            names = ["run-TP-0-DP-0-PP-0-DECODE.trace.json",
                     "run-TP-0-DP-1-PP-0-DECODE.trace.json",
                     "run-TP-0-DP-0-PP-1-DECODE.trace.json"]
            for index, name in enumerate(names):
                trace = path / name
                trace.write_text(json.dumps(kernel_trace()))
                os.utime(trace, (index + 1, index + 1))
            selected, _ = common.discover_trace_targets(path, all_traces=False)
            self.assertEqual([p.name for p in selected], names[:1])
            all_selected, _ = common.discover_trace_targets(path, all_traces=True)
            self.assertEqual(len(all_selected), 3)

    def test_vllm_rank_suffix_excludes_nonzero_prefill_context_replica(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                root / f"dp0_pp0_tp0_pcp{pcp}_dcp0_ep0.1.pt.trace.json"
                for pcp in (0, 1)
            ]
            for index, path in enumerate(paths):
                path.write_text(json.dumps(kernel_trace()))
                os.utime(path, (index + 1, index + 1))
            traces, _ = common.discover_trace_targets(root, all_traces=False)
            self.assertEqual(traces, [paths[0].resolve()])

    def test_runtime_discovery_excludes_capture_and_viztracer(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["worker.trace.json", "host.viztracer.json",
                         "capture_traces/graph.trace.json",
                         "graph_capture_profile/graph.trace.json"]:
                trace = root / name
                trace.parent.mkdir(parents=True, exist_ok=True)
                trace.write_text(json.dumps(kernel_trace()))
            self.assertEqual(
                [p.name for p in common.discover_trace_files(root, recursive=True)],
                ["worker.trace.json"],
            )

    def test_overlap_uses_recorded_stream_even_when_display_lanes_differ(self):
        for first, second, expected_overlap in (
            ({"stream": 7, "original_stream": 0}, {"stream": 7, "original_stream": 25}, 2),
            ({"stream": 7, "original_stream": 0}, {"stream": 8, "original_stream": 0}, 0),
            ({"stream": 0}, {"cuda_stream": 0}, 0),
        ):
            with self.subTest(first=first, second=second):
                trace = {"traceEvents": [
                    {**duration_event("kernel", "A", 0, 4), "tid": first.get("stream", 2), "args": first},
                    {**duration_event("kernel", "B", 1, 2), "tid": second.get("stream", 3), "args": second},
                ]}
                kernels, _ = self.mod.overlap_helpers.extract_kernel_events(trace, None)
                self.assertEqual(kernels[0].stream, "0")
                timing = self.mod.overlap_helpers.analyze_overlap(kernels)
                self.assertEqual(timing["total_busy_us"], 4)
                self.assertEqual(timing["total_overlap_us"], expected_overlap)

    def test_merged_ranks_keep_stage_and_source_with_the_selected_gpu(self):
        events = []
        for rank, phase in enumerate(("DECODE", "EXTEND")):
            prefix = f"[TP{rank:02d}-EP00]"
            annotation = duration_event("gpu_user_annotation", f"step[{phase} bs=1]", 0, 8 + rank)
            cpu_op = duration_event("cpu_op", f"worker{rank}_op", 1, 2)
            launch = duration_event("cuda_runtime", "cudaLaunchKernel", 2, 1)
            kernel = duration_event("kernel", f"worker{rank}_kernel", 4, 3)
            events.extend([
                dict(annotation, pid=f"{prefix} 0", args={"External id": 9}),
                dict(cpu_op, pid=f"{prefix} 100", args={"External id": 9}),
                dict(launch, pid=f"{prefix} 100", args={"correlation": 42, "External id": 9}),
                dict(kernel, pid=f"{prefix} 0", args={"correlation": 42}),
            ])
        trace = {"traceEvents": events}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "merged.trace.json"
            path.write_text(json.dumps(trace))
            for rank, selector, phase in [(0, None, "decode"), (1, "[TP01-EP00]", "extend")]:
                with self.subTest(rank=rank):
                    kernels, ops, _, launches, _, _ = self.mod.kernel_helpers.extract_trace_data(
                        trace, selector
                    )
                    name = f"worker{rank}_kernel"
                    self.assertEqual([(k.name, k.stage) for k in kernels], [(name, phase)])
                    self.assertEqual([op.name for op in ops], [f"worker{rank}_op"])
                    self.assertEqual([launch.pid for launch in launches], [f"[TP{rank:02d}-EP00] 100"])
                    bundles = self.mod.build_overlap_stage_bundle_map(
                        [path], label_prefix="formal", server_args=None, pid_substring=selector
                    )
                    self.assertEqual(set(bundles), {phase})
                    self.assertEqual([kernel.name for kernel in bundles[phase].events], [name])
                    self.assertEqual(
                        {e["pid"] for e in bundles[phase].raw_events},
                        {f"[TP{rank:02d}-EP00] 100", f"[TP{rank:02d}-EP00] 0"},
                    )
            with self.assertRaisesRegex(ValueError, "TP99"):
                self.mod.main(["--framework", "sglang", "--input", str(path), "--pid-substring", "TP99"])

    def test_annotations_split_real_phases_inside_a_labeled_capture(self):
        names = [
            (
                "execute_9_context_0(sq0sk0sqsq0sqsk0)_generation_9(sq9sk90sqsq9sqsk90)",
                "decode",
            ),
            ("execute_context_2(7)_generation_16(16)", "mixed"),
            ("execute_context_2(7)_generation_0(0)", "extend"),
            ("step[EXTEND bs=2 toks=7]", "extend"),
            ("step[VERIFY bs=2]", "verify"),
            ("step[DRAFT bs=2]", "draft"),
        ]
        events = []
        for index, (annotation, _) in enumerate(names):
            start = 10 * index
            events.append(duration_event("gpu_user_annotation", annotation, start, 5))
            events.append(duration_event("kernel", f"k{index}", start + 1, 1))
        events.append(duration_event("kernel", "outside", 60, 1))
        trace = {"traceEvents": events}
        kernels, *_ = self.mod.kernel_helpers.extract_trace_data(trace)
        overlap, _ = self.mod.overlap_helpers.extract_kernel_events(trace, None)
        expected = {f"k{i}": phase for i, (_, phase) in enumerate(names)}
        expected["outside"] = "decode"
        for grouped in (
            self.mod.kernel_helpers.group_kernels_by_stage(kernels, "decode"),
            self.mod.overlap_helpers.group_events_by_stage(overlap, "decode"),
        ):
            actual = {
                event.name: phase for phase, group in grouped.items() for event in group
            }
            self.assertEqual(actual, expected)
        self.assertIsNone(self.mod.pick_stage_value({"extend": object()}, "decode"))

    def test_matching_capture_supplies_each_stage_when_rounds_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traces = []
            for capture in ("prefill", "decode"):
                events = []
                for index, phase in enumerate(("EXTEND", "DECODE")):
                    start = 10 * index
                    events.append(duration_event("gpu_user_annotation", f"step[{phase} bs=2]", start, 5))
                    events.append(duration_event("kernel", f"{capture}_round_{phase}", start + 1, 1))
                path = root / f"{capture}-TP-0.trace.json"
                path.write_text(json.dumps({"traceEvents": events}))
                traces.append(path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(
                    self.mod.main(["--input", str(root), "--framework", "sglang"]), 0
                )
            self.assertIn("prefill_round_EXTEND", output.getvalue())
            self.assertIn("decode_round_DECODE", output.getvalue())
            self.assertNotIn("decode_round_EXTEND", output.getvalue())
            self.assertNotIn("prefill_round_DECODE", output.getvalue())
            bundles = self.mod.build_overlap_stage_bundle_map(
                traces, label_prefix="test", server_args=None, pid_substring=None
            )
            self.assertEqual(
                {stage: bundle.trace_path for stage, bundle in bundles.items()},
                {"extend": traces[0], "decode": traces[1]},
            )

    def test_sglang_control_rejection_explains_admin_key(self):
        common = sys.modules["profile_common"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(common, "try_get_json", return_value=None),
        ):
            for code in (401, 403, 500):
                failure = common.error.HTTPError(
                    "http://server/start_profile", code, "", {}, None
                )
                with (
                    self.subTest(code=code),
                    mock.patch.object(common.request, "urlopen", side_effect=failure),
                ):
                    expected = (
                        RuntimeError if code in {401, 403} else common.error.HTTPError
                    )
                    with self.assertRaises(expected) as raised:
                        common.run_sglang_profiler(
                            "http://server",
                            tmp,
                            5,
                            False,
                            False,
                            None,
                            common.ProbePlan("x", 1, 0, 1, 0),
                            0,
                        )
                    if code in {401, 403}:
                        self.assertIn("--admin-api-key", str(raised.exception))
                failure.close()

    def test_sglang_declared_v2_fails_before_control_requests(self):
        common = sys.modules["profile_common"]
        with mock.patch.object(common, "resolve_framework", return_value="sglang"), \
             mock.patch.object(common, "run_sglang_profiler") as capture:
            with self.assertRaisesRegex(ValueError, "profiler v1"):
                common.run_profiler(
                    "http://server", None, 5, False, False, "triage",
                    1, "x", 1, 0, sglang_profile_v2=True,
                )
            capture.assert_not_called()

    def test_capture_rejects_escaping_labels_before_contacting_server(self):
        common = sys.modules["profile_common"]
        plan = common.ProbePlan("x", 1, 0, 1, 0)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(common.request, "urlopen") as control:
            for label in ["../run", "/tmp/run", "a\\b", "a\0b", ".."]:
                with self.subTest(label=label):
                    for framework in ["sglang", "tokenspeed", "vllm"]:
                        with self.assertRaisesRegex(ValueError, "Profile labels"):
                            if framework == "sglang":
                                common.run_sglang_profiler(
                                    "http://server", tmp, 5, False, False, label, plan, 0,
                                )
                            else:
                                common.run_remote_profiler(
                                    "http://server", tmp, framework, plan, 0,
                                    profile_prefix=label,
                                )
            control.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_sglang_stage_capture_requires_positive_steps(self):
        common = sys.modules["profile_common"]
        with mock.patch.object(common.request, "urlopen") as control:
            for steps in [None, 0, -1]:
                with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "positive"):
                    common.run_sglang_profiler(
                        "http://server", None, steps, True, False, "run",
                        common.ProbePlan("x", 1, 0, 1, 0), 0,
                    )
            control.assert_not_called()

    def test_sglang_failed_probe_still_stops_capture(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(common, "try_get_json", return_value=None), \
             mock.patch.object(common.request, "urlopen"), \
             mock.patch.object(common, "send_probe_requests", side_effect=RuntimeError("probe failed")), \
             mock.patch.object(common, "stop_remote_profiler") as stop:
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                common.run_sglang_profiler(
                    "http://server", tmp, 5, False, False, "run",
                    common.ProbePlan("x", 1, 1, 1, 0), 0,
                )
            stop.assert_called_once_with("http://server", "sglang")

    def test_sglang_rust_capture_uses_mergeable_profile_id(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            common, "try_get_json", return_value={"frontend": "rust"}
        ), mock.patch.object(common.request, "urlopen") as control, \
             mock.patch.object(common, "wait_for_profiler_artifact", return_value=Path(tmp)):
            common.run_sglang_profiler(
                "http://server", tmp, 5, False, True, "triage-prefill",
                common.ProbePlan("x", 1, 0, 1, 0), 0,
            )
            payload = json.loads(control.call_args.args[0].data)
            self.assertNotIn("profile_prefix", payload)
            self.assertTrue(payload["profile_id"].startswith("triage-prefill-"))
            self.assertIsInstance(payload["num_steps"], int)

    def test_capture_isolates_overwritten_trace_without_moving_server_file(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixed = root / "fixed.trace.json"
            old = root / "old.trace.json"
            fixed.write_text(json.dumps({"traceEvents": []}))
            old.write_text(fixed.read_text())
            payloads = []

            def post(url, payload=None, **kwargs):
                if url.endswith("/start_profile"):
                    payloads.append(payload)
                if url.endswith("/stop_profile"):
                    fixed.write_text(json.dumps(kernel_trace("fresh")))

            with (
                mock.patch.object(common, "post_json", side_effect=post),
                mock.patch.object(
                    common, "discover_openai_model", return_value="model"
                ),
            ):
                captured = common.run_remote_profiler(
                    "http://server",
                    str(root),
                    "trtllm",
                    common.ProbePlan("x", 1, 0, 1, 0),
                    0,
                    stage="decode",
                )
            self.assertEqual(payloads[0]["output_dir"], str(root))
            self.assertEqual(common.parse_stage(captured / fixed.name), "decode")
            self.assertEqual((captured / fixed.name).read_bytes(), fixed.read_bytes())
            self.assertFalse((captured / old.name).exists())
            self.assertTrue(old.exists())

    def test_trtllm_live_payload_uses_native_directory_contract(self):
        common = sys.modules["profile_common"]
        payload = common.build_remote_profiler_start_payload(
            "trtllm", Path("/shared/traces"), None, "decode"
        )
        self.assertEqual(
            payload, {"output_dir": "/shared/traces", "activities": ["CPU", "GPU"]}
        )
        self.assertIsNone(
            common.build_remote_profiler_start_payload(
                "vllm", Path("/shared/traces"), None, "decode"
            )
        )

    def test_vllm_capture_negotiates_session_overrides_without_restarting(self):
        common = sys.modules["profile_common"]
        schema = {
            "paths": {"/start_profile": {"post": {"requestBody": {
                "content": {"application/json": {"schema": {"anyOf": [
                    {"$ref": "#/components/schemas/StartProfileRequest"},
                    {"type": "null"},
                ]}}}
            }}}},
            "components": {"schemas": {"StartProfileRequest": {"properties": {
                "profile_prefix": {}, "max_iterations": {}, "profiler_kwargs": {}
            }}}},
        }
        # Current, old, and OpenAPI-disabled servers all remain usable. A
        # bodyless old endpoint must never be reported as honoring overrides.
        for spec, expected in [
            (schema, {"profile_prefix": "run-decode", "max_iterations": 7}),
            ({"paths": {}}, None),
            (None, None),
        ]:
            with self.subTest(spec=spec), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                payloads = []

                def post(url, payload=None, **kwargs):
                    if url.endswith("/start_profile"):
                        payloads.append(payload)
                    else:
                        (root / "dp0_pp0_tp0.trace.json").write_text(
                            json.dumps(kernel_trace("new"))
                        )

                with (
                    mock.patch.object(common, "try_get_json", return_value=spec),
                    mock.patch.object(common, "discover_openai_model", return_value="model"),
                    mock.patch.object(common, "post_json", side_effect=post),
                ):
                    result = common.run_remote_profiler(
                        "http://server", str(root), "vllm",
                        common.ProbePlan("x", 1, 0, 1, 0), 0,
                        profile_prefix="run", stage="decode", num_steps=7,
                    )
                self.assertEqual(payloads, [expected])
                self.assertEqual(len(common.discover_trace_files(result, recursive=True)), 1)

    def test_vllm_invalid_prefix_fails_before_starting_capture(self):
        common = sys.modules["profile_common"]
        for prefix in ["../run", "中文", "x" * 128]:
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                common.build_remote_profiler_start_payload(
                    "vllm", Path("/shared"), prefix, "decode",
                    frozenset({"profile_prefix"}), 5,
                )

    def test_dsv41_kernel_categories_keep_math_and_communication_distinct(self):
        classify = self.mod.kernel_helpers.classify_kernel
        for name, expected in [
            ("_router_triton_kernel", "router"),
            ("_hc_mix_reduce_sinkhorn_kernel", "hyperconnection"),
            ("void sglang::wo_a_mega::wo_a_kernel", "attention_projection"),
            ("void sglang::moe_finalize_all_reduce_kernel", "communication"),
            ("kernel_cutlass_kernel_flashinfernormkernelsrmsnormRMSNormKernel", "norm"),
            (
                "kernel_cutlass_kernel_flashinferquantizationMxfp8QuantizeKernel",
                "quantize",
            ),
            (
                "kernel_cutlass_kernel_flashinfergemmkernelsdense_blockscaled_gemm_sm100Sm100BlockScaledPersistentDenseGemmKernel",
                "gemm",
            ),
        ]:
            with self.subTest(name=name):
                self.assertEqual(classify(name), expected)

    def test_auto_framework_does_not_guess_sglang(self) -> None:
        profile_common = sys.modules["profile_common"]
        with self.assertRaisesRegex(ValueError, "--framework"):
            profile_common.resolve_framework(
                "auto",
                input_path=Path("/tmp/framework-neutral-trace"),
            )

    def test_mapping_formal_overlap_uses_matching_formal_stage_payload(self) -> None:
        args = self.make_args(
            input=None,
            url=None,
            mapping_input="mapping",
            mapping_url=None,
            formal_input="formal",
            formal_url=None,
            output_dir=None,
            mapping_output_dir=None,
            formal_output_dir=None,
            profile_prefix=None,
            mapping_profile_prefix="mapping-trace",
            formal_profile_prefix="formal-trace",
            pid_substring=None,
            kernel_table_limit=0,
            overlap_table_limit=0,
        )

        mapping_trace = Path("mapping.trace.json")
        formal_extend_trace = Path("formal-extend.trace.json")
        formal_decode_trace = Path("formal-decode.trace.json")
        payloads_seen_by_overlap = []

        def fake_resolve_profile_targets(*, label, **_kwargs):
            if label == "mapping":
                return [mapping_trace], None, "sglang"
            return [formal_extend_trace, formal_decode_trace], None, "sglang"

        def fake_extract_trace_data(_trace, _pid_substring):
            call_index = fake_extract_trace_data.call_count
            fake_extract_trace_data.call_count += 1
            if call_index == 0:
                kernel = KernelStub("k_mapping", "all")
            elif call_index == 1:
                kernel = KernelStub("k_extend", "extend")
            else:
                kernel = KernelStub("k_decode", "decode")
            return [kernel], [], {}, [], None, 100.0

        fake_extract_trace_data.call_count = 0

        def fake_group_kernels_by_stage(kernels, _default_stage):
            return {kernels[0].stage: kernels}

        def fake_build_stage_payload(_site_stats, kernel_categories):
            kernel_name = next(iter(kernel_categories))
            return {"kernels": {kernel_name: {"best_location": kernel_name}}}

        def fake_build_overlap_stage_bundle_map(_traces, **_kwargs):
            return {
                "extend": SimpleNamespace(events=[], raw_events=[], server_args=None),
                "decode": SimpleNamespace(events=[], raw_events=[], server_args=None),
            }

        def fake_merge_source_map_from_kernel_payload(source_map, stage_payload):
            payloads_seen_by_overlap.append(stage_payload)
            return source_map

        with (
            mock.patch.object(
                self.mod, "resolve_profile_targets", fake_resolve_profile_targets
            ),
            mock.patch.object(self.mod, "load_trace_json", return_value={}),
            mock.patch.object(
                self.mod,
                "build_overlap_stage_bundle_map",
                fake_build_overlap_stage_bundle_map,
            ),
            mock.patch.object(
                self.mod.kernel_helpers, "extract_trace_data", fake_extract_trace_data
            ),
            mock.patch.object(
                self.mod.kernel_helpers,
                "group_kernels_by_stage",
                fake_group_kernels_by_stage,
            ),
            mock.patch.object(
                self.mod.kernel_helpers, "build_cpu_op_index", return_value={}
            ),
            mock.patch.object(
                self.mod.kernel_helpers, "build_launch_index", return_value={}
            ),
            mock.patch.object(
                self.mod.kernel_helpers, "aggregate_kernel_sites", return_value={}
            ),
            mock.patch.object(
                self.mod.kernel_helpers, "build_stage_payload", fake_build_stage_payload
            ),
            mock.patch.object(self.mod.kernel_helpers, "aggregate", return_value={}),
            mock.patch.object(
                self.mod.kernel_helpers, "build_kernel_rows", return_value=[]
            ),
            mock.patch.object(
                self.mod.kernel_helpers, "detect_fusion_opportunities", return_value=[]
            ),
            mock.patch.object(
                self.mod.overlap_helpers,
                "analyze_overlap",
                return_value={"total_busy_us": 100.0},
            ),
            mock.patch.object(
                self.mod.overlap_helpers, "aggregate_events", return_value={}
            ),
            mock.patch.object(
                self.mod.overlap_helpers, "build_kernel_source_map", return_value={}
            ),
            mock.patch.object(
                self.mod.overlap_helpers,
                "merge_source_map_from_kernel_payload",
                fake_merge_source_map_from_kernel_payload,
            ),
            mock.patch.object(
                self.mod.overlap_helpers, "build_action_rows", return_value=[]
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(self.mod.run_triage(args), 0)

        self.assertEqual(
            [set(payload["kernels"]) for payload in payloads_seen_by_overlap],
            [{"k_extend"}, {"k_decode"}],
        )

    def test_native_trace_stage_wins_over_session_prefix_and_directory(self):
        common = sys.modules["profile_common"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "prefill-campaign"
            paths = []
            for stage in ("EXTEND", "DECODE"):
                path = root / "decode-run" / f"decode-1777000000.1-TP-0-DP-0-EP-0-{stage}.trace.json.gz"
                path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(path, "wt") as trace:
                    json.dump(kernel_trace(), trace)
                paths.append(path)
            self.assertEqual([common.parse_stage(p) for p in paths], ["extend", "decode"])
            selected, _ = common.discover_trace_targets(root, all_traces=False)
            self.assertEqual(selected, paths)

            for name, expected in [
                ("prefill-1777000000.1-TP-0-DECODE.trace.json.gz", "decode"),
                ("decode-request-DP0-TP0-EXTEND.trace.json.gz", "extend"),
                ("decode-label-TP-0-prefill.trace.json.gz", "extend"),
                ("prefill-label-decode_dp0_pp0_tp0_rank0.123.pt.trace.json.gz", "decode"),
            ]:
                with self.subTest(name=name):
                    self.assertEqual(common.parse_stage(root / name), expected)

    def test_stage_parser_uses_parent_workload_directories(self) -> None:
        self.assertEqual(
            self.mod.parse_stage(Path("/tmp/live_profile/prefill/rank0.trace.json")),
            "extend",
        )
        self.assertEqual(
            self.mod.parse_stage(Path("/tmp/live_profile/decode/rank0.trace.json")),
            "decode",
        )

    def test_live_capture_forwards_stage_separated_workload_args(self) -> None:
        args = self.make_args(
            num_steps=7,
            probe_prompt="legacy prompt",
            probe_requests=1,
            profile_workload="both",
            prefill_input_len=1234,
            decode_output_len=321,
        )
        target_dir = Path("/tmp/stage-split-profile")
        captured = {}

        def fake_run_profiler(**kwargs):
            captured.update(kwargs)
            return target_dir

        with (
            mock.patch.object(self.mod, "run_profiler", fake_run_profiler),
            mock.patch.object(
                self.mod,
                "discover_trace_targets",
                return_value=([target_dir / "prefill" / "rank0.trace.json"], None),
            ),
        ):
            traces, _server_args, framework = self.mod.resolve_profile_targets(
                label="input",
                input_path=None,
                url="http://127.0.0.1:30000",
                output_dir=str(target_dir),
                profile_prefix="triage",
                args=args,
            )

        self.assertEqual(framework, "sglang")
        self.assertEqual(traces, [target_dir / "prefill" / "rank0.trace.json"])
        self.assertEqual(captured["profile_workload"], "both")
        self.assertEqual(captured["prefill_input_len"], 1234)
        self.assertEqual(captured["decode_output_len"], 321)
        self.assertEqual(captured["warmup_steps"], 10)

    def test_sglang_stage_workload_warms_up_and_adds_guard_step(self) -> None:
        profile_common = sys.modules["profile_common"]
        calls = []

        def fake_run_sglang_profiler(**kwargs):
            calls.append(kwargs)
            path = Path(kwargs["output_dir"])
            path.mkdir(parents=True)
            (path / "TP-0.trace.json").write_text('{"traceEvents": []}')
            return Path(kwargs["output_dir"])

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(
                profile_common, "run_sglang_profiler", fake_run_sglang_profiler
            ),
        ):
            old = Path(tmpdir) / "prefill" / "old.trace.json"
            old.parent.mkdir()
            old.write_text('{"traceEvents": []}')
            result = profile_common.run_profiler(
                url="http://127.0.0.1:30000",
                output_dir=tmpdir,
                num_steps=7,
                profile_by_stage=True,
                merge_profiles=False,
                profile_prefix="triage",
                probe_requests=1,
                probe_prompt="legacy prompt",
                probe_max_new_tokens=None,
                probe_delay=0.0,
                warmup_steps=10,
                framework="sglang",
                profile_workload="both",
                prefill_input_len=1234,
                prefill_output_len=1,
                decode_input_len=1,
                decode_output_len=321,
            )
            self.assertEqual(result.parent, Path(tmpdir).resolve())
            self.assertEqual(len(profile_common.discover_trace_files(result, recursive=True)), 2)
            self.assertTrue(old.exists())
            self.assertNotIn(old, profile_common.discover_trace_files(result, recursive=True))

        self.assertEqual([call["num_steps"] for call in calls], [8, 8])
        self.assertEqual([call["profile_by_stage"] for call in calls], [False, False])
        prefill_plan, decode_plan = [call["probe_plan"] for call in calls]
        self.assertEqual(prefill_plan.capture_requests, 7)
        self.assertEqual(prefill_plan.warmup_requests, 10)
        self.assertEqual(prefill_plan.capture_max_new_tokens, 1)
        self.assertEqual(decode_plan.capture_requests, 1)
        self.assertEqual(decode_plan.warmup_requests, 1)
        self.assertEqual(decode_plan.warmup_max_new_tokens, 10)
        self.assertEqual(decode_plan.capture_max_new_tokens, 321)

    def test_probe_requests_vary_prompt_prefix_to_avoid_prefix_cache(self) -> None:
        profile_common = sys.modules["profile_common"]
        calls = []

        def fake_send_probe_request(**kwargs):
            calls.append(kwargs)

        with mock.patch.object(
            profile_common, "send_probe_request", fake_send_probe_request
        ):
            profile_common.send_probe_requests(
                url="http://127.0.0.1:30000",
                prompt="profile profile profile",
                max_new_tokens=1,
                request_count=3,
                framework="sglang",
                sampling_seed_offset=10,
            )

        prompts = [call["prompt"] for call in calls]
        self.assertEqual(len(prompts), 3)
        self.assertEqual(len(set(prompts)), 3)
        self.assertEqual([call["sampling_seed"] for call in calls], [10, 11, 12])
        self.assertEqual(
            prompts,
            [
                "profile_probe_10 profile profile",
                "profile_probe_11 profile profile",
                "profile_probe_12 profile profile",
            ],
        )

    def test_omni_source_roots_normalize_to_their_own_prefix(self) -> None:
        profile_common = sys.modules["profile_common"]
        for path, expected in (
            (
                "/work/sglang-omni/sglang_omni/models/qwen3_omni.py",
                "sglang_omni/models/qwen3_omni.py",
            ),
            (
                "/work/sglang-omni/sglang_omni_router/dispatch.py",
                "sglang_omni_router/dispatch.py",
            ),
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    profile_common.normalize_repo_relative_path(path), expected
                )

    def test_omni_source_roots_win_the_kernel_source_ladder(self) -> None:
        kernel = self.mod.kernel_helpers
        omni_frame = "/work/sglang-omni/sglang_omni/models/qwen3_omni.py(214): forward"
        torch_frame = (
            "/usr/lib/python3.11/site-packages/torch/nn/modules/"
            "linear.py(125): forward"
        )
        omni = kernel.normalize_source_location(omni_frame)
        self.assertTrue(kernel.is_preferred_source_location(omni))
        self.assertGreater(
            kernel.source_location_priority(omni),
            kernel.source_location_priority(
                kernel.normalize_source_location(torch_frame)
            ),
        )
        self.assertGreater(
            kernel.frame_priority(omni_frame), kernel.frame_priority(torch_frame)
        )

    def test_omni_source_roots_win_the_overlap_scope_ladder(self) -> None:
        overlap = self.mod.overlap_helpers
        omni = overlap.canonicalize_python_scope_name(
            "/work/sglang-omni/sglang_omni/models/qwen3_omni.py(214): forward"
        )
        torch_scope = overlap.canonicalize_python_scope_name(
            "/usr/lib/python3.11/site-packages/torch/nn/modules/"
            "linear.py(125): forward"
        )
        self.assertGreater(
            overlap.source_scope_priority(omni),
            overlap.source_scope_priority(torch_scope),
        )
        self.assertEqual(overlap.choose_best_scope((omni, torch_scope)), omni)

    def test_overlap_scope_prefers_model_code_over_the_torch_runtime(self) -> None:
        overlap = self.mod.overlap_helpers
        torch_scope = overlap.canonicalize_python_scope_name(
            "/usr/lib/python3.11/site-packages/torch/nn/modules/"
            "linear.py(125): forward"
        )
        for frame in (
            "/usr/lib/python3.11/site-packages/transformers/models/whisper/"
            "modeling_whisper.py(310): forward",
            "/usr/lib/python3.11/site-packages/torchaudio/functional/"
            "filtering.py(90): lfilter",
        ):
            with self.subTest(frame=frame):
                owner = overlap.canonicalize_python_scope_name(frame)
                self.assertGreater(
                    overlap.source_scope_priority(owner),
                    overlap.source_scope_priority(torch_scope),
                )
                self.assertEqual(overlap.choose_best_scope((owner, torch_scope)), owner)

    def test_overlap_scope_keeps_an_all_torch_chain_usable(self) -> None:
        overlap = self.mod.overlap_helpers
        chain = tuple(
            overlap.canonicalize_python_scope_name(frame)
            for frame in (
                "/usr/lib/python3.11/site-packages/torch/nn/modules/"
                "linear.py(125): forward",
                "/usr/lib/python3.11/site-packages/torch/functional.py(650): einsum",
            )
        )
        best = overlap.choose_best_scope(chain)
        self.assertIn(best, chain)
        self.assertGreater(overlap.source_scope_priority(best), 0)

    def make_kernel_row(
        self,
        name: str,
        total_us: float,
        location: str = "unresolved",
        cpu_op: str = "-",
        category: str | None = None,
    ):
        kernel = self.mod.kernel_helpers
        return kernel.KernelRow(
            name=name,
            category=category or kernel.classify_kernel(name),
            aggregate=kernel.Aggregate(total_us=total_us, count=1, max_us=total_us),
            location=location,
            cpu_op=cpu_op,
            entry=None,
        )

    def test_unquantized_call_sites_and_kernels_do_not_match_quant_rules(self) -> None:
        kernel = self.mod.kernel_helpers
        self.assertEqual(kernel.classify_kernel("unquantized_copy_kernel"), "memory")
        self.assertEqual(
            kernel.classify_kernel("unquantized_fp8_copy_kernel"), "memory"
        )
        self.assertEqual(kernel.classify_kernel("unquantized_fp8_op_kernel"), "other")
        self.assertEqual(kernel.classify_kernel("unquant_custom_op_kernel"), "other")
        self.assertEqual(kernel.classify_kernel("_run_quant_kernel"), "quantize")
        cases = (
            (
                "sglang_dense_bf16_multimodal",
                "sglang",
                [
                    self.make_kernel_row(
                        "void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm>",
                        600.0,
                        "python/sglang/multimodal_gen/runtime/layers/linear.py:245 apply_unquantized_linear",
                        "aten::mm",
                    ),
                    self.make_kernel_row(
                        "silu_and_mul_kernel",
                        20.0,
                        "python/sglang/srt/layers/activation.py:42 forward",
                        "sglang::silu_and_mul",
                    ),
                ],
                {"Fused activation-and-mul (SwiGLU / GeGLU)"},
            ),
            (
                "sglang_dense_bf16_srt_unquant_module",
                "sglang",
                [
                    self.make_kernel_row(
                        "nvjet_bf16_gemm",
                        700.0,
                        "python/sglang/srt/layers/quantization/unquant.py:145 apply",
                        "aten::mm",
                    ),
                    self.make_kernel_row(
                        "_silu_mul_kernel",
                        30.0,
                        "python/sglang/kernels/ops/activation/activation.py:133 forward",
                    ),
                ],
                set(),
            ),
            (
                "vllm_dense_bf16_unquantized_linear",
                "vllm",
                [
                    self.make_kernel_row(
                        "cutlass_bf16_gemm",
                        500.0,
                        "vllm/model_executor/layers/linear.py:210 UnquantizedLinearMethod.apply",
                        "vllm::rocm_unquantized_gemm",
                    ),
                    self.make_kernel_row(
                        "flash_attn_fwd_kernel",
                        250.0,
                        "vllm/v1/attention/backends/flash_attn.py:180 forward",
                    ),
                    self.make_kernel_row(
                        "rmsnorm_kernel",
                        40.0,
                        "vllm/model_executor/layers/layernorm.py:90 forward",
                    ),
                    self.make_kernel_row(
                        "_silu_kernel",
                        30.0,
                        "vllm/model_executor/layers/activation.py:60 forward",
                    ),
                ],
                set(),
            ),
            (
                "vllm_unquantized_fp8_copy",
                "vllm",
                [
                    self.make_kernel_row(
                        "unquantized_fp8_copy_kernel",
                        50.0,
                        "vllm/v1/worker/gpu_input_batch.py:120 copy_fp8",
                    ),
                    self.make_kernel_row(
                        "_silu_kernel",
                        30.0,
                        "vllm/model_executor/layers/activation.py:60 forward",
                    ),
                ],
                set(),
            ),
            (
                "bf16_unquantized_routed_moe",
                "sglang",
                [
                    self.make_kernel_row(
                        "flashinfer_trtllm_unquant_routed_moe_apply",
                        600.0,
                        "python/sglang/srt/layers/quantization/unquant.py:310 UnquantizedFusedMoEMethod.apply",
                    ),
                    self.make_kernel_row(
                        "_silu_kernel",
                        30.0,
                        "python/sglang/srt/layers/moe/ep_moe/token_dispatcher.py:80 forward",
                    ),
                ],
                set(),
            ),
        )
        for label, framework, rows, expected in cases:
            with self.subTest(label=label):
                found = {
                    it.pattern
                    for it in kernel.detect_fusion_opportunities(
                        rows,
                        sum(r.total_us for r in rows),
                        server_args=None,
                        framework=framework,
                    )
                }
                self.assertEqual(found, expected)

    def test_cache_dtype_enum_value_controls_quantization_evidence(self) -> None:
        kernel = self.mod.kernel_helpers
        norm = self.make_kernel_row("rmsnorm_kernel", 20)
        for suffix, is_fp8 in (
            ("(vllm::Fp8KVCacheDataType)0", False),
            ("vllm::Fp8KVCacheDataType::kAuto", False),
            ("(vllm::Fp8KVCacheDataType)1", True),
            ("(vllm::Fp8KVCacheDataType)2", True),
            ("vllm::Fp8KVCacheDataType::kFp8E4M3", True),
            ("vllm::Fp8KVCacheDataType::kFp8E5M2", True),
        ):
            with self.subTest(suffix=suffix):
                name = f"vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, {suffix}>"
                row = self.make_kernel_row(name, 100)
                self.assertEqual(row.category == "quantize", is_fp8)
                self.assertEqual(kernel.row_matches(row, "fp8"), is_fp8)
                found = kernel.detect_fusion_opportunities(
                    [norm, row], 120, None, "vllm"
                )
                self.assertEqual(
                    "vLLM-origin RMSNorm + Quantization"
                    in {item.pattern for item in found},
                    is_fp8,
                )

    def test_negated_method_does_not_hide_independent_quantization(self) -> None:
        kernel = self.mod.kernel_helpers
        source = "sglang/srt/layers/quantization/unquant.py:1096 UnquantizedLinearMethod.apply"
        for symbol, op, needle in (
            ("vllm::convert_fp8_kernel", "aten::_to_copy", "fp8"),
            ("elementwise_kernel", "vllm::scaled_fp8", "fp8"),
            ("dequantize_kernel", "aten::mul", "quant"),
            ("requantize_kernel", "aten::mul", "quant"),
        ):
            with self.subTest(symbol=symbol, op=op):
                row = self.make_kernel_row(symbol, 50, source, op)
                self.assertTrue(kernel.row_matches(row, needle))
        for site in (
            "sglang/srt/hardware_backend/npu/quantization/moe_methods.py:1240 NPUUnquantMoEMethod.apply",
            "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
        ):
            with self.subTest(site=site):
                self.assertFalse(
                    kernel.row_matches(
                        self.make_kernel_row("grouped_mm", 40, site), "quant"
                    )
                )
        for symbol in ("runQuant", "RUNQUANT_KERNEL"):
            self.assertTrue(
                kernel.row_matches(self.make_kernel_row(symbol, 20), "quant")
            )

    def test_fusion_share_threshold_can_show_a_rare_verified_launch(self):
        events = [
            duration_event("kernel", "gemm", 0, 999),
            duration_event("kernel", "_qwen4_varlen_conv_kernel", 1000, 1),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rare-EXTEND.trace.json"
            path.write_text(json.dumps({"traceEvents": events}))
            for extra, matched in [([], False), (["--min-fusion-share-pct", "0"], True)]:
                with self.subTest(extra=extra), contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(self.mod.main(["--framework", "sglang", "--input", str(path), *extra]), 0)
                    self.assertEqual("Qwen4 packed PLE prefill convolution" in out.getvalue(), matched)
                    if matched:
                        self.assertIn("_qwen4_varlen_conv_kernel (0.1%)", out.getvalue())

    def test_qwen4_packed_prefill_requires_the_convolution_launch(self):
        detect = self.mod.kernel_helpers.detect_fusion_opportunities
        pattern = "Qwen4 packed PLE prefill convolution"
        launch = self.make_kernel_row("_qwen4_varlen_conv_kernel", 10)
        # A host stack may name a different fusion. The actual GPU launch wins
        # even when the matching generic rule is registered first.
        overlap = self.make_kernel_row(
            launch.name, 10, "model.py:123 fused_add_rmsnorm"
        )
        result = detect([overlap], 10, None, framework="sglang")
        self.assertNotIn("Fused residual add + RMSNorm", [r.pattern for r in result])
        self.assertEqual([r.status for r in result if r.pattern == pattern], ["mainline direct"])
        for row in [
            self.make_kernel_row("_qwen4_varlen_state_writeback_kernel", 10),
            self.make_kernel_row("_qwen4_varlen_conv_kernel_wrapper", 10),
            self.make_kernel_row("aten::silu", 10, "qwen4_exp.py:50 _qwen4_varlen_conv_kernel"),
        ]:
            with self.subTest(name=row.name):
                self.assertNotIn(pattern, [r.pattern for r in detect([row], 10, None, framework="sglang")])
        self.assertNotIn(pattern, [r.pattern for r in detect([launch], 10, None, framework="vllm")])

    def test_moe_fusion_rules_require_moe_evidence_without_blocking_sibling_moe_rules(
        self,
    ) -> None:
        kernel = self.mod.kernel_helpers
        dense_quant_sglang_rows = [
            self.make_kernel_row(
                "void tensorrt_llm::kernels::quantize_with_block_size",
                30.0,
                "python/sglang/srt/layers/quantization/modelopt_quant.py:2122 apply",
            ),
            self.make_kernel_row(
                "fused_sigmoid_gating_delta_rule_update_kernel",
                50.0,
                "sglang_omni_router/dispatch.py:42 forward",
            ),
            self.make_kernel_row(
                "_silu_kernel",
                20.0,
                "python/sglang/srt/layers/activation.py:55 forward",
            ),
            self.make_kernel_row(
                "residual_gate_add_broadcast_kernel",
                25.0,
                "python/sglang/kernels/kda_kernels/residual_gate_add_jit.py:173 residual_gate_add",
            ),
            self.make_kernel_row(
                "sampling_topk_softmax_kernel",
                15.0,
                "python/sglang/srt/layers/sampler.py:120 forward",
            ),
            self.make_kernel_row(
                "cutlass_grouped_mm_kernel",
                180.0,
                "python/sglang/srt/lora/triton_ops/grouped_mm.py:88 forward",
                "aten::_grouped_mm",
            ),
        ]
        dense_found = {
            it.pattern
            for it in kernel.detect_fusion_opportunities(
                dense_quant_sglang_rows,
                1000.0,
                server_args={"model_path": "Qwen/Qwen3.5-27B"},
                framework="sglang",
            )
        }
        self.assertTrue(all("MoE" not in p for p in dense_found))
        self.assertNotIn(
            "Qwen-style shared-expert append into routed top-k output", dense_found
        )

        dense_quant_vllm_rows = [
            self.make_kernel_row(
                "cutlass_gemm_kernel",
                500.0,
                "vllm/model_executor/models/llama.py:140 gate_up_proj",
            ),
            self.make_kernel_row(
                "_silu_kernel",
                25.0,
                "vllm/model_executor/layers/activation.py:60 forward",
            ),
            self.make_kernel_row(
                "per_token_quant_fp8_kernel",
                25.0,
                "vllm/model_executor/layers/quantization/fp8.py:190 apply",
            ),
        ]
        vllm_dense_found = {
            it.pattern
            for it in kernel.detect_fusion_opportunities(
                dense_quant_vllm_rows, 1000.0, server_args=None, framework="vllm"
            )
        }
        self.assertIn("vLLM-origin SiLU+Mul + Quantization", vllm_dense_found)
        self.assertNotIn("vLLM-origin DSV3 router GEMM", vllm_dense_found)

        moe_quant_rows = [
            self.make_kernel_row(
                "fused_moe_kernel",
                500.0,
                "python/sglang/srt/layers/moe/fused_moe_triton/fused_moe.py:210 forward",
            ),
            self.make_kernel_row(
                "ncclDevKernel_AllReduce_Sum_bf16",
                120.0,
                "python/sglang/srt/distributed/communication_op.py:60 tensor_model_parallel_all_reduce",
            ),
            self.make_kernel_row(
                "_silu_kernel",
                20.0,
                "python/sglang/srt/layers/activation.py:55 forward",
            ),
            self.make_kernel_row(
                "_per_token_quant_fp8_kernel",
                25.0,
                "python/sglang/srt/layers/quantization/fp8_kernel.py:110 per_token_group_quant_fp8",
            ),
        ]
        moe_opps = {
            it.pattern: it
            for it in kernel.detect_fusion_opportunities(
                moe_quant_rows, 1000.0, server_args={"tp_size": 2}, framework="sglang"
            )
        }
        self.assertIn("Fused MoE activation + quant / re-quant", moe_opps)
        self.assertIn("Fused MoE sum + all-reduce", moe_opps)
        self.assertAlmostEqual(
            moe_opps["Fused MoE activation + quant / re-quant"].related_us, 45.0
        )

    def test_known_moe_router_dispatch_is_sufficient_in_a_short_capture(self) -> None:
        kernel = self.mod.kernel_helpers
        for symbol in ("fused_topk_deepseek", "aiter_fused_topk"):
            with self.subTest(symbol=symbol):
                rows = [self.make_kernel_row(symbol, 20.0)]
                matches = kernel.detect_fusion_opportunities(rows, 20.0, None, "sglang")
                self.assertTrue(
                    any(
                        item.pattern == "Fused MoE grouped-topk / gate kernels"
                        and item.has_active_match
                        for item in matches
                    )
                )

    def test_model_specific_router_rule_checks_the_checkpoint_name(self) -> None:
        kernel = self.mod.kernel_helpers
        rows = [
            self.make_kernel_row("dense_gate", 10),
            self.make_kernel_row("cutlass_gemm", 10),
        ]
        for model, expected in (
            ("/mnt/gpt-oss-bench/Qwen2.5-7B", False),
            ("/cache/models--openai--gpt-oss-20b/snapshots/abc123", True),
        ):
            with self.subTest(model=model):
                matches = kernel.detect_fusion_opportunities(
                    rows, 20, {"model_path": model}, "vllm"
                )
                patterns = {match.pattern for match in matches}
                self.assertEqual("vLLM-origin GPT-OSS router GEMM" in patterns, expected)

    def test_moe_model_hint_uses_the_checkpoint_name(self) -> None:
        kernel = self.mod.kernel_helpers
        rows = [
            self.make_kernel_row("swiglu_quant", 20.0),
            self.make_kernel_row("residual_gate_add", 20.0),
            self.make_kernel_row("sampling_topk_softmax", 20.0),
            self.make_kernel_row("fuse_sum_all_reduce", 20.0),
        ]
        for model, expect_moe in (
            ("/mnt/moe-bench/Qwen3-8B", False),
            ("Mixtral-Lab/Qwen3-8B", False),
            ("/cache/models--MoE-Lab--Qwen3-8B/snapshots/abc123", False),
            ("mistralai/Mixtral-8x7B-Instruct-v0.1", True),
            ("/cache/models--vendor--Text-MoE/snapshots/abc123", True),
        ):
            with self.subTest(model=model):
                matches = kernel.detect_fusion_opportunities(
                    rows, 80.0, {"model_path": model, "tp_size": 2}, "sglang"
                )
                moe = {item.pattern for item in matches if "MoE" in item.pattern}
                if expect_moe:
                    self.assertIn("Fused MoE activation + quant / re-quant", moe)
                    self.assertIn("Fused MoE sum + all-reduce", moe)
                else:
                    self.assertEqual(moe, set())


if __name__ == "__main__":
    unittest.main()


def test_qwen_kineto_framework_range_and_model_kernels():
    module = load_module()
    import profile_common
    events = [{"cat":"cpu_op","name":"aten::slice"}] * 400
    events += [{"cat":"user_annotation","name":"sglang.vlm.language_model_prefill"}]
    assert profile_common.detect_framework_from_trace({"traceEvents":events}) == "sglang"
    for name, category in [
        ("void sglang::grouped_gemma_rmsnorm_kernel<2048l, true>", "norm"),
        ("void sglang::hc_combine_kernel<4l, 2048l>", "hyperconnection"),
        ("void moe::dev::routing::routingCustom::routingIndicesClusterKernel<x>", "router"),
        ("_sparse_gqa_chunk_prefill", "attention"),
    ]:
        assert module.kernel_helpers.classify_kernel(name) == category
