from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "llm-serving-auto-benchmark"
    / "scripts"
    / "compare_benchmark_results.py"
)


def load_module(script=SCRIPT):
    spec = importlib.util.spec_from_file_location(script.stem, script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CompareBenchmarkResultsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module()

    def test_scenario_winner_prefers_successful_sla_passing_rows(self) -> None:
        rows = [
            {
                "framework": "sglang",
                "candidate_id": "sglang-fast-fail",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": False},
                "metrics": {
                    "request_throughput": 99,
                    "output_token_throughput": 990,
                    "mean_ttft_ms": 1,
                    "mean_tpot_ms": 1,
                    "p99_ttft_ms": 1,
                    "p99_tpot_ms": 1,
                },
                "hardware": {"gpu_count": 1},
            },
            {
                "framework": "sglang",
                "candidate_id": "sglang-startup-fail",
                "status": "failed",
                "failure_reason": "server did not become ready",
                "workload": {"scenario": "startup"},
                "sla": {"passed": False},
                "metrics": {},
                "hardware": {"gpu_count": 1},
            },
            {
                "framework": "sglang",
                "candidate_id": "sglang-steady",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 10,
                    "output_token_throughput": 100,
                    "mean_ttft_ms": 50,
                    "mean_tpot_ms": 5,
                    "p99_ttft_ms": 50,
                    "p99_tpot_ms": 5,
                },
                "hardware": {"gpu_count": 1},
            },
            {
                "framework": "vllm",
                "candidate_id": "vllm-best",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 12,
                    "output_token_throughput": 90,
                    "mean_ttft_ms": 60,
                    "mean_tpot_ms": 6,
                    "p99_ttft_ms": 60,
                    "p99_tpot_ms": 6,
                },
                "hardware": {"gpu_count": 1},
            },
        ]

        winners = self.mod.best_by_framework_and_scenario(rows)
        self.assertEqual(
            [row["candidate_id"] for row in winners],
            ["vllm-best", "sglang-steady"],
        )

        summary = self.mod.render_markdown(rows)
        self.assertIn("sglang-fast-fail", summary)
        self.assertIn("sglang-startup-fail", summary)
        self.assertIn("Best Commands By Framework", summary)
        self.assertIn("Cross-Framework Best Comparison", summary)
        self.assertNotIn("Overall Winner", summary)
        self.assertNotIn("Best Per Framework", summary)
        winner_tables, excluded = summary.split("## Candidates Excluded From Ranking")
        self.assertNotIn("| startup |", winner_tables)
        self.assertIn("| startup | sglang-startup-fail |", excluded)
        self.assertIn("records tried configs that were not selected", summary)

    def test_load_rows_rejects_non_object_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text("[1, 2, 3]\n", encoding="utf-8")

            with self.assertRaises(SystemExit):
                self.mod.load_rows(path)

    def test_writes_csv_with_failed_reason(self) -> None:
        rows = [
            {
                "framework": "trtllm",
                "candidate_id": "trt-c1",
                "status": "failed",
                "failure_reason": "server exited",
                "sla": {"passed": False},
                "metrics": {},
                "hardware": {"gpu_count": 1},
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            self.mod.write_csv(path, rows)
            text = path.read_text(encoding="utf-8")

        self.assertIn("trt-c1", text)
        self.assertIn("server exited", text)
        self.assertIn("mean_ttft_ms", text)
        self.assertIn("mean_tpot_ms", text)
        self.assertNotIn("mmlu_accuracy", text)
        self.assertNotIn("gsm8k_accuracy", text)

    def test_failed_candidate_table_escapes_markdown_cells(self) -> None:
        rows = [
            {
                "framework": "trt|llm",
                "candidate_id": "trt|bad",
                "status": "failed|startup",
                "failure_reason": "server | exited",
                "sla": {"passed": False},
                "metrics": {},
                "hardware": {"gpu_count": 1},
            }
        ]

        summary = self.mod.render_markdown(rows)

        self.assertIn("trt\\|llm", summary)
        self.assertIn("trt\\|bad", summary)
        self.assertIn("failed\\|startup", summary)
        self.assertIn("server \\| exited", summary)

    def test_renders_scenario_tables(self) -> None:
        rows = [
            {
                "framework": "sglang",
                "candidate_id": "sglang-c1",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 10,
                    "output_token_throughput": 100,
                    "mean_ttft_ms": 80,
                    "mean_tpot_ms": 6,
                    "p99_ttft_ms": 80,
                    "p99_tpot_ms": 6,
                    "success_rate": 1.0,
                },
                "hardware": {"gpu_count": 1},
                "server_command": "python -m sglang.launch_server --model-path m",
            },
            {
                "framework": "vllm",
                "candidate_id": "vllm-c1",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 12,
                    "output_token_throughput": 90,
                    "mean_ttft_ms": 85,
                    "mean_tpot_ms": 7,
                    "p99_ttft_ms": 85,
                    "p99_tpot_ms": 7,
                },
                "hardware": {"gpu_count": 1},
                "server_command": "vllm serve m",
            },
            {
                "framework": "sglang",
                "candidate_id": "sglang-c2",
                "status": "ok",
                "workload": {"scenario": "summarization"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 8,
                    "output_token_throughput": 140,
                    "mean_ttft_ms": 120,
                    "mean_tpot_ms": 8,
                    "p99_ttft_ms": 120,
                    "p99_tpot_ms": 8,
                },
                "hardware": {"gpu_count": 1},
                "server_command": "python -m sglang.launch_server --model-path m --long",
            },
        ]

        scenario_winners = self.mod.best_by_framework_and_scenario(rows)
        self.assertEqual(
            {
                (row["framework"], row["workload"]["scenario"])
                for row in scenario_winners
            },
            {("sglang", "chat"), ("vllm", "chat"), ("sglang", "summarization")},
        )

        summary = self.mod.render_markdown(rows)
        self.assertIn("### `sglang`", summary)
        self.assertIn("| chat | sglang-c1", summary)
        self.assertIn("| summarization | sglang-c2", summary)
        self.assertNotIn("Overall Winner", summary)
        self.assertNotIn("Best Per Framework", summary)
        self.assertNotIn("Accuracy Of Selected Deployment Commands", summary)
        self.assertNotIn("MMLU", summary)
        self.assertNotIn("GSM8K", summary)
        self.assertIn("P50 TTFT ms", summary)
        self.assertIn("P50 TPOT ms", summary)
        self.assertNotIn("Mean TTFT ms", summary)
        self.assertNotIn("Mean TPOT ms", summary)
        self.assertNotIn("P99 TTFT ms", summary)
        self.assertNotIn("P99 TPOT ms", summary)

    def test_ranking_prefers_lower_mean_ttft_over_lower_p99_ttft(self) -> None:
        rows = [
            {
                "framework": "sglang",
                "candidate_id": "sglang-lower-mean",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 10,
                    "output_token_throughput": 100,
                    "mean_ttft_ms": 40,
                    "mean_tpot_ms": 5,
                    "p99_ttft_ms": 200,
                    "p99_tpot_ms": 5,
                },
                "hardware": {"gpu_count": 1},
            },
            {
                "framework": "sglang",
                "candidate_id": "sglang-lower-p99",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 10,
                    "output_token_throughput": 100,
                    "mean_ttft_ms": 50,
                    "mean_tpot_ms": 5,
                    "p99_ttft_ms": 100,
                    "p99_tpot_ms": 5,
                },
                "hardware": {"gpu_count": 1},
            },
        ]

        winners = self.mod.best_by_framework_and_scenario(rows)
        self.assertEqual([row["candidate_id"] for row in winners], ["sglang-lower-mean"])

    def test_ranking_prefers_lower_mean_tpot_over_lower_p99_tpot(self) -> None:
        rows = [
            {
                "framework": "sglang",
                "candidate_id": "sglang-lower-mean-tpot",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 10,
                    "output_token_throughput": 100,
                    "mean_ttft_ms": 40,
                    "mean_tpot_ms": 5,
                    "p99_ttft_ms": 100,
                    "p99_tpot_ms": 20,
                },
                "hardware": {"gpu_count": 1},
            },
            {
                "framework": "sglang",
                "candidate_id": "sglang-lower-p99-tpot",
                "status": "ok",
                "workload": {"scenario": "chat"},
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 10,
                    "output_token_throughput": 100,
                    "mean_ttft_ms": 40,
                    "mean_tpot_ms": 6,
                    "p99_ttft_ms": 100,
                    "p99_tpot_ms": 10,
                },
                "hardware": {"gpu_count": 1},
            },
        ]

        winners = self.mod.best_by_framework_and_scenario(rows)
        self.assertEqual(
            [row["candidate_id"] for row in winners], ["sglang-lower-mean-tpot"]
        )

    def test_rechecks_supplied_limits_and_excludes_diagnostic_runs(self) -> None:
        base = {
            "framework": "vllm", "status": "ok",
            "sla": {"passed": True, "max_p50_ttft_ms": 10, "min_success_rate": 0.99},
            "metrics": {"request_throughput": 10, "p50_ttft_ms": 10, "success_rate": 0.99},
        }
        clean = dict(base, candidate_id="clean", artifacts={"profile": "trace.json"})
        rows = [clean]
        for name, fields, reason in (
            ("profile-run", {"measurement_kind": "profile"}, "measurement_kind=profile"),
            ("startup-probe", {"measurement_kind": "smoke"}, "measurement_kind=smoke"),
            ("wrong-endpoint", {"normalization": {"same_endpoint": False}}, "same_endpoint"),
            ("e2e-miss", {"sla": {"passed": True, "max_p50_e2e_ms": 100}, "metrics": {"p50_e2e_ms": 900}}, "violates max_p50_e2e_ms"),
            ("latency-miss", {"metrics": {"p50_ttft_ms": 11}}, "violates max_p50_ttft_ms"),
            ("mean-only", {"metrics": {"p50_ttft_ms": None, "mean_ttft_ms": 1}}, "Missing or invalid"),
            ("missing-success", {"metrics": {"success_rate": None}}, "Missing or invalid"),
            ("percent-success", {"metrics": {"success_rate": 99.9}}, "Missing or invalid"),
            ("nonfinite-latency", {"metrics": {"p50_ttft_ms": "NaN"}}, "Missing or invalid"),
        ):
            row = dict(base, candidate_id=name, **{k: v for k, v in fields.items() if k != "metrics"})
            row["metrics"] = {**base["metrics"], "request_throughput": 999, **fields.get("metrics", {})}
            rows.append(row)
            self.assertIn(reason, self.mod._exclusion_reason(row))
        self.assertEqual(self.mod.best_by_framework_and_scenario(rows), [clean])
        self.assertEqual(self.mod.best_by_framework_and_scenario(rows[1:]), [])
        self.assertEqual(self.mod.best_by_framework_and_scenario([{"status": "ok", "sla": {"passed": True}}]), [])
        report = self.mod.render_markdown(rows[1:])
        for row in rows[1:]:
            self.assertIn(row["candidate_id"], report)

    def test_streaming_interval_is_an_independent_gate(self):
        for stat in ("p50", "p99"):
            row = {"framework": "sglang", "status": "ok", "workload": {"streaming": True},
                   "sla": {"passed": True, f"max_{stat}_itl_ms": 50},
                   "metrics": {"request_throughput": 42, "p50_tpot_ms": 6}}
            for interval, ok in ((None, False), (80, False), (50, True)):
                row["metrics"][f"{stat}_itl_ms"] = interval
                self.assertEqual(bool(self.mod.best_by_framework_and_scenario([row])), ok)
            for invalid in (False, None, 0, 1, "false", "true"):
                row["workload"]["streaming"] = invalid
                self.assertEqual(self.mod.best_by_framework_and_scenario([row]), [])
            del row["workload"]["streaming"]
            self.assertEqual(self.mod.best_by_framework_and_scenario([row]), [])

    def test_archived_tail_limits_use_the_matching_percentile(self) -> None:
        for metric in ("ttft", "tpot", "e2e"):
            with self.subTest(metric=metric):
                key = f"p99_{metric}_ms"
                base = {
                    "framework": "vllm", "status": "ok",
                    "sla": {"passed": True, f"max_{key}": 100},
                }
                exact = dict(base, candidate_id="at-limit",
                             metrics={"output_token_throughput": 10, key: 100})
                wrong = dict(base, candidate_id="past-limit",
                             metrics={"output_token_throughput": 20, key: 101})
                missing = dict(base, candidate_id="no-p99",
                               metrics={"output_token_throughput": 30, f"p50_{metric}_ms": 1})
                self.assertEqual(
                    self.mod.best_by_framework_and_scenario([missing, wrong, exact]),
                    [exact],
                )
                self.assertIn(f"violates max_{key}", self.mod._exclusion_reason(wrong))
                self.assertIn(f"metrics.{key}", self.mod._exclusion_reason(missing))

    def test_cli_ties_and_evidence_are_stable_across_input_order(self) -> None:
        base = {
            "framework": "vllm", "status": "ok", "sla": {"passed": True},
            "metrics": {"request_throughput": 0, "mean_ttft_ms": 4, "mean_tpot_ms": 2},
            "phase_metrics": {"pre_scheduler_ms": 0}, "cache": {"prefix_cache_hit_rate": 0},
        }
        exact = dict(base, candidate_id="a")
        other = dict(base, candidate_id="b")
        missing = dict(base, candidate_id="0-missing", metrics={"request_throughput": None})
        probe = dict(base, candidate_id="smoke", measurement_kind="smoke")
        rows = [other, probe, missing, exact]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, md, csvout = root / "input.jsonl", root / "report.md", root / "report.csv"
            command = [sys.executable, str(SCRIPT), "--input", str(src), "--output", str(md),
                       "--csv", str(csvout)]
            outputs = []
            for seq in (rows, reversed(rows)):
                src.write_text("".join(json.dumps(row) + "\n" for row in seq))
                subprocess.run(command, check=True, capture_output=True)
                outputs.append((md.read_text(), csvout.read_text()))
            self.assertEqual(outputs[0], outputs[1])
            self.assertIn("| default | 1 | vllm | a |", outputs[0][0])
            self.assertIn("4.00 (mean)", outputs[0][0])
            with csvout.open() as table:
                reader = csv.DictReader(table)
                legacy_columns = (
                    "framework scenario candidate_id status sla_passed request_throughput "
                    "output_token_throughput p50_ttft_ms p50_tpot_ms mean_ttft_ms mean_tpot_ms "
                    "p99_ttft_ms p99_tpot_ms mean_accept_length pre_scheduler_ms "
                    "prefix_cache_hit_rate gpu_count server_command failure_reason"
                ).split()
                self.assertEqual(reader.fieldnames[:len(legacy_columns)], legacy_columns)
                records = {row["candidate_id"]: row for row in reader}
            self.assertEqual(records["a"]["ranking_exclusion"], "")
            self.assertEqual(records["a"]["pre_scheduler_ms"], "0")
            self.assertEqual(records["a"]["prefix_cache_hit_rate"], "0")
            self.assertEqual(records["smoke"]["ranking_exclusion"], "measurement_kind=smoke")

    def test_client_diagnostics_stay_with_the_measured_run(self):
        normalize = load_module(SCRIPT.with_name("normalize_serving_result.py")).normalize
        metadata = {"workload": {"streaming": True}, "sglang_steady_state": {"duration": 99},
                    "vllm_failed_by_status": {"500": 15}}
        common = dict(completed=2, total_output_tokens=12, output_throughput=6)
        window = dict(duration=0.5, concurrency_ratio=0.8, output_throughput=10,
                      input_throughput=None, completed=1)
        raw = dict(common, total_throughput=15, steady_state=window)
        row = normalize(raw, metadata, "sglang", 2)
        self.assertEqual(row["sglang_steady_state"], window)
        self.assertEqual(row["metrics"]["output_token_throughput"], 6)
        self.assertEqual(row["metrics"]["completed_requests"], 2)
        self.assertNotIn("vllm_failed_by_status", row)
        del raw["steady_state"]
        self.assertNotIn("sglang_steady_state", normalize(raw, metadata, "sglang", 2))

        failures = {"429": 2, "503": 1, "unknown": 1}
        raw = dict(common, total_token_throughput=15, failed=4, failed_by_status=failures)
        row = normalize(raw, metadata, "vllm", None)
        self.assertEqual(row["vllm_failed_by_status"], failures)
        self.assertEqual(row["metrics"]["success_rate"], 2 / 6)
        self.assertNotIn("sglang_steady_state", row)
        self.assertEqual(metadata["sglang_steady_state"]["duration"], 99)
        summary = dict(common, total_token_throughput=15, failed_by_status={})
        self.assertNotIn("success_rate", normalize(summary, metadata, "vllm", None)["metrics"])
        summary["failed_by_status"] = failures
        self.assertEqual(normalize(summary, metadata, "vllm", None)["metrics"]["attempted_requests"], 6)
        for invalid in ({}, {"429": 3}, {"unknown": -1}, {"503": True}, []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize(dict(raw, failed_by_status=invalid), metadata, "vllm", 6)
        with self.assertRaises(ValueError):
            normalize(dict(common, total_throughput=15, steady_state=[]), metadata, "sglang", 2)

    def test_raw_generation_results_use_matching_counts_units_and_scope(self) -> None:
        normalize = load_module(SCRIPT.with_name("normalize_serving_result.py")).normalize
        metadata = {
            "framework": "vllm", "status": "ok", "workload": {"streaming": True},
            "sla": {"passed": True, "min_success_rate": 0.75, "max_p50_tpot_ms": 6},
        }
        common = {
            "completed": 3, "total_output_tokens": 7, "num_prompts": 1000,
            "output_throughput": 7, "request_goodput": 999, "max_output_tokens_per_s": 999,
            "request_throughput": 3, "median_tpot_ms": 5, "median_itl_ms": 1,
            "p99_tpot_ms": 6, "median_ttft_ms": 4, "ttfts": [0.004] * 4,
            "probe_median_e2el_ms": 999, "median_e2el_including_client_queue_ms": 999,
        }
        for client, fields in [
            ("sglang", {"total_throughput": 19, "output_lens": [1, 2, 4, 0], "median_e2e_latency_ms": 8}),
            ("vllm", {"total_token_throughput": 19, "failed": 1, "median_e2el_ms": 8}),
        ]:
            with self.subTest(client=client):
                raw = dict(common, **fields)
                row = normalize(raw, metadata, client, None)
                self.assertEqual(row["framework"], "vllm")
                self.assertEqual(row["benchmark_client"], client)
                self.assertEqual(row["metrics"], {
                    "completed_requests": 3, "attempted_requests": 4, "success_rate": 0.75,
                    "request_throughput": 3, "output_token_throughput": 7, "total_token_throughput": 19,
                    "p50_e2e_ms": 8, "p50_ttft_ms": 4, "p50_tpot_ms": 5, "p99_tpot_ms": 6,
                    "p50_itl_ms": 1,
                })
                self.assertEqual(self.mod.best_by_framework_and_scenario([row]), [row])
                with self.assertRaisesRegex(ValueError, "counts disagree"):
                    normalize(raw, metadata, client, 1000)

                nonstream = normalize(raw, dict(metadata, workload={"streaming": False}), client, None)
                self.assertNotIn("p50_ttft_ms", nonstream["metrics"])
                self.assertNotIn("p50_tpot_ms", nonstream["metrics"])
                self.assertEqual(nonstream["metrics"]["p50_e2e_ms"], 8)
                self.assertEqual(self.mod.best_by_framework_and_scenario([nonstream]), [])

    def test_native_spec_acceptance_keeps_units_and_scope(self) -> None:
        normalize = load_module(SCRIPT.with_name("normalize_serving_result.py")).normalize
        metadata = {"workload": {"streaming": True}, "status": "ok", "sla": {"passed": True},
                    "spec_decode": {"algorithm": "example", "mean_accept_length": None}}
        common = {"completed": 2, "total_output_tokens": 6, "output_throughput": 30}
        vllm = dict(common, total_token_throughput=45, spec_decode_acceptance_length=1.5,
                    spec_decode_acceptance_rate=25, spec_decode_per_position_acceptance_rates=[0.5],
                    accept_length=99)
        sglang = dict(common, total_throughput=45, accept_length=2.5, spec_decode_acceptance_rate=25)
        for client, raw, length, source in (
            ("vllm", vllm, 1.5, "/metrics delta"), ("sglang", sglang, 2.5, "/server_info snapshot"),
        ):
            with self.subTest(client=client):
                row = normalize(raw, metadata, client, None)
                spec = row["spec_decode"]
                self.assertEqual(spec["mean_accept_length"], length)
                self.assertEqual(spec["mean_accept_length_source"], source)
                self.assertEqual(spec["algorithm"], "example")
                self.assertNotIn("enabled", spec)
                self.assertIsNone(metadata["spec_decode"]["mean_accept_length"])
                self.assertIn(f"{length:.2f} ({source})", self.mod.render_markdown([row]))
                with tempfile.TemporaryDirectory() as tmp:
                    table = Path(tmp) / "candidates.csv"
                    self.mod.write_csv(table, [row])
                    with table.open() as stream:
                        [candidate] = csv.DictReader(stream)
                self.assertEqual(candidate["mean_accept_length_source"], source)
                self.assertEqual(candidate["acceptance_rate"], "0.25" if client == "vllm" else "")

        manual = dict(metadata, spec_decode={"mean_accept_length": 2.2, "acceptance_rate": 0.3})
        self.assertEqual(normalize(vllm, manual, "vllm", None)["spec_decode"], manual["spec_decode"])
        for length, rate, expected in (
            (0, 0, {"acceptance_rate": 0.0}), (None, 0.5, {"acceptance_rate": 0.005}),
            (False, True, {}), (float("inf"), -1, {}), (float("nan"), 101, {}),
        ):
            raw = dict(vllm, spec_decode_acceptance_length=length, spec_decode_acceptance_rate=rate)
            row = normalize(raw, {"workload": {"streaming": True}}, "vllm", None)
            self.assertEqual(row.get("spec_decode", {}), expected)

    def test_raw_empty_samples_and_unknown_denominators(self) -> None:
        normalize = load_module(SCRIPT.with_name("normalize_serving_result.py")).normalize
        metadata = {
            "framework": "sglang", "workload": {"streaming": True}, "status": "ok",
            "sla": {"passed": True, "max_p50_tpot_ms": 1},
        }
        raw = {"completed": 2, "total_output_tokens": 2, "total_throughput": 10,
               "output_throughput": 2, "median_tpot_ms": 0, "num_prompts": 10}
        for details in ({}, {"output_lens": [1, 1]}):
            row = normalize(dict(raw, **details), metadata, "sglang", None)
            self.assertNotIn("p50_tpot_ms", row["metrics"])
            self.assertEqual(self.mod.best_by_framework_and_scenario([row]), [])
        aggregate = normalize(raw, metadata, "sglang", None)["metrics"]
        self.assertNotIn("success_rate", aggregate)
        self.assertNotIn("attempted_requests", aggregate)
        self.assertEqual(normalize(raw, metadata, "sglang", 4)["metrics"]["success_rate"], 0.5)
        multi = normalize(dict(raw, output_lens=[2, 0]), metadata, "sglang", None)
        self.assertEqual(multi["metrics"]["p50_tpot_ms"], 0)
        failed = normalize(dict(raw, total_output_tokens=0, completed=0), metadata, "sglang", 4)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(self.mod.best_by_framework_and_scenario([failed]), [])
        self.assertEqual(self.mod.best_by_framework_and_scenario([{
            "status": "ok", "sla": {"passed": True},
            "metrics": {"request_throughput": 0, "success_rate": 0},
        }]), [])

    def test_raw_cli_requires_an_explicit_record_for_appended_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            raw, meta = work / "appended.jsonl", work / "candidate.json"
            meta.write_text(json.dumps({"workload": {"streaming": True}, "artifacts": {"server_log": "run.log"}}))
            record = {"completed": 1, "total_output_tokens": 5,
                      "total_throughput": 30, "output_throughput": 5}
            raw.write_text(json.dumps(record) + "\n\n" + json.dumps(dict(record, output_throughput=10)) + "\n")
            cmd = [sys.executable, str(SCRIPT.with_name("normalize_serving_result.py")), "--client",
                   "sglang", "--raw", str(raw), "--metadata", str(meta)]
            ambiguous = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(ambiguous.returncode, 0)
            self.assertEqual(ambiguous.stdout, "")
            self.assertIn("--record", ambiguous.stderr)
            row = json.loads(subprocess.check_output(cmd + ["--record", "2"], text=True))
            self.assertEqual(row["metrics"]["output_token_throughput"], 10)
            self.assertIn(f"{raw} (record 2)", self.mod._artifact_summary(row))
            self.assertEqual(row["artifacts"], {
                "server_log": "run.log", "raw_result": str(raw), "raw_result_record": 2,
            })
            missing = subprocess.run(cmd + ["--record", "3"], capture_output=True, text=True)
            self.assertIn("missing record 3", missing.stderr)
            self.assertNotEqual(missing.returncode, 0)
            raw.write_text(json.dumps(record, indent=2))
            self.assertEqual(json.loads(subprocess.check_output(cmd, text=True))["metrics"]["output_token_throughput"], 5)

    def test_near_perfect_success_rate_keeps_failure_visible(self) -> None:
        row = {"framework": "sglang", "status": "ok", "sla": {"passed": True},
               "metrics": {"success_rate": 0.999, "request_throughput": 20}}
        self.assertIn("| 0.999 |", self.mod.render_markdown([row]))

    def test_cli_writes_markdown_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "rows.jsonl"
            output_path = root / "summary.md"
            csv_path = root / "summary.csv"
            row = {
                "framework": "sglang",
                "candidate_id": "candidate-1",
                "status": "ok",
                "sla": {"passed": True},
                "metrics": {
                    "request_throughput": 1.5,
                    "output_token_throughput": 8.0,
                    "mean_ttft_ms": 10.0,
                    "mean_tpot_ms": 2.0,
                },
                "hardware": {"gpu_count": 1},
            }
            input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            rows = self.mod.load_rows(input_path)
            output_path.write_text(self.mod.render_markdown(rows), encoding="utf-8")
            self.mod.write_csv(csv_path, rows)

            self.assertIn("candidate-1", output_path.read_text(encoding="utf-8"))
            self.assertIn("candidate-1", csv_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()


def test_streaming_itl_preserves_observed_distribution_separately_from_tpot(tmp_path):
    normalize = load_module(SCRIPT.with_name("normalize_serving_result.py")).normalize
    compare = load_module()
    raw = {"completed": 1, "total_output_tokens": 3, "output_throughput": 2,
           "total_token_throughput": 4, "mean_itl_ms": 5, "median_itl_ms": 0,
           "p99_itl_ms": 9, "median_tpot_ms": 3}
    for stream in (False, True):
        row = normalize(raw, {"workload": {"streaming": stream}}, "vllm", 1)
        table = tmp_path / "candidates.csv"
        compare.write_csv(table, [row])
        with table.open() as handle:
            result = next(csv.DictReader(handle))
        assert result["p50_itl_ms"] == ("0" if stream else "")
        assert result["mean_itl_ms"] == ("5" if stream else "")
        assert result["p99_itl_ms"] == ("9" if stream else "")
        assert result["p50_tpot_ms"] == ("3" if stream else "")

    raw.update(mean_itl_ms=0, median_itl_ms=0, p99_itl_ms=0)
    row = normalize(raw, {"workload": {"streaming": True}}, "vllm", 1)
    assert "p50_itl_ms" not in row["metrics"]
