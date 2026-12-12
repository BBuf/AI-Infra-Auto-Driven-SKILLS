#!/usr/bin/env python3
"""Summarize normalized cross-framework benchmark JSONL results."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _get(row: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = row
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _number(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) and number >= 0 else default


def _bool(row: dict[str, Any], path: str, default: bool = False) -> bool:
    value = _get(row, path, default)
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return value is True or value == 1


def _reported_sla(row: dict[str, Any]) -> bool | None:
    return _bool(row, "sla.passed") if _get(row, "sla.passed") is not None else None


def _latency(row: dict[str, Any], metric: str) -> tuple[float | None, str]:
    for statistic in ("p50", "mean"):
        value = _number(_get(row, f"metrics.{statistic}_{metric}_ms"))
        if value is not None:
            return value, statistic
    return None, ""


def _latency_label(row: dict[str, Any], metric: str) -> str:
    value, statistic = _latency(row, metric)
    return f"{_fmt(value)} (mean)" if statistic == "mean" else _fmt(value)


def _exclusion_reason(row: dict[str, Any]) -> str:
    if _get(row, "status") != "ok":
        return str(
            row.get("failure_reason") or f"status={row.get('status', 'missing')}"
        )
    if row.get("measurement_kind", "timing") != "timing":
        return f"measurement_kind={row.get('measurement_kind')}"
    passed = _reported_sla(row)
    if passed is None:
        return "Missing reported SLA decision"
    if not passed:
        return str(row.get("failure_reason") or "Reported SLA did not pass")

    for field in (
        "same_gpu_count",
        "same_model_weights",
        "same_tokenizer",
        "same_endpoint",
    ):
        path = f"normalization.{field}"
        if _get(row, path) is not None and not _bool(row, path):
            return f"{path} did not pass"

    if _get(row, "metrics.success_rate") is not None:
        success_rate = _number(_get(row, "metrics.success_rate"))
        if success_rate is None or success_rate > 1:
            return "Missing or invalid measurement: metrics.success_rate"
        if success_rate == 0:
            return "No successful requests"

    for threshold, metric in (
        ("max_p50_ttft_ms", "p50_ttft_ms"),
        ("max_p50_tpot_ms", "p50_tpot_ms"),
        ("max_p50_e2e_ms", "p50_e2e_ms"),
        ("max_p50_itl_ms", "p50_itl_ms"),
        ("max_p99_itl_ms", "p99_itl_ms"),
        ("max_p99_ttft_ms", "p99_ttft_ms"),
        ("max_p99_tpot_ms", "p99_tpot_ms"),
        ("max_p99_e2e_ms", "p99_e2e_ms"),
        ("min_success_rate", "success_rate"),
    ):
        if threshold not in row["sla"]:
            continue
        if metric.endswith("_itl_ms") and _get(row, "workload.streaming") is not True:
            return "Inter-token latency requires a streaming workload"
        limit = _number(row["sla"][threshold])
        measured = _number(_get(row, f"metrics.{metric}"))
        if limit is None or (metric == "success_rate" and limit > 1):
            return f"Invalid SLA threshold: {threshold}"
        if measured is None or (metric == "success_rate" and measured > 1):
            return f"Missing or invalid measurement: metrics.{metric}"
        outside_limit = (
            measured < limit if metric == "success_rate" else measured > limit
        )
        if outside_limit:
            return f"metrics.{metric}={measured:g} violates {threshold}={limit:g}"
    if all(
        _number(_get(row, f"metrics.{metric}")) is None
        for metric in (
            "request_throughput",
            "output_token_throughput",
            "p50_ttft_ms",
            "mean_ttft_ms",
            "p50_tpot_ms",
            "mean_tpot_ms",
        )
    ):
        return "No measured ranking metric"
    return ""


def _rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    ttft, _ = _latency(row, "ttft")
    tpot, _ = _latency(row, "tpot")
    return (
        bool(_exclusion_reason(row)),
        -_number(_get(row, "metrics.request_throughput"), -math.inf),
        -_number(_get(row, "metrics.output_token_throughput"), -math.inf),
        ttft if ttft is not None else math.inf,
        tpot if tpot is not None else math.inf,
        _number(_get(row, "hardware.gpu_count"), math.inf),
        str(row.get("framework", "")),
        str(row.get("candidate_id", "")),
        json.dumps(row, sort_keys=True, ensure_ascii=False),
    )


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _cell(value: Any, digits: int = 2) -> str:
    text = _fmt(value, digits)
    return text.replace("\n", "<br>").replace("|", "\\|")


def _scenario(row: dict[str, Any]) -> str:
    for path in (
        "workload.scenario",
        "workload.scenario_name",
        "workload.dataset_scenario",
        "workload.dataset_name",
        "workload.kind",
        "scenario",
    ):
        value = _get(row, path)
        if value:
            return str(value)
    return "default"


def _server_command(row: dict[str, Any]) -> str:
    return str(_get(row, "server_command") or _get(row, "launch_command") or "")


def _artifact_summary(row: dict[str, Any]) -> str:
    artifacts = _get(row, "artifacts", {})
    if not isinstance(artifacts, dict):
        return ""
    parts = []
    for key in ("raw_result", "server_log", "benchmark_log", "summary"):
        value = artifacts.get(key)
        if value:
            if key == "raw_result" and "raw_result_record" in artifacts:
                value = f"{value} (record {artifacts['raw_result_record']})"
            parts.append(f"{key}: {value}")
    return "<br>".join(parts)


def _optional_metric(row: dict[str, Any], *paths: str) -> Any:
    for path in paths:
        value = _get(row, path)
        if value is not None:
            return value
    return None


def _accept_length_label(row: dict[str, Any]) -> str:
    length = _optional_metric(
        row, "spec_decode.mean_accept_length", "metrics.mean_accept_length"
    )
    if length is None:
        return ""
    source = _get(row, "spec_decode.mean_accept_length_source")
    return f"{_fmt(length)} ({source})" if source else _fmt(length)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def best_by_framework_and_scenario(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if _exclusion_reason(row):
            continue
        key = (str(_get(row, "framework", "unknown")), _scenario(row))
        if key not in best or _rank_key(row) < _rank_key(best[key]):
            best[key] = row
    return sorted(best.values(), key=lambda row: (_scenario(row), _rank_key(row)))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    evidence_fields = (
        "success_rate",
        "completed_requests",
        "attempted_requests",
        "total_token_throughput",
        "p50_e2e_ms",
        "p99_e2e_ms",
        "mean_itl_ms",
        "p50_itl_ms",
        "p99_itl_ms",
    )
    fields = [
        "framework",
        "scenario",
        "candidate_id",
        "status",
        "sla_passed",
        "request_throughput",
        "output_token_throughput",
        "p50_ttft_ms",
        "p50_tpot_ms",
        "mean_ttft_ms",
        "mean_tpot_ms",
        "p99_ttft_ms",
        "p99_tpot_ms",
        "mean_accept_length",
        "pre_scheduler_ms",
        "prefix_cache_hit_rate",
        "gpu_count",
        "server_command",
        "failure_reason",
        "measurement_kind",
        "ranking_exclusion",
        *evidence_fields,
        "mean_accept_length_source",
        "acceptance_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "framework": _get(row, "framework", ""),
                    "scenario": _scenario(row),
                    "candidate_id": _get(row, "candidate_id", ""),
                    "status": _get(row, "status", ""),
                    "sla_passed": _reported_sla(row),
                    "measurement_kind": row.get("measurement_kind", "timing"),
                    "ranking_exclusion": _exclusion_reason(row),
                    "request_throughput": _get(row, "metrics.request_throughput", ""),
                    "output_token_throughput": _get(
                        row, "metrics.output_token_throughput", ""
                    ),
                    "p50_ttft_ms": _get(row, "metrics.p50_ttft_ms", ""),
                    "p50_tpot_ms": _get(row, "metrics.p50_tpot_ms", ""),
                    "mean_ttft_ms": _get(row, "metrics.mean_ttft_ms", ""),
                    "mean_tpot_ms": _get(row, "metrics.mean_tpot_ms", ""),
                    "p99_ttft_ms": _get(row, "metrics.p99_ttft_ms", ""),
                    "p99_tpot_ms": _get(row, "metrics.p99_tpot_ms", ""),
                    "mean_accept_length": _optional_metric(
                        row,
                        "spec_decode.mean_accept_length",
                        "metrics.mean_accept_length",
                    ),
                    "pre_scheduler_ms": _optional_metric(
                        row,
                        "phase_metrics.pre_scheduler_ms",
                        "metrics.pre_scheduler_ms",
                    ),
                    "prefix_cache_hit_rate": _optional_metric(
                        row,
                        "cache.prefix_cache_hit_rate",
                        "metrics.prefix_cache_hit_rate",
                    ),
                    "gpu_count": _get(row, "hardware.gpu_count", ""),
                    "server_command": _server_command(row),
                    "failure_reason": _get(row, "failure_reason", ""),
                    **{key: _get(row, f"metrics.{key}", "") for key in evidence_fields},
                    "mean_accept_length_source": _get(
                        row, "spec_decode.mean_accept_length_source"
                    ),
                    "acceptance_rate": _get(row, "spec_decode.acceptance_rate"),
                }
            )


def _append_best_commands_by_framework(
    lines: list[str], scenario_winners: list[dict[str, Any]]
) -> None:
    frameworks = sorted(
        {str(_get(row, "framework", "unknown")) for row in scenario_winners}
    )
    lines.extend(["## Best Commands By Framework", ""])
    for framework in frameworks:
        lines.extend(
            [
                f"### `{framework}`",
                "",
                "| Scenario | Candidate | Status | SLA | Req/s | Output tok/s | Total tok/s | P50 TTFT ms | P50 TPOT ms | Success rate | Accept len | Pre-scheduler ms | Cache hit | GPUs | Server command | Artifacts |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        rows = [row for row in scenario_winners if _get(row, "framework") == framework]
        for row in sorted(rows, key=_scenario):
            success_rate = _get(row, "metrics.success_rate")
            lines.append(
                "| {scenario} | {candidate} | {status} | {sla} | {rps} | {otps} | {ttps} | {ttft} | {tpot} | {success} | {accept} | {sched} | {cache} | {gpus} | {command} | {artifacts} |".format(
                    scenario=_cell(_scenario(row)),
                    candidate=_cell(_get(row, "candidate_id", "")),
                    status=_cell(_get(row, "status", "")),
                    sla=_cell(_reported_sla(row)),
                    rps=_cell(_get(row, "metrics.request_throughput")),
                    otps=_cell(_get(row, "metrics.output_token_throughput")),
                    ttps=_cell(_get(row, "metrics.total_token_throughput")),
                    ttft=_cell(_latency_label(row, "ttft")),
                    tpot=_cell(_latency_label(row, "tpot")),
                    success=_cell("" if success_rate is None else str(success_rate)),
                    accept=_cell(_accept_length_label(row)),
                    sched=_cell(
                        _optional_metric(
                            row,
                            "phase_metrics.pre_scheduler_ms",
                            "metrics.pre_scheduler_ms",
                        )
                    ),
                    cache=_cell(
                        _optional_metric(
                            row,
                            "cache.prefix_cache_hit_rate",
                            "metrics.prefix_cache_hit_rate",
                        )
                    ),
                    gpus=_cell(_get(row, "hardware.gpu_count")),
                    command=_cell(_server_command(row)),
                    artifacts=_cell(_artifact_summary(row)),
                )
            )
        lines.append("")


def _append_cross_framework_table(
    lines: list[str], scenario_winners: list[dict[str, Any]]
) -> None:
    lines.extend(
        [
            "## Cross-Framework Best Comparison",
            "",
            "| Scenario | Rank | Framework | Candidate | SLA | Req/s | Output tok/s | P50 TTFT ms | P50 TPOT ms | Accept len | Pre-scheduler ms | Cache hit | GPUs | Server command |",
            "| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    scenario_names = sorted({_scenario(row) for row in scenario_winners})
    for scenario_name in scenario_names:
        rows = [row for row in scenario_winners if _scenario(row) == scenario_name]
        for rank, row in enumerate(sorted(rows, key=_rank_key), 1):
            lines.append(
                "| {scenario} | {rank} | {framework} | {candidate} | {sla} | {rps} | {otps} | {ttft} | {tpot} | {accept} | {sched} | {cache} | {gpus} | {command} |".format(
                    scenario=_cell(scenario_name),
                    rank=rank,
                    framework=_cell(_get(row, "framework", "")),
                    candidate=_cell(_get(row, "candidate_id", "")),
                    sla=_cell(_reported_sla(row)),
                    rps=_cell(_get(row, "metrics.request_throughput")),
                    otps=_cell(_get(row, "metrics.output_token_throughput")),
                    ttft=_cell(_latency_label(row, "ttft")),
                    tpot=_cell(_latency_label(row, "tpot")),
                    accept=_cell(_accept_length_label(row)),
                    sched=_cell(
                        _optional_metric(
                            row,
                            "phase_metrics.pre_scheduler_ms",
                            "metrics.pre_scheduler_ms",
                        )
                    ),
                    cache=_cell(
                        _optional_metric(
                            row,
                            "cache.prefix_cache_hit_rate",
                            "metrics.prefix_cache_hit_rate",
                        )
                    ),
                    gpus=_cell(_get(row, "hardware.gpu_count")),
                    command=_cell(_server_command(row)),
                )
            )
    lines.append("")


def render_markdown(rows: list[dict[str, Any]]) -> str:
    scenario_winners = best_by_framework_and_scenario(rows)

    lines = ["# Benchmark Summary", ""]
    if not rows:
        lines.append("No rows found.")
        return "\n".join(lines) + "\n"

    _append_best_commands_by_framework(lines, scenario_winners)
    _append_cross_framework_table(lines, scenario_winners)

    failed = sorted((row for row in rows if _exclusion_reason(row)), key=_rank_key)
    if failed:
        lines.extend(
            [
                "",
                "## Candidates Excluded From Ranking",
                "",
                "This table records tried configs that were not selected and the reason each row was excluded from ranking.",
                "",
                "| Framework | Scenario | Candidate | Measurement | Status | Reported SLA | Reason |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in failed:
            lines.append(
                "| {framework} | {scenario} | {candidate} | {measurement} | {status} | {sla} | {reason} |".format(
                    framework=_cell(_get(row, "framework", "")),
                    scenario=_cell(_scenario(row)),
                    candidate=_cell(_get(row, "candidate_id", "")),
                    measurement=_cell(row.get("measurement_kind", "timing")),
                    status=_cell(_get(row, "status", "")),
                    sla=_cell(_reported_sla(row)),
                    reason=_cell(_exclusion_reason(row)),
                )
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="Normalized JSONL")
    parser.add_argument("--output", required=True, type=Path, help="Markdown summary")
    parser.add_argument("--csv", type=Path, help="Optional CSV table")
    args = parser.parse_args()

    rows = load_rows(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(rows), encoding="utf-8")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.csv, sorted(rows, key=_rank_key))


if __name__ == "__main__":
    main()
