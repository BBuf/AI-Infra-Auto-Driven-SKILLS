#!/usr/bin/env python3
"""Write one normalized timing, profile, or smoke row from a serving-client result."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def read_record(path: Path, record: int | None) -> dict[str, Any]:
    if record is not None and record < 1:
        raise ValueError("--record is one-based")
    with path.open(encoding="utf-8") as source:
        lines = (line for line in source if line.strip())
        first = next(lines, "")
        try:
            raw = json.loads(first)
        except json.JSONDecodeError:
            # Pretty-printed single JSON object.
            source.seek(0)
            raw = json.load(source)
            if record not in (None, 1):
                raise ValueError(f"{path}: missing record {record}")
        else:
            if record is None and next(lines, None) is not None:
                raise ValueError(f"{path}: multiple results, select one with --record")
            if record is not None and record > 1:
                for index, line in enumerate(lines, 2):
                    if index == record:
                        raw = json.loads(line)
                        break
                else:
                    raise ValueError(f"{path}: missing record {record}")
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a serving-client result object")
    return raw


def count(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def add_spec_decode(row: dict[str, Any], raw: dict[str, Any], client: str) -> None:
    if client == "sglang":
        length = raw.get("accept_length")
        source = "/server_info snapshot"
    else:
        length = raw.get("spec_decode_acceptance_length")
        source = "/metrics delta"
    block = row.get("spec_decode")
    if block is not None and not isinstance(block, dict):
        raise ValueError("metadata.spec_decode must be a JSON object")
    spec = dict(block or {})
    if spec.get("mean_accept_length") is None and type(length) in (int, float):
        # vLLM writes zero when there was no draft-step denominator.
        if 0 < length < math.inf:
            spec.update(mean_accept_length=length, mean_accept_length_source=source)
    if client == "vllm" and spec.get("acceptance_rate") is None:
        percent = raw.get("spec_decode_acceptance_rate")
        if type(percent) in (int, float) and 0 <= percent <= 100:
            spec["acceptance_rate"] = percent / 100
    if spec:
        row["spec_decode"] = spec


def normalize(
    raw: dict[str, Any], metadata: dict[str, Any], client: str, attempted: int | None
) -> dict[str, Any]:
    if not isinstance(metadata, dict) or "metrics" in metadata:
        raise ValueError("metadata must be a JSON object without a metrics block")
    total_key = "total_throughput" if client == "sglang" else "total_token_throughput"
    if total_key not in raw or "output_throughput" not in raw:
        raise ValueError(
            f"expected {client} generation fields {total_key} and output_throughput"
        )
    completed = count(raw.get("completed"), "completed")
    total_output = count(raw.get("total_output_tokens"), "total_output_tokens")
    denominators = set()
    if attempted is not None:
        denominators.add(count(attempted, "--attempted-requests"))
    if "failed" in raw:
        denominators.add(completed + count(raw["failed"], "failed"))
    failures = raw.get("failed_by_status") if client == "vllm" else None
    if failures is not None:
        if not isinstance(failures, dict):
            raise ValueError("failed_by_status must be a JSON object")
        failed = sum(count(n, "failed_by_status count") for n in failures.values())
        # vLLM omits this breakdown for clean runs. An empty template alone
        # gives us no measured request count.
        if failures or "failed" in raw:
            denominators.add(completed + failed)
    lengths = raw.get("output_lens")
    if lengths is not None:
        if not isinstance(lengths, list):
            raise ValueError("output_lens must be a list")
        if sum(count(v, "output_lens entry") for v in lengths) != total_output:
            raise ValueError("output_lens and total_output_tokens disagree")
        if sum(v > 0 for v in lengths) > completed:
            raise ValueError("positive output lengths exceed completed requests")
        denominators.add(len(lengths))
    if len(denominators) > 1:
        raise ValueError("attempted request counts disagree")
    attempted = next(iter(denominators), None)
    metrics = {"completed_requests": completed}
    if attempted is not None:
        if attempted < completed:
            raise ValueError("attempted requests below completed")
        metrics["attempted_requests"] = attempted
        if attempted:
            metrics["success_rate"] = completed / attempted

    columns = {
        "request_throughput": "request_throughput",
        "output_token_throughput": "output_throughput",
        "total_token_throughput": total_key,
    }
    workload = metadata.get("workload")
    streaming = workload.get("streaming") if isinstance(workload, dict) else None
    if type(streaming) is not bool:
        raise ValueError("record workload.streaming as true or false in metadata")
    tpot_samples = sum(v > 1 for v in lengths) if lengths is not None else None
    if completed:
        latency_fields = {"e2e": "e2e_latency" if client == "sglang" else "e2el"}
        if streaming:
            latency_fields["ttft"] = "ttft"
            # A multi-token response can arrive in one chunk with no intervals.
            # Both clients summarize an empty ITL distribution as zeros.
            observed_itl = any(
                type(value) in (int, float) and math.isfinite(value) and value > 0
                for value in (
                    raw.get(key)
                    for key in ("mean_itl_ms", "median_itl_ms", "p99_itl_ms")
                )
            )
            if observed_itl:
                latency_fields["itl"] = "itl"
            if tpot_samples != 0 and total_output > 1:
                latency_fields["tpot"] = "tpot"
        for dest, src in latency_fields.items():
            for stat, raw_stat in (("p50", "median"), ("p99", "p99"), ("mean", "mean")):
                columns[f"{stat}_{dest}_ms"] = f"{raw_stat}_{src}_ms"
    for dest, src in columns.items():
        value = raw.get(src)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            continue
        # Both clients export zero for empty TPOT samples. In a summary-only
        # file, total_output > completed proves at least one multi-token output.
        if dest.endswith("_tpot_ms") and value == 0 and tpot_samples is None:
            if total_output <= completed:
                continue
        metrics[dest] = value
    row = dict(metadata, metrics=metrics, benchmark_client=client)
    # A metadata template can originate from a different client or trial.
    for key in ("sglang_itl_inputs", "sglang_steady_state", "vllm_failed_by_status"):
        row.pop(key, None)
    if failures:
        row["vllm_failed_by_status"] = failures.copy()
    if client == "sglang" and raw.get("steady_state") is not None:
        # This optional window has different time and request denominators.
        # Keep it out of the full-run metrics used for ranking and SLA checks.
        window = raw["steady_state"]
        if not isinstance(window, dict):
            raise ValueError("steady_state must be a JSON object")
        row["sglang_steady_state"] = window.copy()
    if completed:
        add_spec_decode(row, raw, client)
    if client == "sglang" and any(key.endswith("_itl_ms") for key in metrics):
        # Preserve the client inputs, without inferring behavior for older wheels.
        backend = raw.get("backend")
        length = raw.get("accept_length")
        inputs = {}
        if isinstance(backend, str) and backend.strip():
            inputs["backend"] = backend
        if type(length) in (float, int) and math.isfinite(length) and length >= 0:
            inputs["accept_length"] = length
        if inputs:
            row["sglang_itl_inputs"] = inputs
    if completed == 0 and row.get("status") == "ok":
        row.update(status="failed", failure_reason="No successful requests")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", required=True, choices=("sglang", "vllm"))
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--record", type=int, help="One-based result in appended JSONL")
    parser.add_argument(
        "--metadata", required=True, type=Path, help="Candidate JSON object"
    )
    parser.add_argument(
        "--attempted-requests", type=int, help="Measured request count from client log"
    )
    args = parser.parse_args()
    try:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        raw = read_record(args.raw, args.record)
        row = normalize(raw, metadata, args.client, args.attempted_requests)
        artifacts = row.setdefault("artifacts", {})
        if not isinstance(artifacts, dict):
            raise ValueError("metadata.artifacts must be a JSON object")
        artifacts.update(raw_result=str(args.raw), raw_result_record=args.record or 1)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
