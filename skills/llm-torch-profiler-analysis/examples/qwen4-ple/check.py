"""Verify both SGLang runs and export small, replayable GPU-only trace excerpts."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

CONV = "_qwen4_varlen_conv_kernel"
WRITEBACK = "_qwen4_varlen_state_writeback_kernel"
PATTERN = "Qwen4 packed PLE prefill convolution"
ANALYZER = Path(__file__).resolve().parents[2] / "scripts/analyze_llm_torch_profile.py"


def replay(path):
    return subprocess.check_output(
        [
            sys.executable,
            str(ANALYZER),
            "--framework",
            "sglang",
            "--min-fusion-share-pct",
            "0",
            "--input",
            str(path),
        ],
        text=True,
    )


def check_trace(path, output, expected):
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    kernels = [
        event
        for event in events
        if event.get("cat") == "kernel" and event.get("dur", 0) > 0
    ]
    if not kernels:
        raise ValueError(f"No timed GPU kernels in {path}")
    annotations = sorted(
        {
            event["name"]
            for event in events
            if event.get("cat") in ("user_annotation", "gpu_user_annotation")
            and event.get("name", "").startswith("step[")
        }
    )
    stage = "EXTEND" if "EXTEND" in path.name else "DECODE"
    required = {"EXTEND": "step[EXTEND bs=2 toks=30]", "DECODE": "step[DECODE bs=2]"}
    if annotations != [required[stage]]:
        raise ValueError(
            f"{path}: expected one fixed workload stage, found {annotations}"
        )
    names = [event["name"] for event in kernels]
    for symbol in (CONV, WRITEBACK):
        if names.count(symbol) != int(expected):
            raise ValueError(f"{path}: unexpected {symbol} count {names.count(symbol)}")
    origin = min(event["ts"] for event in kernels)
    excerpt = []
    for event in kernels:
        # Preserve every timed kernel, its hardware stream and relative timing.
        args = event.get("args", {})
        stream = args.get("original_stream", args.get("stream", event["tid"]))
        excerpt.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": event["name"],
                "pid": 0,
                "tid": stream,
                "ts": round(event["ts"] - origin, 3),
                "dur": event["dur"],
                "args": {"stream": stream},
            }
        )
    raw = json.dumps({"traceEvents": excerpt}, separators=(",", ":")).encode()
    output.write_bytes(gzip.compress(raw, mtime=0))
    for trace in (path, output):
        matched = any(
            PATTERN in line and "| Confirmed |" in line
            for line in replay(trace).splitlines()
        )
        if matched != expected:
            raise ValueError(f"{trace}: analyzer match {matched}, expected {expected}")
    return {
        "original_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gpu_excerpt": output.name,
        "original_step_labels": annotations,
        "timed_kernels": len(kernels),
        "convolution_launches": names.count(CONV),
        "writeback_launches": names.count(WRITEBACK),
        "writeback_sum_us": round(
            sum(e["dur"] for e in kernels if e["name"] == WRITEBACK), 3
        ),
        "convolution_sum_us": round(
            sum(e["dur"] for e in kernels if e["name"] == CONV), 3
        ),
    }


def token_agreement(report):
    prompts = report["fusion-0"]["input_ids"]
    if prompts != report["fusion-1"]["input_ids"] or list(map(len, prompts)) != [5, 25]:
        raise ValueError("expected the same 5 and 25 token prompts")
    cases = [report["fusion-0"], report["fusion-1"]]
    for case in cases:
        if len(case["responses"]) != 7:
            raise ValueError("expected seven unprofiled batches")
        for batch in [*case["responses"], case["profiled_responses"]]:
            if len(batch) != len(prompts):
                raise ValueError("incomplete prompt batch")
            for response, prompt in zip(batch, prompts, strict=True):
                if (
                    response["prompt_tokens"] != len(prompt)
                    or len(response["output_ids"]) != 8
                ):
                    raise ValueError("unexpected response length")
    # Prefill produces the first generated token. Retain every later token;
    # greedy continuations can differ even between repeats of one setting.
    first_tokens = {
        tuple(item["output_ids"][0] for item in batch)
        for case in cases
        for batch in [*case["responses"], case["profiled_responses"]]
    }
    if len(first_tokens) != 1:
        raise ValueError("first token mismatch")
    off, on = ([*case["responses"], case["profiled_responses"]] for case in cases)
    agreement = []
    for index in range(len(off[0])):
        pairs = [
            (a[index]["output_ids"], b[index]["output_ids"])
            for a, b in zip(off, on, strict=True)
        ]
        agreement.append(
            {
                "paired_responses": len(pairs),
                "matching_first_token": sum(a[0] == b[0] for a, b in pairs),
                "identical_full_output": sum(a == b for a, b in pairs),
            }
        )
    return agreement


def verify_saved(directory):
    """Replay the four GPU excerpts without requiring a server or the raw traces."""
    report = json.loads((directory / "observations.json").read_text())
    agreement = token_agreement(report)
    if agreement != report["token_agreement_by_prompt"]:
        raise ValueError("recorded token agreement differs from responses")
    for case in ("fusion-0", "fusion-1"):
        for stage in ("EXTEND", "DECODE"):
            row = report[case][stage]
            name = f"{case}-{stage}.trace.json.gz"
            if row["gpu_excerpt"] != name:
                raise ValueError(f"unexpected excerpt name for {name}")
            trace = directory / name
            with gzip.open(trace, "rt") as f:
                kernels = json.load(f)["traceEvents"]
            if (
                not kernels
                or len(kernels) != row["timed_kernels"]
                or any(e["cat"] != "kernel" or not e["dur"] > 0 for e in kernels)
            ):
                raise ValueError(f"{name}: unexpected timed kernels")
            expected = case == "fusion-1" and stage == "EXTEND"
            for key, symbol in (("convolution", CONV), ("writeback", WRITEBACK)):
                durations = [e["dur"] for e in kernels if e["name"] == symbol]
                if not len(durations) == int(expected) == row[key + "_launches"]:
                    raise ValueError(f"{name}: unexpected {key} count")
                if round(sum(durations), 3) != row[key + "_sum_us"]:
                    raise ValueError(f"{name}: unexpected {key} duration")
            matched = any(
                PATTERN in line and "| Confirmed |" in line
                for line in replay(trace).splitlines()
            )
            if matched != expected:
                raise ValueError(f"{name}: unexpected analyzer verdict")
            print(f"{name} | {len(kernels)} kernels | confirmed={matched}")
    pairs = sum(r["paired_responses"] for r in agreement)
    for key in ("matching_first_token", "identical_full_output"):
        print(f"{key}: {sum(r[key] for r in agreement)}/{pairs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "captures",
        type=Path,
        nargs="?",
        help="contains fusion-0 and fusion-1 from capture.py",
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="verify bundled H200 excerpts and recorded responses",
    )
    args = parser.parse_args()
    if args.replay:
        if args.captures or args.output:
            parser.error("--replay uses the bundled data only")
        verify_saved(Path(__file__).resolve().parent / "h200")
        return
    if args.captures is None or args.output is None:
        parser.error("supply captures and output, or use --replay")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    for flag in (0, 1):
        case = f"fusion-{flag}"
        directory = args.captures / case
        report[case] = json.loads((directory / "requests.json").read_text())
        for stage in ("EXTEND", "DECODE"):
            paths = list(directory.rglob(f"*{stage}*.trace.json*"))
            if len(paths) != 1:
                raise ValueError(
                    f"Expected one native TP0 {stage} trace in {directory}, got {paths}"
                )
            report[case][stage] = check_trace(
                paths[0],
                args.output / f"{case}-{stage}.trace.json.gz",
                bool(flag) and stage == "EXTEND",
            )
    agreement = token_agreement(report)
    report["token_agreement_by_prompt"] = agreement
    (args.output / "observations.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
