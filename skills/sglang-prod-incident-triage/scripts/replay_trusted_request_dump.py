#!/usr/bin/env python3
"""Replay a trusted SGLang request dump directly over HTTP.

Use this only for locally captured or otherwise trusted dump files.
It uses plain pickle loading to bypass SafeUnpickler restrictions that may block
the stock replay helper on newer SGLang builds.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import requests

Record = tuple[object, dict[str, Any] | list[dict[str, Any]], float, float]


def normalize_mm_data_item(item: Any) -> Any:
    if isinstance(item, dict) and "url" in item:
        return item["url"]
    return item


def normalize_mm_data(data: Any) -> Any:
    if data is None:
        return None
    if isinstance(data, list):
        return [
            (
                [normalize_mm_data_item(item) for item in sublist]
                if isinstance(sublist, list)
                else normalize_mm_data_item(sublist)
            )
            for sublist in data
        ]
    return normalize_mm_data_item(data)


def normalize_request_data(json_data: dict[str, Any]) -> dict[str, Any]:
    for field in ["image_data", "video_data", "audio_data"]:
        if field in json_data and json_data[field] is not None:
            json_data[field] = normalize_mm_data(json_data[field])
    return json_data


def to_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if is_dataclass(obj):
        return asdict(obj)

    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dumped

    dict_method = getattr(obj, "dict", None)
    if callable(dict_method):
        dumped = dict_method()
        if isinstance(dumped, dict):
            return dumped

    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
        return {
            key: value for key, value in obj_dict.items() if not key.startswith("_")
        }

    raise TypeError(f"Unsupported request object type: {type(obj)!r}")


def request_to_json_data(req: Any) -> dict[str, Any]:
    json_data = normalize_request_data(to_plain_dict(req))
    sampling_params = json_data.get("sampling_params")
    if isinstance(sampling_params, list):
        json_data["sampling_params"] = [to_plain_dict(item) for item in sampling_params]
    elif sampling_params is not None:
        json_data["sampling_params"] = to_plain_dict(sampling_params)
    return json_data


def load_records(path: Path) -> list[Record]:
    with path.open("rb") as fh:
        payload = pickle.load(fh)
    if isinstance(payload, dict) and "requests" in payload:
        return payload["requests"]
    return payload


def iter_files(args: argparse.Namespace) -> Sequence[Path]:
    if args.input_file:
        return [Path(args.input_file)]
    if args.input_folder:
        return [
            Path(p)
            for p in sorted(glob.glob(f"{args.input_folder}/*.pkl"))[: args.file_number]
        ]
    raise SystemExit("Either --input-file or --input-folder must be provided.")


def validate_replay_args(args: argparse.Namespace) -> None:
    if args.speed <= 0:
        raise ValueError("--speed must be greater than zero")
    if args.parallel <= 0:
        raise ValueError("--parallel must be greater than zero")
    if args.timeout <= 0:
        raise ValueError("--timeout must be greater than zero")


def expected_outputs(request: dict, recorded) -> int | None:
    """Count native /generate response rows from the wire request."""
    text = request.get("text")
    ids = request.get("input_ids")
    embeds = request.get("input_embeds")
    if isinstance(text, (list, str)):
        prompts = len(text) if isinstance(text, list) else 1
    elif isinstance(ids, list):
        prompts = len(ids) if ids and isinstance(ids[0], list) else 1
    elif isinstance(embeds, list) and embeds and embeds[0]:
        prompts = len(embeds) if isinstance(embeds[0][0], list) else 1
    else:
        return len(recorded) if isinstance(recorded, list) else None

    params = request.get("sampling_params") or {}
    if isinstance(params, list):
        params = params[0]  # Native batches require the same n for each prompt.
    width = params.get("beam_width")
    samples = 1 if isinstance(width, int) and width > 1 else params.get("n", 1)
    return prompts * samples if type(samples) is int and samples > 0 else None


def response_outputs(response: requests.Response, stream: bool):
    """Yield native /generate outputs with their optional batch index."""
    if not stream:
        body = response.json()
        if isinstance(body, list):
            yield from enumerate(body)
        else:
            yield None, body
        return

    for line in response.iter_lines():
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            return
        output = json.loads(payload)
        yield output.get("index"), output
    raise ValueError("stream ended before [DONE]")


def run_one_request(
    record: Record,
    args: argparse.Namespace,
    replay_init_time: float,
    base_time: float,
    idx: int,
) -> None:
    req, output, start_time, end_time = record
    relative_start = start_time - base_time
    delay = replay_init_time + relative_start / args.speed - time.monotonic()
    if delay > 0:
        time.sleep(delay)

    json_data = request_to_json_data(req)
    if args.ignore_eos:
        params = json_data.get("sampling_params")
        if params is None:
            params = json_data["sampling_params"] = {}
        groups = params if isinstance(params, list) else [params]
        recorded = output if isinstance(output, list) else [output]
        for i, group in enumerate(groups):
            group["ignore_eos"] = True
            if len(recorded) == len(groups):
                completion_tokens = (
                    recorded[i].get("meta_info", {}).get("completion_tokens")
                )
                if completion_tokens:
                    group["max_new_tokens"] = completion_tokens

    expected = expected_outputs(json_data, output)
    t0 = time.monotonic()
    stream = bool(json_data.get("stream"))
    base_url = getattr(args, "base_url", None) or f"http://{args.host}:{args.port}"
    token = getattr(args, "token", None)
    response = requests.post(
        f"{base_url.rstrip('/')}/generate",
        headers={"Authorization": f"Bearer {token}"} if token else {},
        json=json_data,
        timeout=args.timeout,
        stream=stream,
    )
    try:
        response.raise_for_status()
        outputs = {}
        for index, output in response_outputs(response, stream):
            if "error" in output:
                raise ValueError(f"request {idx} API error: {output['error']}")
            meta = output["meta_info"]
            reason = meta.get("finish_reason")
            if isinstance(reason, dict) and reason.get("type") == "abort":
                raise ValueError(
                    f"request {idx} rid={meta.get('id')} aborted: {reason}"
                )
            if index is not None:
                if (
                    type(index) is not int
                    or index < 0
                    or (expected is not None and index >= expected)
                ):
                    raise ValueError(f"request {idx} has invalid output index {index}")
            elif expected is not None and expected > 1:
                # Older captures can identify interleaved outputs by RID alone.
                index = meta.get("id")
                if not isinstance(index, str) or not index:
                    raise ValueError(f"request {idx} has an unidentified batch output")
            outputs[index] = meta
        if any(isinstance(key, str) for key in outputs) and any(
            isinstance(key, int) for key in outputs
        ):
            raise ValueError(f"request {idx} mixes indexed and unindexed batch outputs")
        if not outputs or any(
            "finish_reason" in meta and meta["finish_reason"] is None
            for meta in outputs.values()
        ):
            raise ValueError(f"request {idx} has no final generation result")
        if expected is not None and len(outputs) != expected:
            raise ValueError(
                f"request {idx} returned {len(outputs)} of {expected} expected outputs"
            )
    finally:
        response.close()

    elapsed = round(time.monotonic() - t0, 3)
    for index, meta in outputs.items():
        row = {
            "idx": idx,
            "status_code": response.status_code,
            "elapsed_seconds": elapsed,
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": meta.get("completion_tokens"),
            "rid": meta.get("id"),
        }
        if isinstance(index, int):
            row["batch_index"] = index
        print(json.dumps(row, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay a trusted SGLang request dump or crash dump directly over HTTP."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--base-url",
        help="Serving API URL including any path prefix; overrides --host and --port",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("SGLANG_BEARER_TOKEN"),
        help="Serving API bearer key (default: SGLANG_BEARER_TOKEN)",
    )
    parser.add_argument("--input-folder", default=None)
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--file-number", type=int, default=1)
    parser.add_argument("--req-number", type=int, default=1_000_000)
    parser.add_argument("--req-start", type=int, default=0)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    try:
        validate_replay_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    files = iter_files(args)
    print(f"Replay files: {[str(p) for p in files]}")

    records: list[Record] = []
    for path in files:
        records.extend(load_records(path))

    records.sort(key=lambda x: x[-2])
    records = records[args.req_start : args.req_start + args.req_number]
    print(f"Replay requests: {len(records)}")
    if not records:
        print("No requests found.")
        return 0
    base_time = records[0][-2]
    print(
        "Base time: " + datetime.fromtimestamp(base_time).strftime("%Y-%m-%d %H:%M:%S")
    )

    replay_init_time = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = []
        for idx, record in enumerate(records):
            futures.append(
                executor.submit(
                    run_one_request, record, args, replay_init_time, base_time, idx
                )
            )
        for future in futures:
            future.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
