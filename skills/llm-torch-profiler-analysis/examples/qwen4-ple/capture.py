"""Collect comparable native SGLang generation and staged profiler results."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen


def post(url, payload, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(url, json.dumps(payload).encode("utf-8"), headers)
    with urlopen(request, timeout=600) as response:
        return response.read()


def generate(url, prompts):
    # Fixed, unequal prompt lengths expose the ragged prefill path.
    payload = {
        "input_ids": prompts,
        "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
        "return_logprob": True,
    }
    start = time.perf_counter()
    body = json.loads(post(url + "/generate", payload))
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert len(body) == len(prompts)
    results = []
    for item in body:
        meta = item["meta_info"]
        token_ids = [entry[1] for entry in meta["output_token_logprobs"]]
        assert meta["completion_tokens"] == len(token_ids) == 8
        results.append(
            {"prompt_tokens": meta["prompt_tokens"], "output_ids": token_ids}
        )
    return results, elapsed_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31233")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    key = os.environ["SGLANG_ADMIN_API_KEY"]

    texts = [
        "The capital of France is",
        "Return only the next integer in this list: 2, 4, 6, 8, 10,",
    ]
    # SGLang sends pre-tokenized requests to the scheduler as one batch.
    prompts = [
        json.loads(post(args.url + "/tokenize", {"prompt": text}))["tokens"]
        for text in texts
    ]
    generate(args.url, prompts)
    generate(args.url, prompts)
    timings = []
    responses = []
    for _ in range(7):
        actual, elapsed_ms = generate(args.url, prompts)
        responses.append(actual)
        timings.append(round(elapsed_ms, 3))
    post(
        args.url + "/start_profile",
        {
            "output_dir": str(directory),
            "profile_id": "qwen4-ple",
            "profile_by_stage": True,
            "activities": ["CPU", "GPU"],
            "num_steps": 1,
            "with_stack": False,
            "record_shapes": False,
        },
        key,
    )
    actual, _ = generate(args.url, prompts)
    profiled = actual
    # The rank writer flushes at a stage transition / next forward.
    generate(args.url, prompts)
    report = {
        "input_ids": prompts,
        "responses": responses,
        "profiled_responses": profiled,
        "unprofiled_batch_wall_ms": timings,
    }
    (directory / "requests.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
