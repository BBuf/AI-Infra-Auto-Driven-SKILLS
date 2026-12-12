from pathlib import Path
import runpy

SCRIPT = Path(__file__).resolve().parents[1] / "skills/llm-serving-auto-benchmark/scripts/normalize_serving_result.py"
normalize = runpy.run_path(str(SCRIPT))["normalize"]


def test_itl_inputs_follow_benchmark_client_not_server():
    metadata = {"framework": "vllm", "workload": {"streaming": True}}
    raw = {"completed": 1, "total_output_tokens": 5, "total_throughput": 8,
           "output_throughput": 5, "backend": "sglang-oai", "accept_length": 2.0,
           "median_itl_ms": 10, "itls": [[0.03, 0.01]], "generated_texts": ["private"]}
    metadata["sglang_itl_inputs"] = {"backend": "stale", "accept_length": 7}
    missing = dict(raw)
    del missing["median_itl_ms"]
    assert "sglang_itl_inputs" not in normalize(missing, metadata, "sglang", 1)
    assert metadata["sglang_itl_inputs"]["backend"] == "stale"
    result = normalize(raw, metadata, "sglang", 1)
    assert result["sglang_itl_inputs"] == {"backend": "sglang-oai", "accept_length": 2.0}
    assert result["metrics"]["p50_itl_ms"] == 10
    assert "private" not in str(result)
    assert "sglang_itl_inputs" not in normalize(raw, {"workload": {"streaming": False}}, "sglang", 1)
    assert "sglang_itl_inputs" not in normalize(dict(raw, total_token_throughput=8), metadata, "vllm", 1)
    for length in [True, -1, float("nan"), float("inf"), None]:
        row = normalize(dict(raw, accept_length=length), metadata, "sglang", 1)
        assert row["sglang_itl_inputs"] == {"backend": "sglang-oai"}
