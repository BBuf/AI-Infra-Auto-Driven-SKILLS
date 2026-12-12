import gzip
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

CASE = Path(__file__).resolve().parents[1] / "skills/llm-torch-profiler-analysis/examples/qwen4-ple"
CHECK = runpy.run_path(str(CASE / "check.py"))


def test_replay_saved_controls_under_optimized_python(tmp_path):
    text = subprocess.check_output([sys.executable, "-O", str(CASE / "check.py"), "--replay"],
                                   cwd=tmp_path, text=True)
    assert text.count("confirmed=True") == 1 and text.count("confirmed=False") == 3
    assert "matching_first_token: 16/16" in text
    assert "identical_full_output: 11/16" in text


def test_corrupt_paired_evidence():
    report = json.loads((CASE / "h200/observations.json").read_text())
    ids = report["fusion-1"]["profiled_responses"][0]["output_ids"]
    ids[0] += 1
    with pytest.raises(ValueError, match="first token"):
        CHECK["token_agreement"](report)
    ids.pop()
    with pytest.raises(ValueError, match="length"):
        CHECK["token_agreement"](report)


def test_duplicate_launch_rejected_before_export(tmp_path):
    path = tmp_path / "EXTEND.json.gz"
    events = [{"cat": "kernel", "name": CHECK[key], "dur": 1}
              for key in ("CONV", "WRITEBACK", "CONV")]
    events.append({"cat": "user_annotation", "name": "step[EXTEND bs=2 toks=30]"})
    path.write_bytes(gzip.compress(json.dumps({"traceEvents": events}).encode()))
    with pytest.raises(ValueError, match="count 2"):
        CHECK["check_trace"](path, tmp_path / "out.gz", True)
