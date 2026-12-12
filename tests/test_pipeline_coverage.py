"""Layer intervals can include both gaps and concurrent kernels."""

import json
from pathlib import Path
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/llm-pipeline-analysis/scripts"


def test_nested_and_disjoint_intervals(tmp_path):
    events = [{"name": "anchor" if i == 0 else "other", "cat": "kernel", "ph": "X",
               "pid": 1, "tid": i, "ts": start * 1000, "dur": dur * 1000}
              for i, (start, dur) in enumerate([(0, 10), (1, 3), (8, 4), (15, 3)])]
    path = tmp_path / "trace.json"
    for extra, expected in [([], "18.00 20.00 15.00 3.00 5.00"),
                            ([dict(events[1], tid=9)], "18.00 23.00 15.00 3.00 8.00")]:
        path.write_text(json.dumps({"traceEvents": list(reversed(events + extra))}))
        for script in ["perfetto_time_mapper.py", "layer_timeline_analyzer.py"]:
            result = subprocess.run([sys.executable, str(SCRIPTS / script), "--trace", str(path),
                                     "--profile", "generic", "--anchor-kernel", "anchor",
                                     "--blocks-per-layer", "1", "--num-layers", "1", "--fwd-pass", "0"],
                                    capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            assert expected in " ".join(result.stdout.split()), result.stdout
