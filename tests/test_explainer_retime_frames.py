"""Exercise the retimer through the same project files a narrator uses."""
import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "skills/sglang-explainer-video/scripts/retime_frames.py"


def test_inline_registration_and_preflight(tmp_path):
    root = tmp_path / "compositions/frames"
    root.mkdir(parents=True)
    frames = [root / name for name in ("00-cover.html", "01-code.html")]
    inline = 'window.__timelines=window.__timelines||{};window.__timelines["cover"]=tl;finish();'
    frames[0].write_text(inline)
    frames[1].write_text("no timeline")
    meta = tmp_path / "audio_meta.json"
    meta.write_text(json.dumps({"voices": [{"frame": n, "duration_s": 1, "words": []} for n in (1, 2)]}))
    command = [sys.executable, str(SCRIPT), "--project", str(tmp_path), "--ref-meta", str(meta)]
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode and "01-code" in failed.stderr
    assert frames[0].read_text() == inline

    frames[1].write_text('\n  window.__timelines["code"] = tl;')
    subprocess.run(command, check=True)
    assert frames[0].read_text().startswith('window.__timelines=window.__timelines||{};')
    assert frames[0].read_text().endswith('window.__timelines["cover"] = outer;finish();')
    assert frames[1].read_text().endswith('window.__timelines["code"] = outer;')
    rendered = [frame.read_bytes() for frame in frames]
    subprocess.run(command, check=True)
    assert [frame.read_bytes() for frame in frames] == rendered
