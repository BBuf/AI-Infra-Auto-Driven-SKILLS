import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


def test_revoice_uses_active_skill_with_an_existing_custom_setup(tmp_path):
    root = tmp_path / "project with spaces"
    frames = root / "compositions/frames"
    frames.mkdir(parents=True)
    (root / "assets/voice").mkdir(parents=True)
    (root / "SCRIPT.md").touch()
    (root / "STORYBOARD.md").write_text("## Frame 1\n- src: compositions/frames/00-cover.html\n")
    (frames / "00-cover.html").write_text('window.__timelines["cover"] = tl;')
    meta = json.dumps({"voices": [{"frame": 1, "duration_s": 2, "words": []}]})
    for name in ("audio_meta.json", "audio_meta.built.json"):
        (root / name).write_text(meta)
    runtime = tmp_path / "runtime with spaces"
    runtime.mkdir()
    (runtime / "env.sh").write_text(
        "export SEV_SKILL=/previous-installation\n"
        "export HF_MEDIA_ENGINE=$SEV_SKILL/scripts/edge_tts_engine.mjs\n"
        f"export SEV_PY={shlex.quote(sys.executable)}\n"
    )
    script = Path(__file__).resolve().parents[1] / "skills/sglang-explainer-video/scripts/revoice.sh"
    command = ["bash", str(script), root.name, "retime"]
    env = {**os.environ, "SGLANG_VIDEO_HOME": str(runtime), "SKIP_TTS": "1"}
    for _ in range(2):
        subprocess.run(command, cwd=tmp_path, env=env, check=True)
        assert (frames / "00-cover.html").read_text().count("var WARP = ") == 1
