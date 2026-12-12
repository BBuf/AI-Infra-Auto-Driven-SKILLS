import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "skills/llm-serving-auto-benchmark/scripts/inspect_sglang_recipes.py"


def test_offline_selection_uses_committed_cells_and_keeps_native_environment(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", tmp_path, *args], text=True).strip()

    def cli(*args):
        return json.loads(subprocess.check_output([sys.executable, SCRIPT, "--sglang-repo", tmp_path, *args]))

    git("init", "-q")
    prefix = tmp_path / "python/sglang/cli/_commands"
    prefix.mkdir(parents=True)
    recipe = prefix / "org--model.json"
    cells = [
        {"hw": "b300", "gpus": gpus, "mode": None, "verified": status,
         "env": {"EXAMPLE": "1"}, "command": "sglang serve --model-path org/model", "url": f"https://docs.example/cookbook#mode=spec&tp={gpus}"}
        for gpus, status in [(1, "verified"), (4, "in-progress")]
    ]
    recipe.write_text(json.dumps(cells))
    git("add", ".")
    git("-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-qm", "snapshot")
    sha = git("rev-parse", "HEAD")
    recipe.write_text("[]")
    assert cli("--list-models") == {"sglang_commit": sha, "models": ["org/model"]}
    assert cli("--model", "org/model", "--hw", "b300")["cells"] == cells[:1]
    assert cli("--model", "org/model", "--selector", "tp=1", "--selector", "mode=spec")["cells"] == cells[:1]
    assert cli("--model", "org/model", "--gpus", "4")["cells"] == []
    assert cli("--model", "org/model", "--gpus", "4", "--status", "all")["cells"] == cells[1:]
    assert cli("--summary") == {
        "sglang_commit": sha, "checkpoint_count": 1, "cell_count": 2,
        "by_status": {"in-progress": 1, "verified": 1},
        "by_hardware": {"b300": {"in-progress": 1, "verified": 1}},
    }
    (prefix / "org--second.json").write_text(json.dumps(
        [dict(cells[0], hw="h200", verified="unverified")]))
    git("add", "python/sglang/cli/_commands/org--second.json")
    git("-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-qm", "add a device")
    assert cli("--summary")["by_hardware"]["h200"] == {"unverified": 1}
    assert cli("--summary")["cell_count"] == 3
    assert cli("--summary", "--revision", sha)["cell_count"] == 2
    recipe.write_text('[{"hw":"b300"}]')
    git("-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-qam", "invalid label")
    for options in [[], ["--hw", "b300"]]:
        result = subprocess.run([sys.executable, SCRIPT, "--sglang-repo", tmp_path, "--summary", *options],
                                capture_output=True, text=True)
        assert result.returncode == 2
        assert ("filters require" if options else "verification label") in result.stderr
