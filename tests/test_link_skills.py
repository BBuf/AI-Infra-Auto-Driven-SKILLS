import json
from pathlib import Path
import re
import runpy
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/link_skills.py"
tool = runpy.run_path(str(SCRIPT))


def test_catalog_and_installed_entrypoints_agree(tmp_path):
    paths = tool["discover"](ROOT)
    readme = (ROOT / "README.md").read_text()
    table = re.findall(r"^\| \[`([a-z0-9-]+)`\]\(([^)]+)\)", readme, re.M)
    assert len(table) == len(paths)
    assert {name: (ROOT / path).resolve() for name, path in table} == paths
    for name, path in paths.items():
        metadata = yaml.safe_load((path / "SKILL.md").read_text().split("---", 2)[1])
        assert metadata["name"] == name and metadata["description"].strip()
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    catalog = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    item, = [p for p in catalog["plugins"] if p["name"] == plugin["name"]]
    assert item["version"] == plugin["version"]
    dest = tmp_path / "client skills"
    command = [sys.executable, SCRIPT, "--dest", dest]
    subprocess.run(command, check=True)
    assert not dest.exists()
    for _ in range(2):
        subprocess.run([*command, "--apply"], check=True)
        assert {p.name: p.resolve() for p in dest.iterdir() if p.is_symlink()} == paths


@pytest.mark.parametrize("kind", ["directory", "dangling", "file", "other"])
def test_conflicting_entry_preserves_existing_install(tmp_path, kind):
    existing = tmp_path / "second"
    if kind == "directory":
        existing.mkdir()
    elif kind == "file":
        existing.write_text("untouched")
    elif kind == "other":
        existing.symlink_to(tmp_path)
    else:
        existing.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="second"):
        tool["install"]({"first": ROOT, "second": ROOT}, tmp_path, apply=True)
    assert list(tmp_path.iterdir()) == [existing]
    if kind == "directory":
        assert not list(existing.iterdir())
    if kind == "file":
        assert existing.read_text() == "untouched"


def test_creation_failure_rolls_back_only_new_links(tmp_path, monkeypatch):
    old = tmp_path / "old"
    old.symlink_to(ROOT)
    original = Path.symlink_to

    def fail_second(self, *args, **kwargs):
        if self.name == "second":
            self.write_text("concurrent writer")
        original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "symlink_to", fail_second)
    with pytest.raises(FileExistsError):
        tool["install"]({"old": ROOT, "first": ROOT, "second": ROOT}, tmp_path, apply=True)
    assert old.is_symlink() and not (tmp_path / "first").is_symlink()
    assert (tmp_path / "second").read_text() == "concurrent writer"
