"""Plugin packaging invariants; versions and prose are not frozen."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_plugin_and_marketplace_agree():
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    marketplace = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    entry = next(p for p in marketplace["plugins"] if p["name"] == plugin["name"])
    assert entry["version"] == plugin["version"]


def test_plugin_discovers_all_published_skills():
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    directories = ["skills", *plugin.get("skills", [])]
    discovered = []
    for directory in directories:
        path = ROOT / directory
        direct = path / "SKILL.md"
        discovered.extend([direct] if direct.is_file() else path.glob("*/SKILL.md"))
    published = list((ROOT / "skills").rglob("SKILL.md"))
    published.append(ROOT / "model-pr-optimization-history/SKILL.md")
    assert sorted(discovered) == sorted(published)
