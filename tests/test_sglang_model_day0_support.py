import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / "skills" / "model-optimization" / "sglang-model-day0-support"


def load_script(name: str):
    path = SKILL_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


collector = load_script("collect_public_pr_evidence")

PR_PAYLOAD = {
    "number": 12345,
    "html_url": "https://github.com/sgl-project/sglang/pull/12345",
    "title": "Add example model",
    "state": "closed",
    "draft": False,
    "created_at": "2026-07-27T00:00:00Z",
    "updated_at": "2026-07-28T00:00:00Z",
    "closed_at": "2026-07-28T00:00:00Z",
    "merged_at": "2026-07-28T00:00:00Z",
    "head": {"sha": "a" * 40},
    "base": {"sha": "b" * 40},
    "additions": 12,
    "deletions": 3,
    "changed_files": 1,
}
FILE_PAYLOAD = [
    {
        "filename": "python/sglang/srt/models/example.py",
        "status": "added",
        "additions": 12,
        "deletions": 3,
        "changes": 15,
    }
]


def test_parse_public_pr_url_accepts_allowed_repo():
    parsed = collector.parse_pr_url(
        "https://github.com/sgl-project/sglang/pull/23882",
        {"sgl-project/sglang"},
    )
    assert parsed.repository == "sgl-project/sglang"
    assert parsed.number == 23882


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/sgl-project/sglang/pull/23882",
        "https://example.com/sgl-project/sglang/pull/23882",
        "https://github.com/private/example/pull/1",
    ],
)
def test_parse_public_pr_url_rejects_unapproved_inputs(url):
    with pytest.raises(ValueError):
        collector.parse_pr_url(url, {"sgl-project/sglang"})


def test_build_record_is_mechanical_only():
    record = collector.build_record(
        PR_PAYLOAD,
        FILE_PAYLOAD,
        captured_at="2026-07-28T00:00:00Z",
    )
    assert record["state"] == "merged"
    assert record["head_sha"] == "a" * 40
    assert record["files"][0]["filename"] == "python/sglang/srt/models/example.py"
    assert "motivation" not in record
    assert "implementation" not in record
    assert "performance" not in record


validator = load_script("validate_day0_bundle")

COMPLETE_FILES = {
    "scope-contract.md": """# Day-0 Scope Contract

## Release Cut
Model and source revisions are immutable.
## Required Capabilities
Text, tools, multimodal, and PD are required.
## Out of Scope
CPU performance tuning is post-Day-0.
""",
    "architecture-gap-map.md": """# Architecture Gap Map

## Capability Classification
Model loading is day0-required.
## Evidence
- Evidence: https://github.com/sgl-project/sglang/pull/23882 | state: merged | head: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa | limitation: public support baseline only
""",
    "pr-dag.md": """# Pull Request DAG

## Dependencies
Infrastructure precedes the model spine.
## Merge Gates
Protocol and state tests gate publication.
""",
    "validation-matrix.md": """# Validation Matrix

## Risk Pairs
Speculative decoding crosses recurrent state.
## Required Lanes
TP and PD lanes are required.
""",
    "release-lock.md": """# Release Lock

## Source Revisions
All revisions are immutable.
## Artifacts
Public source and image are locked.
## Limitations
Only documented hardware is covered.
""",
    "pr-body.md": """# Public Pull Request Body

## Summary
Add the fictional model.
## Validation
Load, protocol, state, topology, and quality gates pass.
## Limitations
Only documented hardware is covered.
## Evidence
- Evidence: https://github.com/sgl-project/sglang/pull/23882 | state: merged | head: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa | limitation: public support baseline only
""",
    "follow-up-ledger.md": """# Post-Day-0 Follow-up Ledger

## Open Fixes
No release blockers remain.
## Performance Work
Kernel tuning is tracked separately.
## Experiments and Reverts
Experiments are not shipped behavior.
""",
    "sanitization-report.md": """# Sanitization Report

## Public Evidence
All evidence is public upstream evidence.
## Denylist Result
No forbidden entries were found.
""",
}


def write_complete_bundle(root: Path) -> None:
    for name, content in COMPLETE_FILES.items():
        (root / name).write_text(content, encoding="utf-8")


def test_complete_bundle_passes(tmp_path):
    write_complete_bundle(tmp_path)
    assert validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, []) == []


@pytest.mark.parametrize(
    "revision",
    ["main", "`v1.2.0`", "abcdef1", "", "[main](https://github.com/a/b/blob/main/file)",
     f"https://github.com/a/other/commit/{'a' * 40}"],
)
def test_public_release_table_reports_the_unpinned_revision(tmp_path, revision):
    write_complete_bundle(tmp_path)
    table = (
        "| Component | Public source | Immutable revision |\n"
        "| --- | --- | --- |\n"
        f"| Model | `https://huggingface.co/Qwen/model` | `{'a' * 40}` |\n"
        f"| Template | [file](https://github.com/a/b) | {revision} |\n"
        f"| Tokenizer | https://huggingface.co/Qwen/model | [snapshot](https://huggingface.co/Qwen/model/tree/{'a' * 40}) |\n"
        "| Wheel | https://pypi.org/project/example | 1.2.3 |\n"
    )
    lock = tmp_path / "release-lock.md"
    text = lock.read_text().replace("All revisions are immutable.", table)
    lock.write_text(text)
    [finding] = validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, [])
    bad_line = next(i for i, row in enumerate(text.splitlines(), 1) if row.startswith("| Template"))
    assert "release-lock.md" in finding and f"line {bad_line}" in finding
    template = "| Template | [file](https://github.com/a/b) | "
    lock.write_text(text.replace(template + revision, template + "b" * 40))
    assert validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, []) == []


@pytest.mark.parametrize(
    "source,revision,valid",
    [
        ("huggingface.co/datasets/org/data", "hf.co/datasets/org/data/tree/REV", True),
        ("hf.co/spaces/org/app", "huggingface.co/api/spaces/org/app/revision/REV", True),
        ("huggingface.co/datasets/org/data", "hf.co/datasets/org/other/tree/REV", False),
        ("huggingface.co/org/app", "hf.co/spaces/org/app/tree/REV", False),
        ("github.com/org/code", "github.com/org/code/resolve/REV/file.py", False),
        ("hf.co/org/model", "hf.co/org/model/raw/REV/file.py", True),
        ("hf.co/org/model", "hf.co/org/model/revision/REV", False),
        ("github.com/org/code", "github.com/org/code/blob/REV/file.py", True),
        ("github.com/org/code/blob/" + "b" * 40 + "/config", "github.com/org/code/tree/REV", False),
        ("hf.co/org/model/resolve/" + "a" * 40 + "/config.json", "hf.co/org/model/tree/REV", True),
        ("raw.githubusercontent.com/org/code/REV/file", "github.com/org/code/commit/REV", True),
        ("github.com/org/code", "raw.githubusercontent.com/org/code/REV/config.json", True),
        ("api.github.com/repos/org/code/contents/config.json?ref=" + "b" * 40, "github.com/org/code/tree/REV", False),
        ("raw.githubusercontent.com/org/code/" + "b" * 40 + "/file", "github.com/org/code/commit/REV", False),
        ("github.com/org/code", "api.github.com/repos/org/code/contents/config.json?ref=REV", True),
        ("raw.githubusercontent.com/org/code/main/file", "raw.githubusercontent.com/org/code/main/file", False),
        ("github.com/org/code", "api.github.com/repos/org/code/git/blobs/REV", False),
        ("hf.co/legacy", "huggingface.co/legacy/resolve/REV/config.json", True),
    ],
)
def test_release_lock_commit_link_uses_the_source_repository(tmp_path, source, revision, valid):
    write_complete_bundle(tmp_path)
    lock = tmp_path / "release-lock.md"
    table = ("| Public source | Immutable revision |\n|---|---|\n"
             f"| https://{source.replace('REV', 'a' * 40)} | [snapshot](https://{revision.replace('REV', 'a' * 40)}) |")
    lock.write_text(lock.read_text().replace("All revisions are immutable.", table))
    findings = validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, [])
    assert (findings == []) == valid


def test_missing_file_and_placeholder_are_reported_together(tmp_path):
    write_complete_bundle(tmp_path)
    (tmp_path / "release-lock.md").unlink()
    (tmp_path / "scope-contract.md").write_text(
        "# Day-0 Scope Contract\n\n## Release Cut\n{{MODEL_ID}}\n",
        encoding="utf-8",
    )
    findings = validator.validate_bundle(
        tmp_path,
        {"sgl-project/sglang"},
        [],
    )
    assert any("missing required file: release-lock.md" in item for item in findings)
    assert any("unresolved placeholder" in item for item in findings)


def test_private_url_absolute_path_ip_and_denylist_are_rejected(tmp_path):
    write_complete_bundle(tmp_path)
    append = "\n".join(
        (
            "",
            "https://github.com/private/example/pull/1",
            "".join(("/", "home", "/example/model")),
            ".".join(("192", "0", "2", "10")),
            "forbidden-release-token",
            "",
        )
    )
    with (tmp_path / "pr-body.md").open("a", encoding="utf-8") as handle:
        handle.write(append)
    findings = validator.validate_bundle(
        tmp_path,
        {"sgl-project/sglang"},
        ["forbidden-release-token"],
    )
    assert any("repository is not allowed" in item for item in findings)
    assert any("absolute private path" in item for item in findings)
    assert any("IP address" in item for item in findings)
    assert any("denylist entry" in item for item in findings)


def test_open_evidence_requires_head_and_limitation(tmp_path):
    write_complete_bundle(tmp_path)
    path = tmp_path / "architecture-gap-map.md"
    path.write_text(
        path.read_text(encoding="utf-8")
        + "\n- Evidence: https://github.com/sgl-project/sglang/pull/32541"
        " | state: open\n",
        encoding="utf-8",
    )
    findings = validator.validate_bundle(
        tmp_path,
        {"sgl-project/sglang"},
        [],
    )
    assert any("open evidence requires immutable head" in item for item in findings)
    assert any("open evidence requires limitation" in item for item in findings)


def test_case_studies_use_only_public_sglang_pr_urls():
    for path in (SKILL_ROOT / "references").glob("*case-study.md"):
        text = path.read_text(encoding="utf-8")
        urls = re.findall(
            r"https://github\.com/[^\s)]+/pull/[0-9]+",
            text,
        )
        assert urls
        assert all(
            url.startswith("https://github.com/sgl-project/sglang/pull/")
            for url in urls
        )


@pytest.mark.parametrize(
    "api_state,merged_at,expected_state,expected_evidence_state",
    [
        ("open", None, "open", "open"),
        ("closed", None, "closed", "closed-unmerged"),
        ("closed", "2026-07-28T00:00:00Z", "merged", "merged"),
    ],
)
def test_collected_state_round_trips_into_bundle(
    tmp_path, api_state, merged_at, expected_state, expected_evidence_state
):
    payload = dict(PR_PAYLOAD, state=api_state, merged_at=merged_at, merge_commit_sha="c" * 40)
    record = collector.build_record(payload, FILE_PAYLOAD, captured_at="2026-07-28T00:00:00Z")
    assert record["state"] == expected_state
    assert record["evidence_state"] == expected_evidence_state
    assert record["merge_commit_sha"] == ("c" * 40 if merged_at else None)
    write_complete_bundle(tmp_path)
    with (tmp_path / "pr-body.md").open("a") as handle:
        for state in {record["evidence_state"], record["state"]}:
            handle.write(f'\n- Evidence: {record["url"]} | state: {state} | head: {record["head_sha"]} | limitation: metadata only\n')
    assert validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, []) == []


@pytest.mark.parametrize("issue", ["missing", "duplicate", "head", "base", "merged", "rest-limit"])
def test_incomplete_or_changing_pr_preserves_existing_output(tmp_path, monkeypatch, issue):
    first = dict(PR_PAYLOAD, state="open", merged_at=None, changed_files=2)
    second = dict(first)
    files = [*FILE_PAYLOAD, dict(FILE_PAYLOAD[0], filename="second.py")]
    if issue == "missing":
        files.pop()
    elif issue == "duplicate":
        files[1] = files[0]
    elif issue in {"head", "base"}:
        second[issue] = {"sha": "c" * 40}
    elif issue == "merged":
        second.update(state="closed", merged_at="2026-07-28T01:00:00Z")
    else:
        first["changed_files"] = 3001
    responses = iter([first, files, second])
    monkeypatch.setattr(collector, "_gh_api", lambda _: next(responses))
    destination = tmp_path / "evidence.json"
    destination.write_bytes(b"previous evidence\n")
    with pytest.raises(ValueError, match="inventory|changed during collection|REST limit"):
        collector.main([PR_PAYLOAD["html_url"], "--output", str(destination)])
    assert destination.read_bytes() == b"previous evidence\n"


def test_bundled_case_study_records_work_in_a_release_bundle(tmp_path):
    write_complete_bundle(tmp_path)
    with (tmp_path / "architecture-gap-map.md").open("a") as handle:
        for path in (SKILL_ROOT / "references").glob("*case-study.md"):
            for line in path.read_text().splitlines():
                if line.startswith("- Evidence:"):
                    handle.write("\n" + line + "\n")
    assert validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, []) == []


def test_evidence_record_requires_the_pr_url_itself(tmp_path):
    write_complete_bundle(tmp_path)
    with (tmp_path / "architecture-gap-map.md").open("a") as handle:
        handle.write(f'\n- Evidence: {PR_PAYLOAD["html_url"]}/files | state: merged | head: {"a" * 40} | limitation: example\n')
    findings = validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, [])
    assert any("malformed evidence record" in message for message in findings)


@pytest.mark.parametrize(("identifier", "verified", "valid"), [
    ("registry.example:5000/sglang:release@sha256:" + "a" * 64, "yes (amd64)", True),
    ("org/runtime@sha512:" + "b" * 128, "verified", True),
    ("[2001:db8::1]:5000/infra/sglang_cuda:RC1@sha256:" + "a" * 64, "yes", True),
    (":latest@sha256:" + "a" * 64, "yes", False),
    ("/:@sha256:" + "b" * 64, "yes", False),
    ("org/runtime:release", "pending", True),
    ("org/runtime:release", "yes", False),
    ("org/runtime@sha256:abcd", "passed", False),
    ("sha256:" + "a" * 64, "true", False),
])
def test_release_lock_checks_identity_of_verified_images(tmp_path, identifier, verified, valid):
    write_complete_bundle(tmp_path)
    lock = tmp_path / "release-lock.md"
    table = ("| Verified | Build/source relation | Artifact | Public identifier |\n"
             "| --- | --- | --- | --- |\n"
             f"| {verified} | Built from `{'a' * 40}` | Container image | `{identifier}` |\n"
             "| yes | release | Weights | repository/model |\n")
    lock.write_text(lock.read_text().replace("## Artifacts", "## Artifacts\n\n" + table))
    findings = validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, [])
    assert (findings == []) == valid
    if not valid:
        assert len(findings) == 1 and "manifest digest" in findings[0]


@pytest.mark.parametrize(
    "component,source,revision,valid",
    [
        ("Model", "`Qwen/Qwen3-8B`", "main", False),
        ("Tokenizer/processor", "Qwen/Qwen3-8B", "v1", False),
        ("Draft checkpoint", "org/draft", "", False),
        ("Target weights", "org/target@main", "a" * 40, False),
        ("Model", "Qwen/Qwen3-8B", f"https://hf.co/Qwen/Qwen3-4B/tree/{'a' * 40}", False),
        ("Tokenizer", "org/model", f"https://hf.co/datasets/org/model/tree/{'a' * 40}", False),
        ("Draft", "org/draft@" + "b" * 40, "a" * 40, False),
        ("Model", "Qwen/Qwen3-8B", f"[pin](https://hf.co/Qwen/Qwen3-8B/tree/{'a' * 40})", True),
        ("Tokenizer/processor", "`org/model@" + "a" * 40 + "`", "A" * 40, True),
        ("Model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "`" + "a" * 40 + "`", True),
        ("Dependency", "org/package", "1.2.3", True),
    ],
)
def test_shorthand_hub_release_lock(tmp_path, component, source, revision, valid):
    write_complete_bundle(tmp_path)
    table = (
        "| Component | Public source | Immutable revision |\n"
        "| --- | --- | --- |\n"
        f"| {component} | {source} | {revision} |\n"
    )
    lock = tmp_path / "release-lock.md"
    lock.write_text(lock.read_text().replace("All revisions are immutable.", table))
    findings = validator.validate_bundle(tmp_path, {"sgl-project/sglang"}, [])
    if valid:
        assert findings == []
    else:
        assert len(findings) == 1
        assert "immutable Git commit matching the public source" in findings[0]
