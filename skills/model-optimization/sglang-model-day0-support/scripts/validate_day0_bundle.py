#!/usr/bin/env python3
"""Validate a resolved, public SGLang model Day-0 support bundle."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterator, Sequence
from urllib.parse import parse_qs, urlsplit

REQUIRED_FILES = {
    "scope-contract.md": (
        "# Day-0 Scope Contract",
        "## Release Cut",
        "## Required Capabilities",
        "## Out of Scope",
    ),
    "architecture-gap-map.md": (
        "# Architecture Gap Map",
        "## Capability Classification",
        "## Evidence",
    ),
    "pr-dag.md": (
        "# Pull Request DAG",
        "## Dependencies",
        "## Merge Gates",
    ),
    "validation-matrix.md": (
        "# Validation Matrix",
        "## Risk Pairs",
        "## Required Lanes",
    ),
    "release-lock.md": (
        "# Release Lock",
        "## Source Revisions",
        "## Artifacts",
        "## Limitations",
    ),
    "pr-body.md": (
        "# Public Pull Request Body",
        "## Summary",
        "## Validation",
        "## Limitations",
        "## Evidence",
    ),
    "follow-up-ledger.md": (
        "# Post-Day-0 Follow-up Ledger",
        "## Open Fixes",
        "## Performance Work",
        "## Experiments and Reverts",
    ),
    "sanitization-report.md": (
        "# Sanitization Report",
        "## Public Evidence",
        "## Denylist Result",
    ),
}

PLACEHOLDER_PATTERN = re.compile(r"\{\{[^{}\n]+\}\}")
UNRESOLVED_WORD_PATTERN = re.compile(r"\b(?:TBD|TODO)\b", re.IGNORECASE)
PR_URL_PATTERN = re.compile(
    r"https://github\.com/" r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)/?"
)
EVIDENCE_PATTERN = re.compile(
    r"^- Evidence:\s+"
    r"(https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/"
    r"pull/[1-9][0-9]*/?)"
    r"(?P<fields>[ \t]*\|[^\n]*)$",
    re.MULTILINE,
)
PRIVATE_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])/(?:Users|home|data|workspace|mnt)/[^\s`)\]]+"
    r"|[A-Za-z]:\\Users\\[^\s`)\]]+"
)
IPV4_PATTERN = re.compile(r"(?<![0-9])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9])")
SSH_GIT_PATTERN = re.compile(r"(?:git" + r"@|ssh://)", re.IGNORECASE)
SECRET_PATTERNS = (
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE),
    re.compile(
        r"\b(?:password|passwd|api[_-]?key|access[_-]?token)" r"\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
)
VALID_EVIDENCE_STATES = {"open", "merged", "closed-unmerged", "closed", "reverted"}
GIT_URL = re.compile(
    r"https://(?:github\.com|raw\.githubusercontent\.com|api\.github\.com/repos|huggingface\.co|hf\.co)/[^\s`<>()[\]]+",
    re.I,
)
HUB_MODEL_ID = re.compile(
    r"(?P<repo>[A-Za-z0-9_][\w.-]*/[A-Za-z0-9_][\w.-]*)(?:@(?P<ref>[^\s]+))?",
    re.ASCII,
)
MODEL_COMPONENT = re.compile(
    r"\b(?:model|weights?|target|draft|checkpoint|tokenizer|processor)\b", re.I
)
COMMIT_SHA = re.compile(r"[0-9a-fA-F]{40}")
# Docker Distribution pull references. The last path component is always a
# repository name; a registry host, port and image tag are optional.
REGISTRY_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
REGISTRY_HOST = (
    rf"(?:{REGISTRY_LABEL}(?:\.{REGISTRY_LABEL})*|\[[0-9A-Fa-f:]+\])(?::[0-9]+)?"
)
IMAGE_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
IMAGE_DIGEST_REF = re.compile(
    rf"(?:{REGISTRY_HOST}/)?{IMAGE_COMPONENT}(?:/{IMAGE_COMPONENT})*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?"
    r"@(?:sha256:[0-9a-f]{64}|sha384:[0-9a-f]{96}|sha512:[0-9a-f]{128})"
)


def _finding(filename: str, message: str) -> str:
    return f"{filename}: {message}"


def _valid_ipv4(value: str) -> bool:
    return all(int(part) <= 255 for part in value.split("."))


def _git_url_parts(url: str) -> tuple[str, str]:
    """Return repository identity and a full revision if the URL pins one."""
    parsed = urlsplit(url)
    parts = parsed.path.strip("/").split("/")
    if parsed.hostname in {"github.com", "raw.githubusercontent.com", "api.github.com"}:
        if parsed.hostname == "api.github.com":
            parts = parts[1:]  # /repos/{owner}/{repo}/contents/{path}
        if len(parts) < 2:
            return "", ""
        repo = f"github.com/{parts[0]}/{parts[1].removesuffix('.git')}".lower()
        tail = parts[2:]
        if parsed.hostname == "raw.githubusercontent.com":
            sha = tail[0] if len(tail) >= 2 and COMMIT_SHA.fullmatch(tail[0]) else ""
            return repo, sha
        if parsed.hostname == "api.github.com":
            refs = parse_qs(parsed.query).get("ref", [])
            if (
                len(tail) >= 2
                and tail[0] == "contents"
                and len(refs) == 1
                and COMMIT_SHA.fullmatch(refs[0])
            ):
                return repo, refs[0]
            return repo, ""
        routes = {"commit", "tree", "blob", "raw"}
    else:
        kind = "models"
        routes = {"commit", "tree", "blob", "raw", "resolve"}
        if parts[0] == "api":
            if len(parts) < 3 or parts[1] not in {"models", "datasets", "spaces"}:
                return "", ""
            kind, parts = parts[1], parts[2:]
            routes = {"revision"}
        elif parts[0] in {"datasets", "spaces"}:
            kind, parts = parts[0], parts[1:]
        if not parts:
            return "", ""
        # Some Hub repositories have a single name with no owner prefix.
        end = 1 if len(parts) == 1 or parts[1] in routes else 2
        repo = f"huggingface.co/{kind}/" + "/".join(parts[:end])
        tail = parts[end:]
    if len(tail) < 2 or tail[0] not in routes or not COMMIT_SHA.fullmatch(tail[1]):
        return repo, ""
    if tail[0] in {"blob", "raw", "resolve"} and len(tail) < 3:
        return repo, ""
    if tail[0] in {"commit", "revision"} and len(tail) != 2:
        return repo, ""
    return repo, tail[1]


def _parse_evidence_fields(raw_fields: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for segment in raw_fields.split("|"):
        segment = segment.strip()
        if not segment or ":" not in segment:
            continue
        key, value = segment.split(":", 1)
        fields[key.strip().lower()] = value.strip()
    return fields


def _validate_evidence(
    filename: str,
    text: str,
    allowed_repositories: set[str],
) -> list[str]:
    findings: list[str] = []
    evidence_starts = [
        line for line in text.splitlines() if line.startswith("- Evidence:")
    ]
    matches = list(EVIDENCE_PATTERN.finditer(text))
    if len(evidence_starts) != len(matches):
        findings.append(
            _finding(filename, "malformed evidence record; use the canonical syntax")
        )

    for match in matches:
        url = match.group(1).rstrip("/")
        pr_match = PR_URL_PATTERN.fullmatch(url)
        if pr_match is None:
            findings.append(_finding(filename, f"invalid evidence PR URL: {url}"))
            continue
        repository = f"{pr_match.group(1)}/{pr_match.group(2)}"
        if repository not in allowed_repositories:
            findings.append(
                _finding(filename, f"repository is not allowed: {repository}")
            )

        fields = _parse_evidence_fields(match.group("fields"))
        state = fields.get("state", "").lower()
        head = fields.get("head", "")
        limitation = fields.get("limitation", "")

        if state not in VALID_EVIDENCE_STATES:
            findings.append(_finding(filename, "evidence requires a valid state"))

        if not re.fullmatch(r"[0-9a-fA-F]{40}", head):
            if state == "open":
                findings.append(
                    _finding(filename, "open evidence requires immutable head")
                )
            else:
                findings.append(
                    _finding(filename, "evidence requires a 40-hex immutable head")
                )

        if not limitation:
            if state == "open":
                findings.append(_finding(filename, "open evidence requires limitation"))
            else:
                findings.append(_finding(filename, "evidence requires limitation"))
    return findings


def _lock_rows(
    text: str, heading: str, required: set[str]
) -> Iterator[tuple[int, dict[str, str]]]:
    """Read the keyed rows of a release-lock table, including reordered columns."""
    active = False
    columns = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if line.startswith("## "):
            active = line == heading
        if not active or "|" not in line:
            columns = []
            continue
        cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip("|"))]
        headers = [cell.lower() for cell in cells]
        if required.issubset(headers):
            columns = headers
        elif columns:
            yield line_no, dict(zip(columns, cells))


def _validate_release_revisions(text: str) -> list[str]:
    """Check Git snapshots and verified container references in the bundled tables."""
    findings = []
    for line_no, row in _lock_rows(
        text, "## Source Revisions", {"public source", "immutable revision"}
    ):
        public_source = row.get("public source", "").strip("`")
        if source := GIT_URL.search(public_source):
            repo, source_sha = _git_url_parts(source.group())
        elif MODEL_COMPONENT.search(row.get("component", "")) and (
            hub := HUB_MODEL_ID.fullmatch(public_source)
        ):
            # The same owner/name spelling is used for non-Hub packages.
            # Treat it as a model ID only in checkpoint-related rows.
            repo = "huggingface.co/models/" + hub["repo"]
            source_sha = hub["ref"] or ""
        else:
            continue
        ref = row.get("immutable revision", "").strip("`")
        # Accept a Markdown commit link as well as a literal full revision.
        if match := re.fullmatch(r"\[[^\]]+\]\((https://[^\s)]+)\)", ref):
            ref = match[1]
        sha = ref if COMMIT_SHA.fullmatch(ref) else ""
        if GIT_URL.fullmatch(ref):
            snapshot_repo, snapshot_sha = _git_url_parts(ref)
            sha = snapshot_sha if snapshot_repo == repo else ""
        if sha and (not source_sha or source_sha.lower() == sha.lower()):
            continue
        findings.append(
            _finding(
                "release-lock.md",
                f"line {line_no} requires an immutable Git commit matching the public source",
            )
        )
    for line_no, row in _lock_rows(
        text, "## Artifacts", {"artifact", "public identifier", "verified"}
    ):
        kind = row.get("artifact", "").strip("`").casefold()
        status = row.get("verified", "").strip("`").casefold()
        if kind not in {"image", "container image", "runtime image"} or not re.match(
            r"^(?:yes|true|verified|passed)\b", status
        ):
            continue
        identifier = row.get("public identifier", "").strip("`")
        # The digest qualifies the same pull reference, including an optional
        # registry port or tag. A Git SHA in the build column pins only source.
        if not IMAGE_DIGEST_REF.fullmatch(identifier):
            findings.append(
                _finding(
                    "release-lock.md",
                    f"line {line_no} requires a verified image pull reference with its manifest digest",
                )
            )
    return findings


def _validate_text(
    filename: str,
    text: str,
    required_headings: Sequence[str],
    allowed_repositories: set[str],
    denylist: Sequence[str],
) -> list[str]:
    findings: list[str] = []
    lines = set(text.splitlines())
    for heading in required_headings:
        if heading not in lines:
            findings.append(_finding(filename, f"missing required heading: {heading}"))

    for match in PLACEHOLDER_PATTERN.finditer(text):
        findings.append(_finding(filename, f"unresolved placeholder: {match.group(0)}"))
    for match in UNRESOLVED_WORD_PATTERN.finditer(text):
        findings.append(_finding(filename, f"unresolved marker: {match.group(0)}"))

    for match in PR_URL_PATTERN.finditer(text):
        repository = f"{match.group(1)}/{match.group(2)}"
        if repository not in allowed_repositories:
            findings.append(
                _finding(filename, f"repository is not allowed: {repository}")
            )

    if PRIVATE_PATH_PATTERN.search(text):
        findings.append(_finding(filename, "absolute private path detected"))

    if any(_valid_ipv4(match.group(0)) for match in IPV4_PATTERN.finditer(text)):
        findings.append(_finding(filename, "IP address detected"))

    if SSH_GIT_PATTERN.search(text):
        findings.append(_finding(filename, "SSH Git URL detected"))

    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(_finding(filename, "secret-like value detected"))
            break

    for entry in denylist:
        if entry and entry in text:
            findings.append(_finding(filename, f"denylist entry detected: {entry}"))

    findings.extend(_validate_evidence(filename, text, allowed_repositories))
    return findings


def validate_bundle(
    root: Path,
    allowed_repositories: set[str],
    denylist: Sequence[str],
) -> list[str]:
    """Return all independent findings for a Day-0 bundle."""
    root = Path(root)
    if not root.is_dir():
        return [f"bundle directory does not exist: {root}"]

    findings: list[str] = []
    for filename, required_headings in REQUIRED_FILES.items():
        path = root / filename
        if not path.is_file():
            findings.append(f"missing required file: {filename}")
            continue
        text = path.read_text(encoding="utf-8")
        if filename == "release-lock.md":
            findings.extend(_validate_release_revisions(text))
        findings.extend(
            _validate_text(
                filename,
                text,
                required_headings,
                allowed_repositories,
                denylist,
            )
        )
    return findings


def _read_denylist(path: Path | None) -> list[str]:
    if path is None:
        return []
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a resolved public SGLang model Day-0 bundle."
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "--allow-repository",
        action="append",
        dest="allowed_repositories",
        help="Allow a GitHub PR owner/repository; defaults to sgl-project/sglang",
    )
    parser.add_argument(
        "--denylist",
        type=Path,
        help="Uncommitted file containing one forbidden literal per line",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    allowed = set(args.allowed_repositories or {"sgl-project/sglang"})
    findings = validate_bundle(
        args.bundle,
        allowed,
        _read_denylist(args.denylist),
    )
    if args.output_format == "json":
        print(json.dumps({"valid": not findings, "findings": findings}, indent=2))
    elif findings:
        print("Day-0 bundle is invalid:")
        for finding in findings:
            print(f"- {finding}")
    else:
        print("Day-0 bundle is valid.")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
