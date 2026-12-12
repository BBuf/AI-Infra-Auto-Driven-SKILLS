#!/usr/bin/env python3
"""Read SGLang's committed serving cookbook before choosing a GPU or image."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

CATALOG = "python/sglang/cli/_commands"


def inspect(
    repo: Path,
    revision: str,
    model: str | None,
    hw: str | None,
    gpus: int | None,
    mode: str | None,
    status: str,
    selectors: tuple[tuple[str, str], ...] = (),
    *,
    summary: bool = False,
) -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout

    sha = git(
        "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"
    ).strip()
    paths = git("ls-tree", "-r", "-z", "--name-only", sha, "--", CATALOG).split("\0")
    files = {
        Path(p).stem.replace("--", "/", 1): p
        for p in paths
        if p.endswith(".json") and "--" in Path(p).stem
    }
    if not files:
        raise ValueError(f"{sha} has no JSON recipes under {CATALOG}")
    if summary:
        statuses = Counter()
        devices = {}
        for path in sorted(files.values()):
            cells = json.loads(git("show", f"{sha}:{path}"))
            if not isinstance(cells, list):
                raise ValueError(f"{path}: expected a list of deployment cells")
            for cell in cells:
                if not isinstance(cell, dict) or any(
                    not isinstance(cell.get(k), str) or not cell[k].strip()
                    for k in ("hw", "verified")
                ):
                    raise ValueError(f"{path}: missing hardware or verification label")
                statuses[cell["verified"]] += 1
                devices.setdefault(cell["hw"], Counter())[cell["verified"]] += 1
        return {
            "sglang_commit": sha,
            "checkpoint_count": len(files),
            "cell_count": sum(statuses.values()),
            "by_status": dict(sorted(statuses.items())),
            "by_hardware": {
                key: dict(sorted(values.items()))
                for key, values in sorted(devices.items())
            },
        }
    if model is None:
        return {"sglang_commit": sha, "models": sorted(files)}
    if model not in files:
        raise ValueError(f"model {model!r} is absent from the cookbook at {sha}")
    path = files[model]
    cells = json.loads(git("show", f"{sha}:{path}"))
    matches = [
        cell
        for cell in cells
        if (hw is None or cell["hw"] == hw)
        and (gpus is None or cell["gpus"] == gpus)
        and (mode is None or cell["mode"] == mode)
        and (status == "all" or cell["verified"] == status)
        and all(
            value in parse_qs(urlsplit(cell["url"]).fragment).get(key, [])
            for key, value in selectors
        )
    ]
    return {
        "sglang_commit": sha,
        "source_recipe_file": path,
        "model": model,
        "cells": matches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-repo", type=Path, required=True)
    parser.add_argument(
        "--revision", default="HEAD", help="Source commit, tag or branch"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-models", action="store_true")
    group.add_argument(
        "--summary",
        action="store_true",
        help="Count all committed cells by verification label and hardware",
    )
    group.add_argument("--model", help="Exact Hub owner/model from --list-models")
    parser.add_argument("--hw", help="Hardware key from the native recipe, e.g. gb300")
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--mode", help="Exact native mode, e.g. low-latency")
    parser.add_argument(
        "--status",
        default="verified",
        choices=("verified", "in-progress", "unverified", "all"),
    )
    parser.add_argument(
        "--selector",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Match a cookbook page selector (e.g. strategy=mtp or quant=bf16); repeatable",
    )
    args = parser.parse_args()
    selectors = []
    for item in args.selector:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            parser.error("--selector expects KEY=VALUE")
        selectors.append((key, value))
    if args.model is None and (
        args.hw
        or args.gpus is not None
        or args.mode
        or selectors
        or args.status != "verified"
    ):
        parser.error("cell filters require --model")
    try:
        result = inspect(
            args.sglang_repo,
            args.revision,
            args.model,
            args.hw,
            args.gpus,
            args.mode,
            args.status,
            tuple(selectors),
            summary=args.summary,
        )
    except subprocess.CalledProcessError as exc:
        parser.exit(2, exc.stderr.strip() + "\n")
    except (ValueError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
