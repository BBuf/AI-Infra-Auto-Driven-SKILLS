#!/usr/bin/env python3
"""Prepare a traceable PDF source and release only verified, run-owned image copies."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

SCROLL = "wechat-scroll-ocr-v1"
HISTORY = "wechat-history-capture-v1"
NATIVE = "wechat-native-copy-v1"
NATIVE_UI = re.compile(
    r"ui/(?:(?:[0-9]{6,}-[0-9]{12,}/)?(?:before|anchor|context|end|(?:seek|check|extend)[0-9]{1,3})(?:-[0-9]{12,})?"
    r"|locate-[0-9]{12,}/[0-9]{1,4}|recover-[0-9]{12,}/status|[0-9]{6,}-post-[0-9]{12,}/post"
    r"|seek-receipt-[0-9]{12,}/seek[0-9]{1,4}|group-reopen-[0-9]{12,}/open"
    r"|[0-9]{6,}-repaint-[0-9]{12,}/(?:toggle|context-[0-9]{12,}))\.png"
)
OWNED_PAGE = re.compile(r"(?:evidence/)?pages/(?:capture|page)-\d{4,}\.[a-zA-Z0-9]+")
HISTORY_PAGE = re.compile(r"pages/\d{8,}\.png")
MEDIA = re.compile(r"media/[\w.-]+\.(?:png|jpg|jpeg|webp)", re.IGNORECASE)
HEX = re.compile(r"[a-f0-9]{64}")
HISTORY_REVIEW_FIELDS = ("flags", "unassignedPrefix", "unresolvedRecords")
NATIVE_REVIEW_FIELDS = ("gaps", "flags", "unresolvedRecords")


def json_file(path):
    return json.loads(path.read_bytes())


def json_lines(path):
    with path.open("rb") as source:
        return [json.loads(line) for line in source if line.strip()]


def hash_stream(source):
    sha = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        sha.update(chunk)
    return sha.hexdigest()


def hash_file(path):
    with path.open("rb") as source:
        return hash_stream(source)


def json_hash(value):
    content = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def atomic_json(path, value, *, create=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as out:
        temp = Path(out.name)
        try:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        if create:
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def checked_root(value):
    run = value.absolute()
    if run.is_symlink() or not run.is_dir():
        raise ValueError("Run must be the original capture directory")
    return run.resolve()


def child_file(run, rel):
    if (
        not isinstance(rel, str)
        or not rel
        or Path(rel).is_absolute()
        or any(part in ("", ".", "..") for part in rel.split("/"))
    ):
        raise ValueError(f"Invalid run-relative path: {rel!r}")
    path = run / rel
    if path.resolve() != path:
        raise ValueError(f"Refusing a symlink in {rel!r}")
    return path


def image_inventory(run, meta):
    origin = meta.get("origin")
    if origin in (HISTORY, NATIVE):
        groups = []
        pages = child_file(run, "pages.jsonl")
        if origin == HISTORY or pages.exists():
            groups.append((json_lines(pages), HISTORY_PAGE))
        if meta.get("auxiliaryImages"):
            allowed = (
                NATIVE_UI if origin == NATIVE else re.compile(r"candidate/body\.png")
            )
            groups.append((meta["auxiliaryImages"], allowed))
        if origin == NATIVE:
            ui = child_file(run, "ui-images.jsonl")
            if ui.exists():
                groups.append((json_lines(ui), NATIVE_UI))
        media = child_file(run, "media.jsonl")
        if media.exists():
            groups.append((json_lines(media), MEDIA))
    elif origin == SCROLL:
        groups = [(meta["ownedImages"], OWNED_PAGE)]
    else:
        # Older exports did not record ownership. Their OCR can still be reported.
        return {}
    assets = {}
    for entries, pattern in groups:
        for item in entries:
            name, digest = item["image"], item["sha256"]
            if (
                not pattern.fullmatch(name)
                or not HEX.fullmatch(digest)
                or name in assets
            ):
                raise ValueError(f"Unexpected or duplicate capture image: {name}")
            child_file(run, name)
            assets[name] = digest
    return assets


def legacy_blocks(run):
    """Read date blocks from a legacy range.txt when structured blocks are absent."""
    blocks = []
    heading = re.compile(r"^〔(\d{4}-\d\d-\d\d) · 第 (\d+) 屏〕(?: (.*))?$")
    for line in child_file(run, "range.txt").read_text(encoding="utf-8").splitlines():
        item = heading.fullmatch(line)
        if item:
            day, number, label = item.groups()
            if label is None and blocks and blocks[-1]["date"] == day:
                blocks[-1]["pages"].append(int(number))
            else:
                blocks.append(
                    {
                        "date": day,
                        "pages": [int(number)],
                        "label": label or "",
                        "lines": [],
                    }
                )
        elif line and blocks:
            blocks[-1]["lines"].append(line)
    return blocks


def check_native_records(run, meta, rows, blocks):
    from native_assemble import IMAGE, parse

    originals = {}
    observations = {}
    for idx, block in enumerate(blocks, 1):
        messages = parse(block["text"], block)
        ids = block["recordIDs"]
        if (
            block["index"] != idx
            or block["group"] != meta["group"]
            or len(ids) != len(messages)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(
                f"Native group, message IDs or sequence differs at block {idx}"
            )
        for key, message in zip(ids, messages):
            if originals.setdefault(key, message) != message:
                raise ValueError(f"Conflicting native copies of {key}")
        plausible = [key for key in ids if IMAGE.match(originals[key]["text"])]
        for file in block.get("publicFiles", []):
            if file.get("status") != "public-image":
                continue
            direct = [
                key
                for key in plausible
                if file["basename"] and file["basename"] in originals[key]["text"]
            ]
            observations.setdefault(file["asset"], []).append(
                set(direct or plausible or ids)
            )
    included = [
        key
        for key, msg in reversed(list(originals.items()))
        if meta["start"] <= msg["date"] <= meta["end"]
    ]
    if [r["id"] for r in rows] != included or any(
        r.get(field) != originals[r["id"]][field]
        for r in rows
        for field in ("sender", "date", "time", "text")
    ):
        raise ValueError("Chronological transcript differs from verbatim native blocks")
    # A selected batch can cross the date boundary. Release a copied image as
    # out-of-range only when every plausible source is proven outside the export.
    manifest = child_file(run, "media.jsonl")
    if manifest.exists():
        for asset in json_lines(manifest):
            if asset.get("status") != "outside-range":
                continue
            seen = observations.get(asset["image"], [])
            if not seen:
                raise ValueError("Outside-range media has no native source")
            possible = set.intersection(*seen) or set.union(*seen)
            proof = asset["nativeRecords"]
            if (
                {record["id"] for record in proof} != possible
                or any(
                    record[k] != originals[record["id"]][k]
                    for record in proof
                    for k in ("date", "time")
                )
                or any(
                    meta["start"] <= originals[key]["date"] <= meta["end"]
                    for key in possible
                )
            ):
                raise ValueError(
                    "Outside-range media has unresolved or in-range candidates"
                )


def rows_from_run(run, meta, assets):
    origin = meta.get("origin")
    if origin in (HISTORY, NATIVE):
        records = child_file(run, meta["records"])
        rows = json_lines(records)
        for row in rows:
            images = []
            for src in row.get("images", []):
                rel, sha = src["path"], src["sha256"]
                if not MEDIA.fullmatch(rel) or assets.get(rel) != sha:
                    raise ValueError(
                        f"Missing or mismatched owned media in record {row.get('id')}"
                    )
                images.append(dict(src, path=str(child_file(run, rel))))
            if images:
                row["images"] = images
        inputs = [records]
        optional = ["media.jsonl", "pages.jsonl"]
        if origin == NATIVE:
            from native_assemble import verify_endpoint_receipts

            summary_file = child_file(run, "native-copy-qa.json")
            summary = json_file(summary_file)
            if summary.get("verbatimInputs") != ["blocks.jsonl"]:
                raise ValueError(
                    "Missing source block manifest for the native selection"
                )
            blocks_file = child_file(run, "blocks.jsonl")
            blocks = json_lines(blocks_file)
            if not blocks and rows:
                raise ValueError(
                    "Native capture contains messages without source blocks"
                )
            check_native_records(run, meta, rows, blocks)
            receipt_file = child_file(run, "receipts.jsonl")
            receipts = json_lines(receipt_file)
            verify_endpoint_receipts(blocks, receipts[: len(blocks)])
            inputs.extend((summary_file, blocks_file, receipt_file))
            terminal_file = child_file(run, "native-terminal-check.json")
            if terminal_file.exists():
                from native_assemble import parse

                terminal = json_file(terminal_file)
                pos = terminal["previousIndex"] - 1
                if not 0 <= pos < len(blocks):
                    raise ValueError("Unknown source block in terminal-only check")
                last_block = blocks[pos]
                selected = parse(terminal["text"], terminal["copy"])
                old = parse(last_block["text"], last_block)
                if (
                    terminal["kind"] != "stationary-native-terminal"
                    or terminal["group"] != meta["group"]
                    or terminal["copy"]["group"] != meta["group"]
                    or terminal["stationaryChecks"] < 2
                    or (meta["stop"] == "stationary-bottom" and pos != len(blocks) - 1)
                    or terminal["previousSha256"] != last_block["sha256"]
                    or terminal["copy"]["changeCount"] <= last_block["changeCount"]
                    or terminal["bottomVisible"] != last_block["last"]
                    or receipts[pos]["bottomVisible"] != terminal["bottomVisible"]
                    or selected != old[-len(selected) :]
                    or terminal["lastRecordSha256"] != selected[-1]["fingerprint"]
                ):
                    raise ValueError(
                        "Terminal-only copy does not verify the last already selected message"
                    )
                inputs.append(terminal_file)
            optional.extend(
                ("ui-images.jsonl", "ui-previews.jsonl", "media-match-review.json")
            )
        else:
            optional.append("messages-qa.json")
        for name in optional:
            extra = child_file(run, name)
            if extra.exists():
                inputs.append(extra)
        return rows, inputs

    if (run / "range.json").is_file():
        data = child_file(run, "range.json")
        bounds = json_file(data)
        blocks = bounds.get("transcriptBlocks")
        inputs = [data]
        if blocks is None:
            blocks = legacy_blocks(run)
            inputs.append(child_file(run, "range.txt"))
        if sum(len(b["lines"]) for b in blocks) != bounds["messageLineCount"]:
            raise ValueError("Line count does not match date-filtered transcript")
        rows = [
            {
                "date": b["date"],
                "text": "\n".join(([b["label"]] if b["label"] else []) + b["lines"]),
                "sources": b["pages"],
            }
            for b in blocks
            if b["lines"]
        ]
        return rows, inputs

    data = child_file(run, "ocr.json")
    rows = []
    for page_no, page in enumerate(json_file(data), 1):
        duplicate = set(page["boundary"].get("matchedLineIndices", []))
        lines = [
            ln["text"]
            for i, ln in enumerate(page["image"]["lines"])
            if i not in duplicate
        ]
        if lines:
            rows.append({"date": "", "text": "\n".join(lines), "sources": [page_no]})
    return rows, [data]


def archive_rows(run, meta, assets):
    rows, inputs = rows_from_run(run, meta, assets)
    seen = set()
    for i, row in enumerate(rows, 1):
        ident = str(row.get("id", "")).strip() or f"R{i:06d}"
        if ident in seen:
            raise ValueError(f"Repeated message reference: {ident}")
        row["id"] = ident
        seen.add(ident)
    return rows, inputs


def binding(run, meta, assets, rows, inputs):
    return {
        "origin": meta.get("origin", "legacy"),
        "runId": meta.get("runId"),
        "group": meta.get("group"),
        "start": meta.get("start") or (meta.get("range") or {}).get("start"),
        "end": meta.get("end") or (meta.get("range") or {}).get("end"),
        "stop": meta.get("stop"),
        "ownedImagesDigest": json_hash(assets),
        "inputHashes": {p.relative_to(run).as_posix(): hash_file(p) for p in inputs},
        "rowsDigest": json_hash(rows),
    }


def prepare(args):
    run = checked_root(args.run)
    meta = json_file(child_file(run, "run.json"))
    assets = image_inventory(run, meta)
    rows, inputs = archive_rows(run, meta, assets)
    group = meta.get("group") or args.group
    subrange = meta.get("range") or {}
    start = (
        meta.get("start")
        or meta.get("startInclusive")
        or subrange.get("start")
        or args.start
    )
    end = meta.get("end") or meta.get("endInclusive") or subrange.get("end") or args.end
    if not group:
        raise ValueError("Supply the confirmed group or conversation name")
    if bool(start) != bool(end) or (
        start and date.fromisoformat(start) > date.fromisoformat(end)
    ):
        raise ValueError(
            "Use a pair of valid inclusive dates, or leave both unspecified"
        )
    if (
        args.group
        and group != args.group
        or args.start
        and start != args.start
        or args.end
        and end != args.end
    ):
        raise ValueError("Requested group or dates conflict with capture metadata")
    coverage = list(args.coverage or [])
    if (run / "range.json").is_file():
        details = json_file(child_file(run, "range.json"))
        coverage.extend(details["uncertainties"])
        if details["status"] == "bounded":
            coverage.append("连续截图覆盖请求日期区间的两端。")
    if meta.get("origin") == HISTORY:
        summary_path = child_file(run, "messages-qa.json")
        if summary_path.is_file():
            summary = json_file(summary_path)
            if summary.get("first") and summary.get("last"):
                coverage.append(
                    f"本机可归日记录从 {summary['first']} 至 {summary['last']}。"
                )
            problems = sum(
                len(summary.get(field, [])) for field in HISTORY_REVIEW_FIELDS
            )
            if problems or summary.get("messageWarnings"):
                coverage.append(
                    f"采集核对中有 {problems} 处日期或归属待核对，"
                    f"{summary.get('messageWarnings', 0)} 条记录带有识别提示。"
                )
        stops = {
            "crossed-start": "翻页已越过请求的起始日。",
            "stationary-bottom": "在本机可见的最早位置多次翻页，画面保持一致。",
            "page-limit": "达到本次页数上限，按已取得的记录交付。",
            "interrupted": "采集提前停止，按已取得的记录交付。",
        }
        if meta.get("stop") in stops:
            coverage.append(stops[meta["stop"]])
    elif meta.get("origin") == NATIVE:
        qa = json_file(child_file(run, "native-copy-qa.json"))
        unresolved = sum(len(qa.get(k, [])) for k in NATIVE_REVIEW_FIELDS)
        coverage.append("正文取自微信聊天记录窗口的原生多选复制。")
        if rows:
            coverage.append(
                f"本机取得的已归日消息从 {rows[0].get('date', '')} 至 {rows[-1].get('date', '')}。"
            )
        stops = {
            "crossed-start": "复制批次已越过请求的起始日。",
            "stationary-bottom": "已在本机最早记录处多次翻页，确认列表底部。",
            "batch-limit": "达到复制批次上限，本份收录已核实的部分记录。",
            "interrupted": "原生采集提前停止，本份收录已核实的部分记录。",
            "partial": "尚未核实所请求时段的两端，本份收录已取得的记录。",
        }
        if meta.get("stop") in stops:
            coverage.append(stops[meta["stop"]])
        if unresolved or qa.get("block_hashes_verified") is not True:
            coverage.append(
                f"原生复制仍有 {unresolved} 处接缝或归属待核对，覆盖以实际收录的消息为准。"
            )
    elif meta.get("stop") and meta["stop"] not in coverage:
        coverage.append(str(meta["stop"]))
    if not coverage:
        coverage.append("资料来自本机可见的微信记录，日期及附件以画面显示为准。")
    topics = json_file(args.topics) if args.topics else []
    source = dict(
        group=group,
        start=start,
        end=end,
        coverage=coverage,
        rows=rows,
        topics=topics,
        capture=binding(run, meta, assets, rows, inputs),
    )
    atomic_json(args.out, source, create=True)
    print(f"Prepared {len(rows)} source records in {args.out}")


@contextlib.contextmanager
def capture_lock(run):
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(run / ".capture.lock", flags, 0o600), "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextlib.contextmanager
def parent_fd(run, name):
    """Keep unlink/hash operations inside the run even if a directory gets replaced."""
    dirs = Path(name).parts[:-1]
    fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in dirs:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


def fingerprint(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def verified_fingerprint(run, name, digest):
    with parent_fd(run, name) as parent:
        with os.fdopen(
            os.open(
                Path(name).name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=parent,
            ),
            "rb",
        ) as src:
            st = os.fstat(src.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise ValueError(
                    f"Capture image was replaced by a link or special file: {name}"
                )
            if hash_stream(src) != digest or fingerprint(
                os.fstat(src.fileno())
            ) != fingerprint(st):
                raise ValueError(f"Capture image changed since OCR: {name}")
            return fingerprint(st)


def clean(args):
    run = checked_root(args.run)
    with capture_lock(run):
        clean_locked(run, args)


def clean_locked(run, args):
    assets, proof = verified_capture(run, args)
    release_images(run, assets, proof, check_only=getattr(args, "check_only", False))


def checked_previews(run, records, coverage, placed):
    review = json_file(child_file(run, "media-match-review.json"))
    visible = {
        (item["id"], item["fingerprint"], item["previewPath"], item["source"]["sha256"])
        for item in review["visibleMedia"]
    }
    fields = ("id", "sha256", "batch", "score", "fragments", "margin")
    matches = {
        tuple(item[k] for k in fields) + (item["fingerprint"],)
        for item in review["confirmed"]
        if item.get("confirmed") is True
    }
    fingerprints = {row["id"]: row.get("fingerprint") for row in records}
    result = set()
    for item in coverage:
        replacements = item.get("supersededBy", [])
        if not replacements:
            raise ValueError("A preview has no verified replacement")
        for match in replacements:
            key = match["id"]
            sha = match["sha256"]
            fp = match["sourceFingerprint"]
            if (
                fingerprints.get(key) != fp
                or (key, sha) not in placed
                or tuple(match[k] for k in fields) + (fp,) not in matches
                or (key, fp, item["image"], item["sha256"]) not in visible
                or match["score"] < 0.77
                or match["margin"] < 0.08
                or match["fragments"] < 2
            ):
                raise ValueError(
                    "An original image did not verify against its OCR preview"
                )
        result.add(item["sha256"])
    return sorted(result)


def verified_run_source(run, source_path):
    meta = json_file(child_file(run, "run.json"))
    if meta.get("origin") not in {SCROLL, HISTORY, NATIVE} or not re.fullmatch(
        r"[a-f0-9]{32}", meta.get("runId") or ""
    ):
        raise ValueError("This capture has no run-specific image ownership manifest")
    if meta.get("stop") == "running":
        raise ValueError("Capture still active")
    if meta.get("origin") == HISTORY:
        summary = child_file(run, "messages-qa.json")
        if not summary.is_file():
            raise ValueError(
                "Missing history source review; retain the capture for assembly"
            )
        findings = json_file(summary)
        if any(findings.get(field) for field in HISTORY_REVIEW_FIELDS):
            raise ValueError(
                "History dates or message attribution remain unresolved; keep their images for review"
            )
    if meta.get("origin") == NATIVE:
        findings = json_file(child_file(run, "native-copy-qa.json"))
        if len(json_lines(child_file(run, "blocks.jsonl"))) != len(
            json_lines(child_file(run, "receipts.jsonl"))
        ):
            raise ValueError(
                "Additional native selections are waiting for assembly; retain their images"
            )
        if findings.get("block_hashes_verified") is not True or any(
            findings.get(field) != [] for field in NATIVE_REVIEW_FIELDS
        ):
            raise ValueError(
                "Native copied messages still have unverified blocks, gaps or unresolved records"
            )
    if meta.get("stop") == "interrupted" and meta.get("auxiliaryImages"):
        raise ValueError(
            "A captured boundary is still under review; keep its source images"
        )
    if meta.get("ocrError"):
        raise ValueError(
            "The capture reported an OCR failure; retain the source images for retry"
        )
    assets = image_inventory(run, meta)
    source_data = source_path.read_bytes()
    source = json.loads(source_data)
    rows, inputs = archive_rows(run, meta, assets)
    actual = binding(run, meta, assets, rows, inputs)
    if (
        source.get("capture") != actual
        or json_hash(source["rows"]) != actual["rowsDigest"]
    ):
        raise ValueError(
            "PDF source does not match the current run and its recorded rows"
        )
    return meta, assets, source_data, rows, actual


def verified_capture(run, args):
    meta, assets, source_data, rows, actual = verified_run_source(run, args.source)
    audit = json_file(args.audit)
    checks = audit["checks"]
    pdf_sha = hash_file(args.pdf)
    source_sha = hashlib.sha256(source_data).hexdigest()
    if not (
        audit.get("verified") is True
        and audit["source_sha256"] == source_sha
        and audit["pdf_sha256"] == pdf_sha
        and audit["row_count"] == len(rows)
        and audit["pages"] > 0
        and all(
            checks.get(k) is True
            for k in ("text_fidelity", "all_pages_rendered", "layout")
        )
    ):
        raise ValueError(
            "PDF has not passed content, rendering and layout checks for this source"
        )
    media = {name: d for name, d in assets.items() if MEDIA.fullmatch(name)}
    superseded = []
    if media:
        if meta.get("origin") == NATIVE:
            manifest = json_lines(child_file(run, "media.jsonl"))
            redundant = [i for i in manifest if i.get("status") == "superseded-preview"]
            if redundant:
                verified_media = {
                    (i["row_id"], i["sha256"]) for i in audit.get("images", [])
                }
                superseded = checked_previews(run, rows, redundant, verified_media)
            for item in manifest:
                if item.get("status") in ("outside-range", "superseded-preview"):
                    del media[item["image"]]
        placed = Counter(
            (item["row_id"], item["path"], item["sha256"])
            for item in audit.get("images", [])
        )
        required = Counter(
            (row["id"], item["path"], item["sha256"])
            for row in rows
            for item in row.get("images", [])
        )
        registered = {
            (str(child_file(run, name)), digest) for name, digest in media.items()
        }
        if (
            checks.get("images_embedded") is not True
            or placed != required
            or not registered <= {(path, digest) for _, path, digest in required}
        ):
            raise ValueError("Not every owned media crop was verified in this PDF")
    return assets, {
        "runId": actual["runId"],
        "ownedImagesDigest": actual["ownedImagesDigest"],
        "pdfSha256": pdf_sha,
        "sourceSha256": source_sha,
        "imageCount": len(assets),
        "supersededPreviews": superseded,
    }


def release_images(run, assets, proof, *, check_only=False):
    journal = child_file(run, "image-cleanup.json")
    previous = json_file(journal) if journal.exists() else None
    if previous and any(previous.get(k) != v for k, v in proof.items()):
        raise ValueError("A previous cleanup journal refers to another revision")
    verified = {}
    for name, sha in assets.items():
        try:
            verified[name] = verified_fingerprint(run, name, sha)
        except FileNotFoundError:
            if not previous:
                raise ValueError(
                    f"Registered screenshot is missing before cleanup: {name}"
                ) from None
    plan = dict(
        proof,
        status="pending",
        byteCount=(
            previous["byteCount"]
            if previous
            else sum(item[2] for item in verified.values())
        ),
    )
    if check_only:
        print(f"Verified {len(verified)} run-owned images ({plan['byteCount']} bytes).")
        return
    atomic_json(journal, plan)
    for name, checked in verified.items():
        with parent_fd(run, name) as parent:
            filename = Path(name).name
            st = os.stat(filename, dir_fd=parent, follow_symlinks=False)
            if fingerprint(st) != checked:
                raise ValueError(
                    f"Screenshot changed while cleanup was running: {name}"
                )
            os.unlink(filename, dir_fd=parent)
    atomic_json(journal, dict(plan, status="complete"))
    print(
        f"Verified PDF. Released {len(verified)} run-owned images; "
        f"{plan['byteCount']} bytes across this cleanup."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    prep = sub.add_parser(
        "prepare", help="turn verified capture records into an editable PDF source"
    )
    prep.add_argument("--run", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--group")
    prep.add_argument("--start")
    prep.add_argument("--end")
    prep.add_argument("--coverage", action="append")
    prep.add_argument(
        "--topics",
        type=Path,
        help="optional curated topic array referencing source row IDs",
    )
    purge = sub.add_parser(
        "clean", help="release run-owned screenshots after source and PDF review"
    )
    for name in ("run", "source", "pdf", "audit"):
        purge.add_argument("--" + name, type=Path, required=True)
    purge.add_argument("--check-only", action="store_true")
    draft = sub.add_parser(
        "review-evidence", help="match supplementary screenshots to native copied text"
    )
    for name in ("evidence-run", "source", "out"):
        draft.add_argument("--" + name, type=Path, required=True)
    extra = sub.add_parser(
        "clean-evidence", help="release reconciled screenshots of this same export"
    )
    for name in ("run", "evidence-run", "review", "source", "pdf", "audit"):
        extra.add_argument("--" + name, type=Path, required=True)
    extra.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if args.action == "prepare":
        prepare(args)
    elif args.action == "clean":
        clean(args)
    else:
        import report_evidence

        if args.action == "review-evidence":
            report_evidence.review_evidence(args)
        else:
            report_evidence.clean_evidence(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as e:
        sys.exit(str(e))
