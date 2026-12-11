"""Verify WeChat's verbatim local multi-select copies and merge exact overlapping blocks."""

import argparse
import collections
import contextlib
import fcntl
import hashlib
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image
from report_workflow import json_lines

STAMP = re.compile(
    r"^(20\d{2})年\s*(\d{1,2})月\s*(\d{1,2})日\s*(\d{1,2})[:：](\d{2})[ \t]*$"
)
IMAGE = re.compile(r"^\[图片\](?:\s|$)")


@contextlib.contextmanager
def run_lock(root):
    if root.resolve() != root.absolute() or not root.is_dir():
        raise ValueError("Unsafe capture run path")
    with os.fdopen(
        os.open(root / ".capture.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600),
        "r+",
    ) as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def dump(path, obj):
    atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


def dump_lines(path, rows):
    atomic(
        path,
        b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows),
    )


def message(raw):
    lines = raw.split("\n", 2)
    if len(lines) < 2 or not lines[0].strip():
        raise ValueError("Malformed native sender or timestamp")
    m = STAMP.fullmatch(lines[1])
    if not m:
        raise ValueError("Malformed native timestamp")
    dt = datetime(*map(int, m.groups()))
    return {
        "sender": lines[0],
        "date": dt.date().isoformat(),
        "time": dt.strftime("%H:%M"),
        "text": lines[2] if len(lines) > 2 else "",
        "fingerprint": digest(raw.encode()),
    }


def parse(raw, meta):
    data = raw.encode()
    if digest(data) != meta["sha256"]:
        raise ValueError("Native copy checksum mismatch")
    if meta.get("entryBytes"):
        entries = []
        cursor = 0
        lengths = meta["entryBytes"]
        hashes = meta["entrySha256"]
        if len(lengths) != len(hashes):
            raise ValueError("Incomplete native message boundaries")
        for i, (size, sha) in enumerate(zip(lengths, hashes)):
            if not isinstance(size, int) or size <= 0:
                raise ValueError("Invalid native message length")
            entry = data[cursor : cursor + size]
            if digest(entry) != sha:
                raise ValueError("Native message checksum mismatch")
            entries.append(entry.decode())
            cursor += size
            if i + 1 < len(lengths):
                if data[cursor : cursor + 2] != b"\n\n":
                    raise ValueError("Incomplete native separator")
                cursor += 2
        if cursor != len(data):
            raise ValueError("Extra unverified source bytes")
    else:
        # A date inside a multiline message is not a boundary unless it follows a
        # sender and WeChat's separator. Refuse an ambiguous count.
        lines = raw.split("\n")
        starts = [
            n - 1
            for n, line in enumerate(lines)
            if n >= 1
            and STAMP.fullmatch(line)
            and (n == 1 or (n >= 3 and lines[n - 2] == "" and bool(lines[n - 1])))
        ]
        if not starts or starts[0] != 0:
            raise ValueError("Missing initial sender/date header")
        entries = ["\n".join(lines[a : (b - 1)]) for a, b in zip(starts, starts[1:])]
        entries.append("\n".join(lines[starts[-1] :]))
    if (
        not 0 < len(entries) <= 100
        or len(entries) != meta["selectedCount"]
        or "\n\n".join(entries) != raw
    ):
        raise ValueError(
            "Message count or lossless reconstruction differs from native block"
        )
    result = [message(entry) for entry in entries]
    if any(
        (a["date"], a["time"]) < (b["date"], b["time"])
        for a, b in zip(result, result[1:])
    ):
        raise ValueError("Native block timestamps are not in latest-first order")
    return result


def join_length(tail, fresh, allow_single):
    # Compare whole native messages incl sender, absolute clock and verbatim body.
    prior = [r["fingerprint"] for r in tail[-100:]]
    next_ = [r["fingerprint"] for r in fresh]
    sizes = [
        size
        for size in range(1, min(len(prior), len(next_)) + 1)
        if prior[-size:] == next_[:size]
    ]
    if not sizes:
        return None
    size = max(sizes)
    matches = next_[:size]
    if len(set(matches)) == 1:
        if not allow_single:
            return None
        if prior.count(matches[0]) != 1 or next_.count(matches[0]) != 1:
            return None
    if size >= 2:
        if (
            sum(prior[i : i + size] == matches for i in range(len(prior) - size + 1))
            != 1
            or sum(next_[i : i + size] == matches for i in range(len(next_) - size + 1))
            != 1
        ):
            return None
    return size


def verify_independent_overlap(
    previous_meta, current_meta, previous_rows, current_rows, overlap
):
    """Verify a strong native seam using parsed, byte-exact records, independent of record IDs."""
    earlier, later = previous_meta, current_meta
    old, new = previous_rows, current_rows
    k = join_length(old, new, allow_single=False)
    if (
        k is None
        or k < 3
        or k >= min(len(old), len(new))
        or len({row["fingerprint"] for row in new[:k]}) < 3
        or not 0 < len(old) <= 100
        or not 0 < len(new) <= 100
        or overlap != k
        or earlier["sha256"] == later["sha256"]
        or not isinstance(earlier.get("changeCount"), int)
        or not isinstance(later.get("changeCount"), int)
        or later["changeCount"] <= earlier["changeCount"]
    ):
        raise ValueError("Native seam lacks independent corroboration")
    # Compare ordered, byte-exact message hashes, including repeats in their
    # native positions. Both copies must actually progress on either side.
    hashes = [r["fingerprint"] for r in old[-k:]]
    if hashes != [r["fingerprint"] for r in new[:k]]:
        raise ValueError("Native overlap fingerprints differ")
    return k, hashes


def verify_endpoint_receipts(blocks, receipts):
    """Check all source/UI endpoints, including strictly witnessed interior native seams."""
    if not blocks or len(blocks) != len(receipts):
        raise ValueError("Native block and receipt counts differ")
    parsed = [parse(b["text"], b) for b in blocks]
    witnesses = []

    def require_seam(left, right):
        earlier, later = blocks[left], blocks[right]
        old, new = parsed[left], parsed[right]
        k, hashes = verify_independent_overlap(
            earlier, later, old, new, receipts[right]["overlap"]
        )
        if earlier["recordIDs"][-k:] != later["recordIDs"][:k]:
            raise ValueError("Native source IDs do not agree across independent copies")
        return {
            "left": left + 1,
            "right": right + 1,
            "recordIDs": earlier["recordIDs"][-k:],
            "fingerprints": hashes,
            "leftCopySha256": earlier["sha256"],
            "rightCopySha256": later["sha256"],
            "changeCounts": [earlier["changeCount"], later["changeCount"]],
        }

    for pos, (block, receipt, rows) in enumerate(zip(blocks, receipts, parsed)):
        if (
            len(block["recordIDs"]) != len(rows)
            or receipt["index"] != pos + 1
            or receipt["count"] != len(rows)
        ):
            raise ValueError(
                f"Missing native source, record IDs or receipt at block {pos+1}"
            )
        for is_start in (True, False):
            name = "start" if is_start else "end"
            ui_field = "topVisible" if is_start else "bottomVisible"
            native_field = "first" if is_start else "last"
            entry = rows[0 if is_start else -1]
            when = entry["date"] + " " + entry["time"]
            if when != block[native_field] or when != receipt[native_field]:
                raise ValueError(f"Raw native endpoint time differs at block {pos+1}")
            mode = receipt.get(name + "Verification")
            if mode in (None, "ui", "visible", "screen"):
                if receipt.get(ui_field) != when:
                    raise ValueError(
                        f"Missing genuine UI timestamp at {name} of block {pos+1}"
                    )
                continue
            expected = "previous-native-overlap" if is_start else "next-native-overlap"
            if (
                mode != expected
                or ui_field not in receipt
                or receipt[ui_field] is not None
            ):
                raise ValueError(f"Invalid endpoint mode at {name} of block {pos+1}")
            if (is_start and pos == 0) or (not is_start and pos == len(blocks) - 1):
                raise ValueError(
                    f"Full native range requires a genuine visible {name} boundary at block {pos+1}"
                )
            if receipt.get(name + "RecordSha256") != entry["fingerprint"]:
                raise ValueError(
                    f"Substituted {name} of block {pos+1} does not match its official selected record"
                )
            proof = (
                require_seam(pos - 1, pos) if is_start else require_seam(pos, pos + 1)
            )
            witnesses.append(
                dict(
                    proof,
                    position=name,
                    block=pos + 1,
                    endpointID=block["recordIDs"][0 if is_start else -1],
                    endpointSha256=entry["fingerprint"],
                )
            )
    return witnesses


def attach_media(root, records, blocks, review):
    by_id = {r["id"]: r for r in records}
    assets = {}
    unavailable = collections.Counter()
    pool = collections.defaultdict(list)
    reasons = collections.Counter()
    assignments = collections.defaultdict(set)
    observations = []
    declared_id = (
        read(root / "run.json").get("runId") if (root / "run.json").exists() else None
    )
    if review and review.get("nativeRun") != declared_id:
        raise ValueError("Media verification belongs to a different run")
    visual_by_block = collections.defaultdict(list)
    for item in review.get("confirmed", []):
        if (
            item["id"] not in by_id
            or by_id[item["id"]]["fingerprint"] != item["fingerprint"]
        ):
            raise ValueError("Evidence message fingerprint differs")
        visual_by_block[item["batch"]].append(item)
    for block in blocks:
        bid = block["index"]
        possible = [
            rid for rid in block["recordIDs"] if IMAGE.match(by_id[rid]["text"])
        ]
        files = []
        for file in block.get("publicFiles", []):
            if file.get("status") != "public-image":
                unavailable[file.get("status", "missing")] += 1
                continue
            name = file["asset"]
            fp = root / name
            if not re.fullmatch(r"media/[a-f0-9]{64}\.(?:jpg|jpeg|png|webp)", name):
                raise ValueError("Unexpected public image path")
            sha = file["sha256"]
            if sha not in assets:
                if fp.resolve() != fp.absolute() or digest(fp.read_bytes()) != sha:
                    raise ValueError("Public image checksum mismatch")
                with Image.open(fp) as im:
                    im.verify()
                    width, height = im.size
                assets[sha] = {
                    "path": name,
                    "sha256": sha,
                    "width": width,
                    "height": height,
                    "kind": "native-public-image",
                }
                if file.get("previewOnly"):
                    assets[sha]["previewOnly"] = True
            files.append(file)
        checks = visual_by_block[bid]

        def assign(rid, sha, why):
            if rid not in possible or not any(f["sha256"] == sha for f in files):
                raise ValueError("Unsupported verified image placement")
            if rid not in assignments[sha]:
                assignments[sha].add(rid)
                by_id[rid]["images"].append(dict(assets[sha], attribution=why))
                reasons[why] += 1

        for check in checks:
            assign(check["id"], check["sha256"], "visual-comparison")
        if len(possible) == len(files) == 1:
            assign(possible[0], files[0]["sha256"], "unique-selection")
        all_public_images = len(block.get("publicFiles", [])) == len(files)
        no_other_reference = not any(
            re.match(r"^\[(?:文件|视频|小程序文件|收藏|聊天记录)\]", by_id[rid]["text"])
            for rid in block["recordIDs"]
        )
        complete = (
            len(possible) == len(files)
            and len(files) > 1
            and all_public_images
            and no_other_reference
        )
        if (
            complete
            and review.get("forwardOrderVerified")
            and all(
                files[possible.index(c["id"])]["sha256"] == c["sha256"] for c in checks
            )
        ):
            for rid, f in zip(possible, files):
                assign(rid, f["sha256"], "validated-clipboard-order")
        for f in files:
            direct = [rid for rid in possible if f["basename"] in by_id[rid]["text"]]
            if len(direct) == 1:
                assign(direct[0], f["sha256"], "public-filename")
            observations.append((bid, f["sha256"], possible, block["recordIDs"]))
    by_file = collections.defaultdict(list)
    for row in observations:
        by_file[row[1]].append(row)
    for sha, obs in by_file.items():
        candidates = set.intersection(*(set(o[2]) for o in obs))
        if len(candidates) == 1 and not assignments[sha]:
            rid = next(iter(candidates))
            assignments[sha].add(rid)
            by_id[rid]["images"].append(dict(assets[sha], attribution="overlap"))
            reasons["overlap"] += 1
        uncovered = [o for o in obs if not assignments[sha].intersection(o[2])]
        if uncovered:
            b = min(uncovered, key=lambda o: len(o[2]) or 10**9)
            pool[b[0]].append(
                dict(
                    assets[sha], attribution="selection-only", candidateIDs=sorted(b[2])
                )
            )
    used_previews = set()
    all_previews = {}
    for entry in review.get("visibleMedia", []):
        rid = entry["id"]
        r = by_id.get(rid)
        if not r or r["fingerprint"] != entry["fingerprint"]:
            raise ValueError("Screenshot preview message identity differs")
        im = entry["source"]
        name = entry["previewPath"]
        sha = im["sha256"]
        if (
            not re.fullmatch(r"media/ocr-[a-f0-9]{64}\.png", name)
            or name != f"media/ocr-{sha}.png"
        ):
            raise ValueError("Unsafe preview path")
        file = root / name
        if (
            file.resolve() != file.absolute()
            or not file.is_file()
            or digest(file.read_bytes()) != sha
        ):
            raise ValueError("Screenshot preview checksum mismatch")
        all_previews[sha] = name
        if r["images"]:
            continue
        kind = "supplementary-chat-preview"
        caption = (
            "聊天窗口中显示的预览"
            if not r["text"].startswith("[动画表情]")
            else "动画表情在聊天窗口中显示的一帧"
        )
        if im.get("kind") == "source-ocr-check":
            caption = "原聊天窗口中的核对截图"
        supplementary = dict(
            path=name,
            sha256=sha,
            width=im["width"],
            height=im["height"],
            kind=kind,
            caption=caption,
            attribution="verified-ocr-row",
        )
        r["images"].append(supplementary)
        assets[sha] = supplementary
        reasons[kind] += 1
        used_previews.add(sha)
    info = dict(
        confirmedBy=dict(reasons),
        allPreviewPaths=all_previews,
        unusedPreviewPaths=[
            all_previews[k] for k in all_previews.keys() - used_previews
        ],
        forwardOrderVerified=bool(review.get("forwardOrderVerified")),
        repeatedPublicReferenceChecks=review.get("repeatConfirmed", 0),
    )
    return assets, pool, dict(unavailable), info


def collect(root, group, start, end):
    os.umask(0o077)
    if root.is_symlink():
        raise ValueError("Run root may not be a symlink")
    if (root / "image-cleanup.json").exists():
        raise ValueError("This archive has already released its verified images")
    source = root / "selections"
    for file in (source, root / "receipts.jsonl", root / "run.json", root / "media"):
        if file.resolve() != file.absolute():
            raise ValueError("Unsafe path in native run")

    blocks = []
    records = []
    joins = []
    gaps = []
    run_file = root / "run.json"
    existing = read(run_file) if run_file.exists() else {}
    if existing and (
        existing.get("origin") != "wechat-native-copy-v1"
        or existing.get("group") != group
        or existing.get("start") != start
        or existing.get("end") != end
    ):
        raise ValueError("Existing run differs")
    run = dict(
        existing,
        origin="wechat-native-copy-v1",
        runId=existing.get("runId") or uuid.uuid4().hex,
        group=group,
        start=start,
        end=end,
        records="messages.jsonl",
    )
    files = sorted(p for p in source.glob("*.json") if re.fullmatch(r"\d{6}", p.stem))
    receipts = json_lines(root / "receipts.jsonl")
    # During capture, unreceipted terminal files may already exist. Only consume
    # native blocks whose on-screen endpoints were confirmed by the capture driver.
    if len(receipts) > len(files):
        raise ValueError("Missing receipted native selection")
    files = files[: len(receipts)]
    if not files:
        raise ValueError("No native selection blocks")
    for n, p in enumerate(files, 1):
        if p.stem != f"{n:06d}" or p.is_symlink() or p.with_suffix(".txt").is_symlink():
            raise ValueError("Missing or unsafe native batch")
        meta = read(p)
        if meta.get("group") != group:
            raise ValueError("Native selection group mismatch")
        raw = p.with_suffix(".txt").read_bytes().decode("utf-8")
        fresh = parse(raw, meta)
        if n == 1:
            overlap = 0
        else:
            overlap = join_length(
                records, fresh, bool(meta.get("singleOverlapVerified"))
            )
            if overlap is None:
                gaps.append(
                    {"index": n, "reason": "Unverified or ambiguous native overlap"}
                )
                break
            joins.append({"left": n - 1, "right": n, "overlap": overlap})
        proof = receipts[n - 1]
        first = fresh[0]["date"] + " " + fresh[0]["time"]
        last = fresh[-1]["date"] + " " + fresh[-1]["time"]
        if (
            proof["index"] != n
            or proof["count"] != len(fresh)
            or proof["overlap"] != overlap
            or first != proof["first"]
            or last != proof["last"]
        ):
            raise ValueError(
                f"Native block {n} differs from its confirmed on-screen endpoints"
            )
        ids = [r["id"] for r in records[len(records) - overlap :]] if overlap else []
        for old in records[len(records) - overlap :] if overlap else []:
            old["sources"].append(n)
        for m in fresh[overlap:]:
            rid = f"M{len(records)+1:07d}"
            records.append(dict(m, id=rid, images=[], sources=[n], flags=[]))
            ids.append(rid)
        blocks.append(
            dict(
                meta,
                index=n,
                text=raw,
                first=fresh[0]["date"] + " " + fresh[0]["time"],
                last=fresh[-1]["date"] + " " + fresh[-1]["time"],
                recordIDs=ids,
            )
        )
    qa = dict(
        block_hashes_verified=True,
        gaps=gaps,
        flags=[],
        unresolvedRecords=[],
        verbatimInputs=["blocks.jsonl"],
        joins=joins,
    )
    if gaps:
        dump(root / "native-copy-qa.json", qa)
        raise ValueError(
            f"Block {gaps[0]['index']} has no verified overlapping native join"
        )
    try:
        qa["endpointWitnesses"] = verify_endpoint_receipts(blocks, receipts)
    except ValueError as exc:
        qa["gaps"].append({"kind": "unverified-native-endpoint", "detail": str(exc)})
        dump(root / "native-copy-qa.json", qa)
        raise
    review = (
        read(root / "media-match-review.json")
        if (root / "media-match-review.json").exists()
        else {}
    )
    public, pooled, unavailable, attribution = attach_media(
        root, records, blocks, review
    )
    previews = root / "ui-previews.jsonl"
    if previews.exists():
        if previews.resolve() != previews.absolute():
            raise ValueError("Invalid UI preview manifest")
        known_ui = {
            row["image"]: row["sha256"] for row in json_lines(root / "ui-images.jsonl")
        }
        by_id = {r["id"]: r for r in records}
        clock_counts = collections.Counter(r["date"] + " " + r["time"] for r in records)
        count = 0
        for entry in json_lines(previews):
            r = by_id[entry["id"]]
            n = by_id[entry["nextID"]]
            filename = entry["path"]
            file = root / filename
            if (
                r["fingerprint"] != entry["fingerprint"]
                or r["date"] + " " + r["time"] != entry["dateTime"]
                or clock_counts[entry["dateTime"]] != 1
                or int(n["id"][1:]) != 1 + int(r["id"][1:])
                or n["date"] + " " + n["time"] != entry["nextDateTime"]
                or known_ui.get(entry["source"]) != entry["sourceSha256"]
                or filename != f'media/ui-{entry["sha256"]}.png'
                or file.resolve() != file.absolute()
                or digest(file.read_bytes()) != entry["sha256"]
            ):
                raise ValueError("UI preview source or message identity differs")
            media = dict(
                path=filename,
                sha256=entry["sha256"],
                width=entry["width"],
                height=entry["height"],
                kind="native-ui-preview",
                attribution="verified-ui-row",
                caption=(
                    "聊天窗口中显示的预览"
                    if not r["text"].startswith("[动画表情]")
                    else "动画表情在聊天窗口中显示的一帧"
                ),
            )
            r["images"].append(media)
            public[media["sha256"]] = media
            count += 1
        attribution["verifiedEndpointPreviews"] = count
    coverage = read(root / "coverage.json") if (root / "coverage.json").exists() else {}
    selected = [r for r in records if start <= r["date"] <= end]
    # Keep one gallery per unassigned block; the first selected record is only
    # the anchor. Caption explicitly disclaims per-message or sender attribution.
    included_by_id = {r["id"]: r for r in selected}
    for n, items in pooled.items():
        b = blocks[n - 1]
        # Place a shared gallery beside a possible image entry wherever one lies
        # in range. Its caption continues to identify block-only attribution.
        candidates = {rid for item in items for rid in item["candidateIDs"]}
        eligible = [
            included_by_id[rid] for rid in b["recordIDs"] if rid in included_by_id
        ]
        anchor = next(
            (r for r in eligible if r["id"] in candidates),
            (
                eligible[0]
                if not candidates and eligible and len(eligible) == len(b["recordIDs"])
                else None
            ),
        )
        if candidates and not candidates.issubset(included_by_id):
            continue
        if anchor is not None:
            label = (
                f"第 {n} 批公开原图（{b['last']} 至 {b['first']}，无法核对到具体消息）"
            )
            for im in items:
                anchor["images"].append(dict(im, caption=label))
    qa.update(
        nativeRecords=len(records),
        messageCount=len(selected),
        blocks=len(blocks),
        publicImages=sum(
            im.get("kind") == "native-public-image" for im in public.values()
        ),
        attribution=attribution,
        selectionOnlyImages=sum(map(len, pooled.values())),
        publicFilesUnavailable=unavailable,
        coverage=coverage,
        upper=blocks[0]["first"],
        lower=blocks[-1]["last"],
    )
    run.update(
        stop=coverage.get("stop", run.get("stop", "partial")),
        pages=len(blocks),
        oldest=qa["lower"],
        latest=qa["upper"],
        qa="native-copy-qa.json",
    )
    dump_lines(root / "blocks.jsonl", blocks)
    dump_lines(root / "messages.jsonl", reversed(selected))
    by_sha = collections.defaultdict(list)
    for record in records:
        for image in record["images"]:
            by_sha[image["sha256"]].append(record)
    full_by_id = {r["id"]: r for r in records}
    scope_candidates = collections.defaultdict(list)
    for block in blocks:
        ids = block["recordIDs"]
        photos = [rid for rid in ids if IMAGE.match(full_by_id[rid]["text"])]
        for file in block.get("publicFiles", []):
            if file.get("status") != "public-image":
                continue
            exact = [
                rid
                for rid in photos
                if file["basename"] and file["basename"] in full_by_id[rid]["text"]
            ]
            scope_candidates[file["sha256"]].append(set(exact or photos or ids))
    inventory = []
    for sha, img in public.items():
        item = {"image": img["path"], "sha256": img["sha256"]}
        refs = by_sha[sha]
        if img.get("kind") == "native-public-image" and not any(
            r["id"] in included_by_id for r in refs
        ):
            witnesses = scope_candidates[sha]
            possible = set.intersection(*witnesses) or set.union(*witnesses)
            if not possible.intersection(included_by_id):
                item.update(
                    status="outside-range",
                    nativeRecords=[
                        {k: full_by_id[rid][k] for k in ("id", "date", "time")}
                        for rid in sorted(possible)
                    ],
                )
            else:
                # The image crosses the requested boundary and cannot reliably
                # be put in the PDF or released until its native source is known.
                item["status"] = "unresolved-scope"
                qa["flags"].append(
                    {
                        "kind": "unresolved-media-scope",
                        "asset": img["path"],
                        "candidateIDs": sorted(possible),
                    }
                )
        inventory.append(item)
    # Reviewed thumbnails supplanted by recipient-visible source images may be
    # released only after that exact original is verified in the rendered PDF.
    corroboration = collections.defaultdict(list)
    rows_by_id = {r["id"]: r for r in records}
    checked = {(c["id"], c["sha256"]): c for c in review.get("confirmed", [])}
    for v in review.get("visibleMedia", []):
        row = rows_by_id[v["id"]]
        for image in row["images"]:
            c = checked.get((row["id"], image["sha256"]))
            if c:
                corroboration[v["previewPath"]].append(
                    {
                        "id": row["id"],
                        "sha256": image["sha256"],
                        "batch": c["batch"],
                        "score": c["score"],
                        "fragments": c["fragments"],
                        "margin": c["margin"],
                        "sourceFingerprint": row["fingerprint"],
                    }
                )
    for name in attribution["unusedPreviewPaths"]:
        proofs = corroboration[name]
        if not proofs:
            raise ValueError(
                "Discarded preview would lack independent visual corroboration"
            )
        inventory.append(
            {
                "image": name,
                "sha256": Path(name).stem[4:],
                "status": "superseded-preview",
                "supersededBy": proofs,
            }
        )
    dump_lines(root / "media.jsonl", inventory)
    dump(root / "native-copy-qa.json", qa)
    dump(run_file, run)
    return qa


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    try:
        for d in (args.start, args.end):
            datetime.strptime(d, "%Y-%m-%d")
        if args.start > args.end:
            raise ValueError("Invalid date range")
        with run_lock(args.run):
            result = collect(args.run, args.group, args.start, args.end)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "blocks",
                        "messageCount",
                        "publicImages",
                        "selectionOnlyImages",
                        "upper",
                        "lower",
                    )
                },
                ensure_ascii=False,
            )
        )
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
