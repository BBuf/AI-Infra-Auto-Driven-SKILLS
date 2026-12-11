"""Assemble deduplicated newest-first screens to chronologically ordered records."""

import bisect
import collections
import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
from history import load_rows, norm, timestamp, write_json
from history_audit import augment, read_box, tooltip
from history_geometry import resolved_row
from PIL import Image

# Existing evidence files use this coordinate key.
GLOBAL_Y_FIELD = "globalY"  # codespell:ignore


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def sorted_lines(root, frames, width, anomalies, counts):
    """Do not retain the complete transcript's OCR geometry in memory."""
    tail = []

    def flush(threshold):
        nonlocal tail
        tail.sort(key=lambda r: r["center"])
        groups = []
        group = []
        for line in tail:
            if group and line["center"] - group[0]["center"] > 0.46 * min(
                group[0]["height"], line["height"]
            ):
                groups.append(group)
                group = []
            group.append(line)
        if group:
            groups.append(group)
        tail = []
        for group in groups:
            if group[-1]["center"] < threshold:
                yield resolved_row(group)
            else:
                tail.extend(group)

    for i, f in enumerate(frames):
        cache = read_json(root / f["ocr"])
        if cache["width"] != width:
            raise ValueError("Message list width changed")
        with Image.open(root / f["image"]) as im:
            extra, unclear = augment(im, cache, f["index"])
        counts["recoveredTimestampObservations"] += len(extra)
        for item in unclear:
            item[GLOBAL_Y_FIELD] = item["y"] + f["offset"]
            anomalies.append(item)
        # Full-frame OCR sometimes reads a timestamp split into separate fragments.
        # Prefer the independently recovered complete right-column label.
        for r in cache["lines"] + extra:
            if any(
                r is not e
                and r["x"] > width * 0.55
                and abs((r["y"] + r["height"] / 2) - (e["y"] + e["height"] / 2))
                < 7 * cache["scale"]
                and r["x"] < e["x"] + e["width"]
                and r["x"] + r["width"] > e["x"]
                for e in extra
            ):
                continue
            if not r["text"].strip() or r["height"] <= 0:
                continue
            y = f["offset"] + r["y"]
            q = dict(
                r,
                y=y,
                center=y + r["height"] / 2,
                page=f["index"],
                marginRatio=min(r["y"], cache["height"] - r["y"] - r["height"])
                / max(1, r["height"]),
            )
            tail.append(q)
        if i + 1 < len(frames):
            # A gutter avoids cutting a geometric OCR row between batches.
            yield from flush(frames[i + 1]["offset"] - 30)
    yield from flush(math.inf)


def find_header(row, width, scale):
    stamps = [(line, timestamp(line, width)) for line in row]
    stamped = [(line, s) for line, s in stamps if s]
    if len(stamped) != 1:
        return None
    stamp, (dt, prefix) = stamped[0]
    sender = prefix or " ".join(
        line["text"]
        for line in row
        if line is not stamp
        and line["x"] > 45 * scale
        and line["x"] + line["width"] <= stamp["x"] + 3 * scale
    )
    return dt, sender, stamp


class Source:
    def __init__(self, root, frames):
        self.root = root
        self.frames = frames
        self.offsets = [f["offset"] for f in frames]
        self.last_path = None
        self.im = None
        info = read_json(root / frames[0]["ocr"])
        self.w, self.h, self.scale = info["width"], info["height"], info["scale"]
        self.total = frames[-1]["offset"] + self.h

    def pixels(self, top, bottom, x0, x1):
        top = max(0, int(math.floor(top)))
        bottom = min(self.total, int(math.ceil(bottom)))
        if top >= bottom:
            return None, []
        target = Image.new("RGB", (x1 - x0, bottom - top))
        i = max(0, bisect.bisect_right(self.offsets, top) - 1)
        cursor = top
        sources = []
        while cursor < bottom:
            f = self.frames[i]
            end = min(bottom, f["offset"] + self.h)
            if end <= cursor:
                i += 1
                continue
            if f["offset"] > cursor:
                raise ValueError("Uncovered image interval")
            path = self.root / f["image"]
            if self.last_path != path:
                if self.im is not None:
                    self.im.close()
                self.im = Image.open(path)
                self.last_path = path
            target.paste(
                self.im.crop((x0, cursor - f["offset"], x1, end - f["offset"])),
                (0, cursor - top),
            )
            sources.append(f["index"])
            cursor = end
            i += 1
        return target, sources


def verify_clock(src, header, before, after):
    """Retrieve alternative clock readings at the same physical position in every overlapping view."""
    y = header["center"]
    sc = src.scale
    width = src.w
    first = max(0, bisect.bisect_left(src.offsets, y - src.h))
    stop = bisect.bisect_right(src.offsets, y)
    candidates = collections.Counter()
    evidence = []
    for f in src.frames[first:stop]:
        cy = y - f["offset"]
        if not 13 * sc <= cy <= src.h - 13 * sc:
            continue
        rect = (
            max(0, int(width - 163 * sc)),
            max(0, int(cy - 12 * sc)),
            width - round(10 * sc),
            min(src.h, int(cy + 12 * sc + 1)),
        )
        with Image.open(src.root / f["image"]) as im:
            words = " ".join(read_box(im, rect))
        ln = dict(x=rect[0], width=rect[2] - rect[0], text=words)
        result = timestamp(ln, width)
        evidence.append({"page": f["index"], "rect": list(rect), "text": words})
        if (
            result
            and (before is None or result[0] <= before)
            and (after is None or result[0] >= after)
        ):
            candidates[result[0]] += 1
    if len(candidates) == 1:
        return next(iter(candidates)), evidence
    return None, evidence


def media_crop(src, now, end_y, out, key, owned, force_source=False):
    scale = src.scale
    row = now["header"]
    y0 = (
        math.floor(row["y"] - 4 * scale)
        if force_source
        else math.ceil(row["y"] + row["height"] + 1 * scale)
    )
    y1 = min(int(end_y - 4 * scale), src.total)
    # Nickname, avatars and date columns belong to the message header.
    x0 = round(60 * scale)
    x1 = round(src.w - 13 * scale)
    if y1 <= y0:
        return None, []
    # A date missed on many frames should not cause huge allocations.
    if y1 - y0 > 24000 * scale:
        return None, ["oversized-interval"]
    crop, page_ids = src.pixels(y0, y1, x0, x1)
    if crop is None:
        return None, []
    rgb = np.asarray(crop)
    background = np.median(rgb[:, 0 : min(4, rgb.shape[1])].reshape(-1, 3), axis=0)
    active = (
        np.max(np.abs(rgb.astype("int16") - background.astype("int16")), axis=2) > 32
    )
    # Hovering a record reveals a small blue interface link at its right edge.
    # It must not generate an image attachment or enlarge a genuine media crop.
    for lab in now["ui"]:
        x = max(0, math.floor(lab["x"] - x0 - 3 * scale))
        xx = min(active.shape[1], math.ceil(lab["x"] + lab["width"] - x0 + 3 * scale))
        y = max(0, math.floor(lab["y"] - y0 - 3 * scale))
        yy = min(active.shape[0], math.ceil(lab["y"] + lab["height"] - y0 + 3 * scale))
        active[y:yy, x:xx] = False
    residual = active.copy()
    for line in now["body"]:
        # Avoid suppressing media if Vision read a caption inside an image.
        left = max(0, math.floor(line["x"] - x0 - 3 * scale))
        right = min(
            residual.shape[1], math.ceil(line["x"] + line["width"] - x0 + 3 * scale)
        )
        top = max(0, math.floor(line["y"] - y0 - 3 * scale))
        bottom = min(
            residual.shape[0], math.ceil(line["y"] + line["height"] - y0 + 3 * scale)
        )
        residual[top:bottom, left:right] = False
    ys, xs = np.nonzero(residual)
    area = len(xs)
    visible_media = (
        area > max(85, 90 * scale * scale)
        and len(np.unique(xs)) > 10 * scale
        and len(np.unique(ys)) > 8 * scale
    )
    if not visible_media and not force_source:
        crop.close()
        return None, []
    if residual.size and np.max(rgb) - np.min(rgb) < 7:
        crop.close()
        return None, []
    yy, xx = np.nonzero(active)
    if not len(xx):
        crop.close()
        return None, []
    xlo = max(0, int(xx.min() - 3 * scale))
    xhi = min(crop.width, int(xx.max() + 3 * scale + 1))
    ylo = max(0, int(yy.min() - 3 * scale))
    yhi = min(crop.height, int(yy.max() + 3 * scale + 1))
    name = "media/" + key + ".png"
    file = out / name
    tile = crop.crop((xlo, ylo, xhi, yhi))
    if 90 < float(background.mean()) < 160:
        # Reverse the native preview's uniform dimming for a legible embedded image.
        lut = [min(255, round(v * 248 / float(background.mean()))) for v in range(256)]
        tile = tile.point(lut * 3)
    if file.is_symlink():
        raise ValueError("媒体输出位置存在符号链接")
    with tempfile.NamedTemporaryFile(
        dir=file.parent, prefix=".tile-", suffix=".png", delete=False
    ) as tmp:
        temp = Path(tmp.name)
    try:
        tile.save(temp, format="PNG", compress_level=4)
        tile.close()
        crop.close()
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        if file.exists():
            prior = hashlib.sha256(file.read_bytes()).hexdigest()
            if prior != digest and prior != owned.get(name):
                raise ValueError(f"媒体路径已有未登记或已修改的文件 {name}")
        temp.replace(file)
    finally:
        temp.unlink(missing_ok=True)
    return {
        "path": name,
        "sha256": digest,
        "kind": "source-ocr-check" if force_source else "visual-content",
        "width": xhi - xlo,
        "height": yhi - ylo,
        "sources": page_ids,
        "sourceRect": [x0 + xlo, y0 + ylo, xhi - xlo, yhi - ylo],
    }, []


def assemble(root):
    os.umask(0o077)
    run = read_json(root / "run.json")
    if (
        run.get("origin") != "wechat-history-capture-v1"
        and run.get("kind") != "wechat-native-history"
    ):
        raise ValueError("请提供本技能生成的历史采集目录")
    frames = load_rows(root / "pages.jsonl")
    if not frames:
        raise ValueError("No captured pages to assemble")
    # Verify every saved body image, not the pre-crop editor surface.
    for n, f in enumerate(frames, 1):
        if (
            f["index"] != n
            or f["image"] != f"pages/{n:08d}.png"
            or f["ocr"] != f"cache/{n:08d}.json"
        ):
            raise ValueError("采集清单含有非本次运行的文件名，停止校对")
        if (
            "ocrSha256" in f
            and hashlib.sha256((root / f["ocr"]).read_bytes()).hexdigest()
            != f["ocrSha256"]
        ):
            raise ValueError("OCR 缓存摘要不匹配")
        if hashlib.sha256((root / f["image"]).read_bytes()).hexdigest() != f["sha256"]:
            raise ValueError(
                f"Source crop does not match captured checksum: {f['image']}"
            )
    src = Source(root, frames)
    start, end = run["startInclusive"], run["endInclusive"]
    resolved = []
    flags = []
    unassigned = []
    media = []
    current = None
    anomalies = []
    counts = collections.Counter()
    unresolved = []
    audit_clocks = []
    last_finished = None
    if (root / "media").is_symlink():
        raise ValueError("媒体目录不可为符号链接")
    (root / "media").mkdir(exist_ok=True, mode=0o700)
    old_media = {m["image"]: m["sha256"] for m in load_rows(root / "media.jsonl")}

    def finish(item, next_y, next_clock):
        nonlocal last_finished
        if not item:
            return
        stated = item["clock"]
        dubious = (last_finished is not None and stated > last_finished) or (
            next_clock is not None and stated < next_clock
        )
        if dubious:
            recovered, evidence = verify_clock(
                src, item["header"], last_finished, next_clock
            )
            audit = {
                "page": item["header"]["page"],
                "at": stated.isoformat(),
                "evidence": evidence,
            }
            if recovered is not None:
                stated = recovered
                item["date"] = stated.date().isoformat()
                item["time"] = stated.strftime("%H:%M")
                audit["recovered"] = stated.isoformat()
                audit_clocks.append(audit)
                dubious = False
            else:
                # An inversion may belong to the *next* row. A time label supported
                # by clean cross-frame region OCR remains valid on its own evidence.
                reported = []
                for sample in evidence:
                    v = timestamp(
                        {
                            "x": src.w * 0.70,
                            "width": src.w * 0.27,
                            "text": sample["text"],
                        },
                        src.w,
                    )
                    if v:
                        reported.append(v[0])
                if (
                    reported
                    and all(v == stated for v in reported)
                    and (last_finished is None or stated <= last_finished)
                ):
                    dubious = False
                else:
                    audit["kind"] = "date-order"
                    flags.append(audit)
        if not dubious:
            last_finished = stated
        in_range = start <= item["date"] <= end
        if not in_range and not dubious:
            return
        key = f"M{len(resolved)+1:07d}" if in_range else f"U{len(unresolved)+1:07d}"
        lines = item["body"]
        ids = {line["page"] for line in lines}
        ids.add(item["header"]["page"])
        warn = ["uncertain-date"] if dubious else []
        if not item["sender"]:
            st = item["header"]
            sc = src.scale
            pic, _ = src.pixels(
                st["y"] - 4 * sc,
                st["y"] + st["height"] + 4 * sc,
                round(62 * sc),
                round(src.w * 0.59),
            )
            if pic is not None:
                names = read_box(pic, (0, 0, pic.width, pic.height))
                pic.close()
                if names:
                    item["sender"] = " ".join(names)
                    counts["recoveredSender"] += 1
                else:
                    warn.append("sender-unreadable")
        if any(
            line["confidence"] < 0.18 and len(norm(line["text"])) >= 4 for line in lines
        ):
            warn.append("low-confidence-ocr")
        if any(
            item["header"]["y"] < a[GLOBAL_Y_FIELD] < next_y for a in anomalies[-30:]
        ):
            warn.append("unresolved-timestamp-within-body")
        img, other = media_crop(
            src, item, next_y, root, key, old_media, force_source=bool(warn)
        )
        warn += other
        if img:
            media.append(dict(image=img["path"], sha256=img["sha256"]))
            ids.update(img["sources"])
        rows = item["rows"]
        words = "\n".join(
            "  ".join(line["text"] for line in line).strip() for line in rows
        ).strip()
        if not words:
            words = "〔可见图片或表情〕" if img else "〔本条未识别到正文〕"

        if not rows and not img:
            warn.append("body-unreadable")
        entry = dict(
            id=key,
            date=item["date"],
            time=item["time"],
            sender=item["sender"] or "〔昵称未识别〕",
            text=words,
            images=[img] if img else [],
            sources=sorted(ids),
            flags=warn,
        )
        if in_range:
            resolved.append(entry)
        else:
            unresolved.append(entry)

    for row in sorted_lines(root, frames, src.w, anomalies, counts):
        head = find_header(row, src.w, src.scale)
        if head:
            when, sender, h = head
            finish(current, h["y"], when)
            current = {
                "clock": when,
                "date": when.date().isoformat(),
                "time": when.strftime("%H:%M"),
                "sender": sender,
                "header": h,
                "rows": [],
                "body": [],
                "ui": [],
            }
            continue
        # Drop the avatar gutter. OCR letters within message images/labels are retained.
        interface = [line for line in row if tooltip(line, src.w)]
        if current:
            current["ui"].extend(interface)
        counts["interfaceLabelsExcluded"] += len(interface)
        row = [
            line
            for line in row
            if line["x"] + line["width"] > 62 * src.scale and line not in interface
        ]
        if not row:
            continue
        if not current:
            unassigned.append(
                {"page": row[0]["page"], "text": " ".join(line["text"] for line in row)}
            )
            continue
        # Detect a partially malformed date (or time-only tail) in the right-hand column; preserve evidence.
        if any(
            line["x"] > src.w * 0.63
            and line["x"] + line["width"] > src.w * 0.88
            and re.search(r"20[12]\d\s*[年/.\-]", line["text"])
            for line in row
        ):
            flags.append(
                {
                    "kind": "unparsed-timestamp",
                    "page": row[0]["page"],
                    "text": " ".join(line["text"] for line in row),
                }
            )
        current["rows"].append(row)
        current["body"].extend(row)
    finish(current, src.total, None)
    if src.im is not None:
        src.im.close()
    # Arrival order is native latest first, including distinct messages in the same minute.
    chrono = list(reversed(resolved))
    dest = root / "messages.jsonl"
    temp = dest.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as fp:
        for m in chrono:
            fp.write(json.dumps(m, ensure_ascii=False) + "\n")
    temp.replace(dest)
    active_media = {row["image"] for row in media}
    # Carry forward previously registered files that a new reading stopped using.
    # Their images are retained until downstream verification and can be cleaned safely.
    previously_owned = []
    for name, digest in old_media.items():
        if name in active_media:
            continue
        if not re.fullmatch(r"media/[MU]\d{7}\.png", name):
            raise ValueError("已有媒体清单文件名无效")
        file = root / name
        if (
            file.is_file()
            and not file.is_symlink()
            and hashlib.sha256(file.read_bytes()).hexdigest() == digest
        ):
            previously_owned.append({"image": name, "sha256": digest})
    mp = root / "media.jsonl"
    mt = mp.with_suffix(".tmp")
    with mt.open("w", encoding="utf8") as fp:
        for m in media + previously_owned:
            fp.write(json.dumps(m, ensure_ascii=False) + "\n")
    mt.replace(mp)
    dates = collections.Counter(m["date"] for m in chrono)
    qa = {
        "messageCount": len(chrono),
        "verifiedPages": len(frames),
        "seams": dict(collections.Counter(r["seam"] for r in frames)),
        "mediaCount": len(media),
        "first": chrono[0]["date"] + " " + chrono[0]["time"] if chrono else None,
        "last": chrono[-1]["date"] + " " + chrono[-1]["time"] if chrono else None,
        "dates": sorted(dates.items()),
        "flags": flags,
        "messageWarnings": sum(bool(m["flags"]) for m in chrono),
        "unassignedPrefix": unassigned,
        "visualTimestampAnomalies": anomalies,
        "unresolvedRecords": unresolved,
        "clockChecks": audit_clocks,
        "auditCounts": dict(counts),
        "sourceStop": run["stop"],
    }
    write_json(root / "messages-qa.json", qa)
    if (root / "candidate/body.png").is_file() and not (
        root / "candidate/body.png"
    ).is_symlink():
        run["auxiliaryImages"] = [
            {
                "image": "candidate/body.png",
                "sha256": hashlib.sha256(
                    (root / "candidate/body.png").read_bytes()
                ).hexdigest(),
            }
        ]
    run.update(
        verifiedEarliest=qa["first"],
        verifiedLatest=qa["last"],
        origin="wechat-history-capture-v1",
        runId=run.get("runId") or uuid.uuid4().hex,
        start=start,
        end=end,
        records=dest.name,
    )
    write_json(root / "run.json", run)
    print(
        json.dumps(
            {
                k: qa[k]
                for k in (
                    "messageCount",
                    "verifiedPages",
                    "mediaCount",
                    "first",
                    "last",
                    "messageWarnings",
                    "sourceStop",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0
