#!/usr/bin/env python3
"""Locate the verified boundary between a saved WeChat archive and a new native export."""

import argparse
import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path

from report_workflow import HEX, NATIVE, json_hash


class NeedsReview(ValueError):
    """A checked difference that needs a comparison with the source conversation."""


def read_rows(document, group, *, ordered=True):
    if document.get("group") != group:
        raise NeedsReview("群名与归档不一致，请核对采集会话。")
    rows = document["rows"]
    if not isinstance(rows, list) or not rows:
        raise NeedsReview("导出没有原生消息，无法定位衔接点。")
    capture = document.get("capture") or {}
    if capture.get("group", group) != group or capture.get("origin", NATIVE) != NATIVE:
        raise NeedsReview(
            "采集来源或会话不符，请使用同群微信原生复制导出进行指纹核对。"
        )
    if "rowsDigest" in capture and json_hash(rows) != capture["rowsDigest"]:
        raise NeedsReview("消息清单与该次采集摘要不一致，请核对源文件。")
    if any(row.get("group", group) != group for row in rows):
        raise NeedsReview("消息所属的会话与归档不一致。")
    stamps = []
    for index, row in enumerate(rows):
        stamp = f"{row['date']} {row['time']}"
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", stamp):
            raise NeedsReview(f"第 {index + 1} 条记录缺少可比较的日期和分钟。")
        datetime.fromisoformat(stamp)
        if ordered and stamps and stamp < stamps[-1]:
            raise NeedsReview(
                f"第 {index + 1} 条记录不按时间正序排列，请回查原生复制顺序。"
            )
        if not HEX.fullmatch(row["fingerprint"]) or not all(
            isinstance(row[k], str) for k in ("sender", "text")
        ):
            raise NeedsReview(f"第 {index + 1} 条记录缺少原生指纹、发送者或正文。")
        stamps.append(stamp)
    end = document.get("end")
    if end and date.fromisoformat(end) < date.fromisoformat(max(stamps)[:10]):
        raise NeedsReview("记录超出来源标注的截止日。")
    return rows, stamps


def find_anchors(values, anchors):
    size = len(anchors)
    return [
        i
        for i, first in enumerate(values)
        if first == anchors[0] and values[i : i + size] == anchors
    ]


def visible_key(row):
    # The native parser has normalized the timestamp. Preserve sender and body
    # exactly, including whitespace, punctuation and line breaks.
    return row["date"], row["time"], row["sender"], row["text"]


def visible_anchor_position(old_rows, new_rows, size):
    old_keys = [visible_key(row) for row in old_rows]
    anchor = old_keys[-size:]
    positions = find_anchors([visible_key(row) for row in new_rows], anchor)
    if find_anchors(old_keys, anchor) != [len(old_keys) - size] or len(positions) > 1:
        raise NeedsReview(
            "日期、时间、发送者与正文组合在旧源或新源内有多个可能衔接点，请扩大重叠范围。"
        )
    if not positions:
        raise NeedsReview(
            "原始指纹及日期、时间、发送者、正文均找不到连续旧末段，请向前多取记录并复核。"
        )
    return positions[0]


def checked_source(archive_path, source):
    root = archive_path.resolve().parent
    relative = Path(source["path"])
    location = (root / relative).resolve()
    if relative.is_absolute() or root not in location.parents:
        raise NeedsReview("归档清单的源文件位置超出本归档目录。")
    stored = location.read_bytes()
    if hashlib.sha256(stored).hexdigest() != source["sha256"]:
        raise NeedsReview("归档源文件与留存的 SHA-256 不一致。")
    return json.loads(stored)


def compare(archive_path, candidate_path):
    manifest = json.loads(archive_path.read_bytes())
    previous = checked_source(archive_path, manifest["files"]["source"])
    return compare_documents(
        manifest, previous, json.loads(candidate_path.read_bytes())
    )


def compare_documents(manifest, previous, candidate, *, history=None):
    if manifest["schema"] != "wechat-export-archive-v1":
        raise NeedsReview("无法识别归档清单的格式。")
    group = manifest["group"]
    if not isinstance(group, str) or not group.strip():
        raise NeedsReview("归档清单没有可核实的群名。")
    old_rows, old_stamps = read_rows(previous, group)
    new_rows, new_stamps = read_rows(candidate, group)
    resume = manifest["resume"]
    anchors = resume["ordered_fingerprints"]
    old_fingerprints = [r["fingerprint"] for r in old_rows]
    if (
        not isinstance(anchors, list)
        or len(anchors) < 2
        or not all(isinstance(fp, str) and HEX.fullmatch(fp) for fp in anchors)
        or len(set(anchors)) < 2
        or not isinstance(resume["timezone"], str)
        or not resume["timezone"].strip()
        or resume["last_message_at"] != old_stamps[-1]
        or find_anchors(old_fingerprints, anchors) != [len(old_rows) - len(anchors)]
    ):
        raise NeedsReview("归档清单的末段日期或连续指纹无法在旧源末尾唯一定位。")
    for data in (previous, candidate):
        for origin in (data, data.get("capture") or {}):
            if origin.get("timezone", resume["timezone"]) != resume["timezone"]:
                raise NeedsReview("来源时区与归档不一致。")
    positions = find_anchors([r["fingerprint"] for r in new_rows], anchors)
    if len(positions) > 1:
        raise NeedsReview("旧末段在新导出中多次出现，请扩大重叠区间并回查。")
    position = (
        positions[0]
        if positions
        else visible_anchor_position(old_rows, new_rows, len(anchors))
    )
    boundary = position + len(anchors)
    old_start = len(old_rows) - boundary
    if old_start <= 0 and history is not None and len(history) > len(old_rows):
        # A short checkpoint can be extended only with verified history. Keep
        # its original native fingerprints and compare the entire longer seam.
        prefix = history[: -len(old_rows)]
        old_rows = prefix + old_rows
        old_stamps = [f"{r['date']} {r['time']}" for r in prefix] + old_stamps
        old_start = len(old_rows) - boundary
        if visible_anchor_position(old_rows, new_rows, len(anchors)) != position:
            raise NeedsReview("完整历史与续导窗口的衔接位置不一致。")
    if old_start < 0:
        raise NeedsReview("新导出的重叠段比整份旧源还长，可能包含较早补入的记录。")
    start_day = candidate.get("start")
    if start_day:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start_day):
            raise NeedsReview("请核对新导出所声明的起始日期。")
        date.fromisoformat(start_day)
        if new_stamps[0][:10] < start_day or (
            old_start and old_stamps[old_start - 1][:10] >= start_day
        ):
            raise NeedsReview(
                "重叠段的起点与声明的整日起始范围不一致，请回查较早的历史。"
            )
    # Run-local record IDs and image paths change on re-export. Preserve order
    # and multiplicity, also checking visible content against its prior copy.
    changed_fingerprints = 0
    for i, (old, new) in enumerate(zip(old_rows[old_start:], new_rows[:boundary])):
        if visible_key(old) != visible_key(new):
            raise NeedsReview(
                f"重叠区第 {i + 1} 条记录不同，请回查补入、撤回、改名或顺序变化。"
            )
        changed_fingerprints += old["fingerprint"] != new["fingerprint"]
    if changed_fingerprints and positions:
        # Even when the tail anchor bytes match, earlier clipboard headers can
        # change on re-export. A field-only match must be unique on both sides.
        if visible_anchor_position(old_rows, new_rows, len(anchors)) != position:
            raise NeedsReview("逐字段定位的位置与原生指纹指向的位置不一致。")
    count = len(new_rows) - boundary
    return {
        "status": "aligned",
        "timezone": resume["timezone"],
        "match_method": (
            "exact_visible_fields" if changed_fingerprints else "native_fingerprints"
        ),
        "native_fingerprint_differences": changed_fingerprints,
        "anchor_count": len(anchors),
        "overlap_count": boundary,
        "first_new_index": boundary if count else None,
        "new_count": count,
        "new_first_at": new_stamps[boundary] if count else None,
        "new_last_at": new_stamps[-1] if count else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, required=True, help="wechat-archive.json"
    )
    parser.add_argument("--candidate", type=Path, required=True, help="new source.json")
    args = parser.parse_args()
    try:
        result = compare(args.archive, args.candidate)
    except NeedsReview as err:
        result = {"status": "review_required", "reason": str(err)}
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        result = {
            "status": "review_required",
            "reason": "请核对文件位置、JSON 格式及时间与指纹字段。",
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "aligned" else 2


if __name__ == "__main__":
    raise SystemExit(main())
