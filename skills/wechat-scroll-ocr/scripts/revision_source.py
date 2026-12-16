#!/usr/bin/env python3
"""Build a private, cumulative reader source from ordered, verified native batches."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from archive_resume import (
    NeedsReview,
    checked_source,
    compare_documents,
    read_rows,
    visible_key,
)
from chat_links import collect_links, reader_exclusions
from report_workflow import atomic_json, json_hash


def include_metadata(out, source, mapped_ids):
    """Translate batch-local references and inherit restrictions from all copies."""
    ids = {}
    for row, mapped in zip(source["rows"], mapped_ids, strict=True):
        rid = row["id"]
        if not isinstance(rid, str) or not rid.strip() or rid in ids:
            raise NeedsReview("批次中的消息编号为空或重复。")
        ids[rid] = mapped
    for item in source.get("topics", []):
        topic = dict(item, refs=[ids[rid] for rid in item.get("refs", [])])
        if topic not in out["topics"]:
            out["topics"].append(topic)
    for review in source.get("verified_url_boundaries", []):
        out["verified_url_boundaries"].append(dict(review, id=ids[review["id"]]))
    for key in ("private_terms", "reader_excluded_links", "verified_chat_links"):
        values = source.get(key, [])
        if not isinstance(values, list) or not all(
            isinstance(v, str) and v.strip() for v in values
        ):
            raise NeedsReview("请核对来源的链接与隐私字段。")
        out[key] = list(dict.fromkeys(out[key] + values))


def append_batch(out, source, audit, companion=None):
    """Keep old IDs stable and preserve repeated messages after the seam."""
    overlap = audit["overlap_count"]
    prefix = f"b{len(out['batches']) + 1}-" if out["batches"] else ""
    rows = source["rows"]
    mapped = [row["id"] for row in out["rows"][len(out["rows"]) - overlap :]]
    mapped.extend(prefix + r["id"] for r in rows[overlap:])
    include_metadata(out, source, mapped)
    if companion is not None:
        tail, _ = read_rows(companion, out["group"])
        if len(tail) > len(rows) or any(
            visible_key(a) != visible_key(b) or a["fingerprint"] != b["fingerprint"]
            for a, b in zip(rows[-len(tail) :], tail)
        ):
            raise NeedsReview("原文与续导基准的末段不符。")
        if out["batches"] and len(tail) not in (len(rows), audit["new_count"]):
            raise NeedsReview("本批原文未覆盖核实的新增范围。")
        include_metadata(out, companion, mapped[-len(tail) :])
    out["rows"].extend(
        dict(row, id=rid)
        for row, rid in zip(rows[overlap:], mapped[overlap:], strict=True)
    )
    out["batches"].append(dict(audit, id_prefix=prefix, total=len(out["rows"])))


def assemble(archives, candidate=None):
    out = dict(
        rows=[],
        topics=[],
        batches=[],
        verified_url_boundaries=[],
        private_terms=[],
        reader_excluded_links=[],
        verified_chat_links=[],
    )
    previous = checkpoint = last_hash = None
    for path in archives:
        raw = path.read_bytes()
        manifest = json.loads(raw)
        batch_hash = hashlib.sha256(raw).hexdigest()
        files = manifest["files"]
        native = checked_source(path, files["source"])
        companion = (
            checked_source(path, files["pdf_source"]) if "pdf_source" in files else None
        )
        # The checkpoint must be usable for the next run, even for tiny deltas.
        if compare_documents(manifest, native, native)["new_count"]:
            raise NeedsReview("续导基准复测出现新增。")
        if previous is None:
            if manifest.get("previous"):
                raise NeedsReview("请从首次完整归档开始，按顺序提供各批清单。")
            out["group"] = manifest["group"]
            out["timezone"] = manifest["resume"]["timezone"]
            # A resume window may only be a short, chronological tail of a
            # previously reviewed book. Never sort or replace the full corpus.
            source = native
            if companion is not None:
                source, companion = companion, native
            rows, stamps = read_rows(source, out["group"], ordered=False)
            audit = dict(
                overlap_count=0,
                new_count=len(rows),
                time_reversals=[
                    i for i in range(1, len(stamps)) if stamps[i] < stamps[i - 1]
                ],
            )
        else:
            if manifest["previous"]["manifest_sha256"] != last_hash:
                raise NeedsReview("上批清单摘要不匹配，请检查顺序及缺失批次。")
            if manifest["resume"]["timezone"] != out["timezone"]:
                raise NeedsReview("各批归档时区不一致。")
            audit = compare_documents(previous, checkpoint, native, history=out["rows"])
            for key in ("overlap_count", "first_new_index"):
                if key in manifest and manifest[key] != audit[key]:
                    raise NeedsReview("已存边界与重新对齐结果不符。")
            source = native
        if audit["new_count"] != manifest["message_count"]:
            raise NeedsReview("消息数不符，请确认已使用完整底稿和正确的续导范围。")
        audit["manifest_sha256"] = batch_hash
        append_batch(out, source, audit, companion)
        count = len(out["rows"])
        if manifest.get("cumulative_message_count", count) != count:
            raise NeedsReview("清单累计条数不符。")
        previous, checkpoint, last_hash = manifest, native, batch_hash

    if previous is None:
        raise NeedsReview("缺少首次归档。")
    if candidate is not None:
        payload = candidate.read_bytes()
        fresh = json.loads(payload)
        audit = compare_documents(previous, checkpoint, fresh, history=out["rows"])
        audit["candidate_sha256"] = hashlib.sha256(payload).hexdigest()
        append_batch(out, fresh, audit)

    if len({row["id"] for row in out["rows"]}) != len(out["rows"]):
        raise NeedsReview("合并后的消息编号冲突，需人工核对。")
    reader_exclusions(out)
    collect_links(out)
    # This composite input is never evidence of ownership of capture files.
    out["capture"] = dict(
        origin="reader-revision", group=out["group"], rowsDigest=json_hash(out["rows"])
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        action="append",
        required=True,
        help="Repeat in order from the original full archive",
    )
    parser.add_argument("--candidate", type=Path, help="Unarchived native window")
    parser.add_argument("--out", type=Path, required=True)
    args, extra = parser.parse_known_args()
    if extra:
        parser.error("Unexpected arguments")
    try:
        result = assemble(args.archive, args.candidate)
        atomic_json(args.out, result, create=True)
    except NeedsReview as exc:
        parser.exit(2, f"{exc}\n")
    except FileExistsError:
        parser.exit(2, "输出已存在，请选择新的私有文件。\n")
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        parser.exit(2, "无法核实归档，请核对文件、批次关联、来源和链接标记。\n")
    if result["batches"][0]["time_reversals"]:
        print(
            "完整底稿存在时间回退，已保留原序。请复核首批 time_reversals。",
            file=sys.stderr,
        )
    print(
        json.dumps(
            {
                key: result["batches"][-1][key]
                for key in ("overlap_count", "new_count", "total")
            }
        )
    )


if __name__ == "__main__":
    main()
