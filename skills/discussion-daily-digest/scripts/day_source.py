"""Select a local discussion day and check an editorial draft against that evidence."""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import date
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_new(path, value):
    """Publish a complete private file without replacing a prior input or draft."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def checked_date(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
    ):
        raise ValueError("Expected a local calendar day in YYYY-MM-DD format.")
    return date.fromisoformat(value)


def select(source, day, group):
    checked_date(day)
    if group is not None and source.get("group") != group:
        raise ValueError("The archive belongs to a different group.")
    rows = source.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Input must contain a rows array.")
    archive_group = source.get("group")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Every archive row must be an object.")
    if "capture" in source:
        capture = source["capture"]
        if (
            not isinstance(capture, dict)
            or capture.get("group", archive_group) != archive_group
        ):
            raise ValueError("Capture and archive groups disagree.")
        if "rowsDigest" in capture:
            # Match the archive producer while keeping this skill standalone.
            encoded = json.dumps(
                rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            if (
                hashlib.sha256(encoded.encode("utf-8")).hexdigest()
                != capture["rowsDigest"]
            ):
                raise ValueError("Archived rows do not match the capture digest.")
    for field in ("private_terms", "reader_excluded_links"):
        values = source.get(field, [])
        if not isinstance(values, list) or not all(
            isinstance(v, str) and v.strip() for v in values
        ):
            raise ValueError(f"{field} must be an array of nonempty strings.")
    if any(r.get("group") not in (None, archive_group) for r in rows):
        raise ValueError("Input has rows with inconsistent source groups.")
    by_id = {}
    today = []
    undated = 0
    for i, row in enumerate(rows):
        if row.get("reply_to") is not None and not isinstance(row["reply_to"], str):
            raise ValueError("Reply identifiers must be strings.")
        rid = row.get("id")
        if rid is not None:
            if not isinstance(rid, str) or not rid.strip() or rid in by_id:
                raise ValueError("Source IDs must be unique strings.")
            by_id[rid] = i
        if not row.get("date"):
            undated += 1
        elif checked_date(row["date"]).isoformat() == day:
            today.append(i)

    # Load an earlier parent only when a selected row actually replies to it.
    contexts = set()
    unavailable = {"missing": 0, "undated": 0, "later_day": 0, "self": 0}
    for i in today:
        parent = rows[i].get("reply_to")
        if not parent:
            continue
        j = by_id.get(parent)
        if j is None:
            unavailable["missing"] += 1
        elif j == i:
            unavailable["self"] += 1
        elif not rows[j].get("date"):
            unavailable["undated"] += 1
        elif rows[j]["date"] > day:
            unavailable["later_day"] += 1
        elif rows[j]["date"] < day:
            contexts.add(j)
    indices = sorted(set(today) | contexts)
    labels = {i: f"r{n:04d}" for n, i in enumerate(indices, 1)}
    private_terms = set(source.get("private_terms", []))
    if archive_group:
        private_terms.add(archive_group)
    items = []
    speakers = {}
    for i in indices:
        r = rows[i]
        if r.get("sender"):
            private_terms.add(r["sender"])
            speakers.setdefault(r["sender"], f"p{len(speakers)+1:03d}")
        item = {
            "id": labels[i],
            "scope": "context" if i in contexts else "day",
            "text": r.get("text", ""),
        }
        if r.get("sender"):
            item["speaker_key"] = speakers[r["sender"]]
        for k in ("time", "url", "screen_items_before", "screen_items_after"):
            if r.get(k):
                item[k] = r[k]
        j = by_id.get(r.get("reply_to"))
        if j in labels and j != i:
            item["reply_to"] = labels[j]
        items.append(item)
    return {
        "date": day,
        "day_rows": len(today),
        "context_rows": len(contexts),
        "unavailable_replies": unavailable,
        "undated_rows": undated,
        "items": items,
        "private_terms": sorted(
            t for t in private_terms if isinstance(t, str) and t.strip()
        ),
        "excluded_links": source.get("reader_excluded_links", []),
    }


def visible_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from visible_strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key != "evidence":
                yield from visible_strings(item)


PRIVATE_PATTERNS = [
    re.compile(r"[\w.+%-]+@[\w.-]+\.[a-z]{2,}", re.I),
    re.compile(r"(?<![A-Za-z0-9_])wxid_[A-Za-z0-9][A-Za-z0-9_-]*", re.I),
    re.compile(r"(?<![0-9])1[3-9][0-9]{9}(?![0-9])"),
    re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)[^\s]+", re.I),
    re.compile(
        r"(?:邀请码|入群码|会议口令|密码|passcode|access[_-]?token|api[_-]?key)\s*[:=：]?\s*[A-Za-z0-9_-]{4,}",
        re.I,
    ),
]


def source_has_url(record, target):
    # A complete structured URL or a delimited address in visible source text.
    # Preserve queries and fragments; a common prefix does not establish a link.
    address = re.compile(
        r"(?<![A-Za-z0-9_/?#=&%.+~-])"
        + re.escape(target)
        + r"(?=$|[\s<>，。！？；、）】》」”’]|[)\],.;!](?:$|\s))"
    )
    return any(s == target or address.search(s) for s in visible_strings(record))


def check(day, draft):
    if day["date"] != draft.get("date"):
        raise ValueError("Draft date does not match the selected day.")
    records = {r["id"]: r for r in day["items"]}
    topics = draft.get("topics")
    if not isinstance(topics, list):
        raise ValueError("Draft must contain a topics array.")
    reading = draft.get("reading", [])
    if not isinstance(reading, list):
        raise ValueError("Reading must be an array.")
    if not topics and not reading and not str(draft.get("summary") or "").strip():
        raise ValueError("Explain the available coverage on an empty day.")
    for n, item in enumerate([*topics, *reading], 1):
        refs = item.get("evidence", [])
        if (
            not isinstance(refs, list)
            or not refs
            or any(r not in records for r in refs)
            or not any(records[r]["scope"] == "day" for r in refs)
        ):
            raise ValueError(f"Entry {n} needs evidence from the selected day.")
        urls = [r["url"] for r in item.get("resources", []) if r.get("url")]
        if item.get("url"):
            urls.append(item["url"])
        for url in urls:
            if not isinstance(url, str) or not any(
                records[r]["scope"] == "day" and source_has_url(records[r], url)
                for r in refs
            ):
                raise ValueError(
                    f"Entry {n} links to an address missing from its same-day evidence."
                )
    terms = day.get("private_terms", [])
    private_ids = set(records) | {
        r["speaker_key"] for r in records.values() if r.get("speaker_key")
    }
    for s in visible_strings(draft):
        if private_ids.intersection(
            re.findall(r"(?<![A-Za-z0-9_])(?:r[0-9]{4,}|p[0-9]{3,})(?![A-Za-z0-9_])", s)
        ):
            raise ValueError(
                "A private evidence or speaker ID appears in the public draft."
            )
        for v in terms:
            # Avoid treating a one-character display name as every use of that character.
            match = (
                (v.casefold() in s.casefold())
                if len(v.strip()) > 1
                else (
                    s.strip() == v
                    or re.search(r"(?:@|发言人[：:]?\s*)" + re.escape(v), s)
                )
            )
            if match:
                raise ValueError(
                    "A source identity or a marked private term appears in the draft."
                )
        if any(pattern.search(s) for pattern in PRIVATE_PATTERNS):
            raise ValueError(
                "Contact details, a local path or a possible credential appear in the draft."
            )
        if any(link and link in s for link in day.get("excluded_links", [])):
            raise ValueError(
                "An explicitly restricted source link appears in the draft."
            )
    return len(topics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sel = sub.add_parser("select")
    sel.add_argument("--source", required=True, type=Path)
    sel.add_argument("--day", required=True)
    sel.add_argument("--group", help="Exact group, when present in the local archive")
    sel.add_argument("--out", required=True, type=Path)
    audit = sub.add_parser("check")
    audit.add_argument("--day-input", required=True, type=Path)
    audit.add_argument("--draft", required=True, type=Path)
    args = p.parse_args()
    if args.mode == "select":
        result = select(read(args.source), args.day, args.group)
        write_new(args.out, result)
        print(
            f"Selected {result['day_rows']} same-day records and {result['context_rows']} prior rows. "
            f"Undated in source: {result['undated_rows']}. "
            f"Unresolved replies: {sum(result['unavailable_replies'].values())}."
        )
    else:
        count = check(read(args.day_input), read(args.draft))
        print(f"Checked dates, evidence IDs and privacy markers for {count} topics.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as error:
        sys.exit(str(error))
