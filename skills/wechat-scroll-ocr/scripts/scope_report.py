#!/usr/bin/env python3
"""Select one group's local calendar dates for an offline technical report."""

import argparse
import calendar
import hashlib
import json
import re
from datetime import date
from pathlib import Path

from chat_links import collect_links, collect_remotes, reader_exclusions, reader_url
from report_workflow import atomic_json, json_hash


def local_day(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
    ):
        raise ValueError("Expected an archive-local date in YYYY-MM-DD format")
    return date.fromisoformat(value)


def period_bounds(args):
    if args.month is not None:
        first = local_day(args.month + "-01")
        last = calendar.monthrange(first.year, first.month)[1]
        return first, first.replace(day=last)
    if args.year is not None:
        first = local_day(args.year + "-01-01")
        return first, first.replace(month=12, day=31)
    return tuple(local_day(value) for value in args.date_range)


def observed_calendar(days, start, end):
    """Summarize date evidence in space proportional to observed days."""
    observed = sorted(set(days))
    by_month = {}
    gaps = []
    cursor = start.toordinal()
    for day in observed:
        month = day.isoformat()[:7]
        by_month[month] = by_month.get(month, 0) + 1
        if day.toordinal() > cursor:
            gaps.append(
                [
                    date.fromordinal(cursor).isoformat(),
                    date.fromordinal(day.toordinal() - 1).isoformat(),
                ]
            )
        cursor = day.toordinal() + 1
    if cursor <= end.toordinal():
        gaps.append([date.fromordinal(cursor).isoformat(), end.isoformat()])
    return {
        "calendar_days": (end - start).days + 1,
        "observed_days": len(observed),
        "observed_days_by_month": by_month,
        "unobserved_ranges": gaps,
    }


def scope(source, group, start, end, *, through_id=None):
    if not group.strip() or source.get("group") != group:
        raise ValueError("Group name must match the archive exactly")
    if end < start:
        raise ValueError("End date precedes start date")
    rows = source.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Expected a prepared source JSON containing rows")
    private_terms = source.get("private_terms", [])
    if not isinstance(private_terms, list) or not all(
        isinstance(term, str) and term.strip() for term in private_terms
    ):
        raise ValueError("Expected private_terms to be an array of nonempty strings")
    capture = source.get("capture", {})
    if not isinstance(capture, dict):
        raise ValueError("Expected capture metadata to be an object")
    if capture.get("group", group) != group:
        raise ValueError("Capture and archive group names disagree")
    if "rowsDigest" in capture and capture["rowsDigest"] != json_hash(rows):
        raise ValueError("Archived rows do not match the capture digest")

    seen, selected, days = set(), [], []
    undated = 0
    reached = False
    previous_day = None
    for row in rows:
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            raise ValueError("Expected a unique, nonempty ID for every archive row")
        seen.add(rid)
        if row.get("group", group) != group:
            raise ValueError(f"Row {rid} belongs to a different group")
        if row.get("date") in (None, ""):
            undated += 1
            continue
        day = local_day(row["date"])
        if through_id is not None:
            if previous_day is not None and day < previous_day:
                raise ValueError("An inclusive cutoff needs chronological archive rows")
            previous_day = day
        if start <= day <= end and not reached:
            selected.append(row)
            days.append(day)
            reached = day == end and rid == through_id
    if through_id is not None and not reached:
        raise ValueError("The cutoff ID must identify a record on the final date")

    by_id = {row["id"]: row for row in selected}
    topics = [
        topic
        for topic in source.get("topics", [])
        if topic.get("refs") and all(rid in by_id for rid in topic["refs"])
    ]
    reviews = []
    for review in source.get("verified_url_boundaries", []):
        row = by_id.get(review["id"])
        if row is None:
            continue
        if not row.get("fingerprint") or row["fingerprint"] != review.get(
            "fingerprint"
        ):
            raise ValueError(f"URL boundary fingerprint differs at {row['id']}")
        reviews.append(review)
    # A card/link on a selected message travels with its parent. A flat list of
    # supplementary URLs, by itself, cannot establish the date a URL was shared.
    restricted = {"rows": selected, "verified_url_boundaries": reviews}
    local_links = set(collect_links(restricted)) | set(collect_remotes(restricted))
    global_links = source.get("verified_chat_links", [])
    if not isinstance(global_links, list) or not all(
        isinstance(url, str) for url in global_links
    ):
        raise ValueError("Expected verified_chat_links to be an array of URLs")
    unbound = len(set(global_links) - local_links)
    # A signed share can resolve to a stable public article path. Preserve an
    # explicit exclusion for either representation without copying off-period URLs.
    candidates = set(local_links)
    candidates.update(filter(None, (reader_url(url) for url in local_links)))
    scoped_exclusions = sorted(reader_exclusions(source) & candidates)
    coverage = [
        f"按归档中消息的本地日期筛选 {start} 至 {end}（含首尾），取得 {len(selected)} 条。"
    ]
    calendar_info = observed_calendar(days, start, end)
    coverage.append(
        f"所选 {calendar_info['calendar_days']} 个自然日中，"
        f"{calendar_info['observed_days']} 天有可定位的消息。未见消息的日期无法据此判断是否有讨论。"
    )
    if reached:
        coverage.append("截止日仅计至指定记录（含该条），未按整日统计。")
    if days:
        coverage.append(f"入选消息最早为 {min(days)}，最晚为 {max(days)}。")
    if undated:
        coverage.append(f"原归档有 {undated} 条记录缺少日期，未能判定是否属于本期。")
    if unbound:
        coverage.append(
            f"原归档有 {unbound} 个顶层补录链接无法从本期消息核定分享日期。"
        )
    # The date range is a filter, not a coverage or file-ownership assertion.
    return {
        "group": group,
        "start": start.isoformat(),
        "end": end.isoformat(),
        **restricted,
        "topics": topics,
        "coverage": coverage,
        "reader_excluded_links": scoped_exclusions,
        "private_terms": private_terms,
        "period_scope": {
            **calendar_info,
            **({"through_id": through_id} if reached else {}),
            "candidate_rows": len(rows),
            "selected_rows": len(selected),
            "undated_rows": undated,
            "unattributed_supplemental_urls": unbound,
            "first_observed": min(days).isoformat() if days else None,
            "last_observed": max(days).isoformat() if days else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument(
        "--through-id",
        help="Include rows through this ID on the final date, in archive order",
    )
    period = parser.add_mutually_exclusive_group(required=True)
    period.add_argument("--month", metavar="YYYY-MM")
    period.add_argument("--year", metavar="YYYY")
    period.add_argument("--range", dest="date_range", nargs=2, metavar=("START", "END"))
    parser.add_argument(
        "--out", required=True, type=Path, help="New private source JSON"
    )
    args = parser.parse_args()
    try:
        start, end = period_bounds(args)
        payload = args.source.read_bytes()
        scoped = scope(
            json.loads(payload), args.group, start, end, through_id=args.through_id
        )
        scoped["period_scope"]["source_sha256"] = hashlib.sha256(payload).hexdigest()
        atomic_json(args.out, scoped, create=True)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    count = 3 if args.through_id is not None else 2
    print(" ".join(scoped["coverage"][:count]))


if __name__ == "__main__":
    main()
