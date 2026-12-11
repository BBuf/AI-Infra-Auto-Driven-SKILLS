"""Filter chronological, message-area WeChat OCR by centered calendar separators."""

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

WEEKDAYS = "一二三四五六日"
WEEKDAY = re.compile(r"\(?(?:星期|礼拜|周)([一二三四五六日天])\)?$")
CLOCK = re.compile(
    r"(?<!\d)(凌晨|早上|上午|中午|下午|晚上)?\s*(\d{1,2})\s*:\s*(\d{2})$"
)
RELATIVE = {"今天": 0, "昨天": 1, "前天": 2}
TYPICAL_LABEL = re.compile(
    r"(?:\d{1,4}[-./年月]\d{1,2}(?:[-./月]\d{1,2})?日?|今天|昨天|前天|"
    r"(?:星期|礼拜|周)[一二三四五六日天])(?:[()星期礼拜周一二三四五六日天凌晨早上下午晚中\d:]*)"
)


@dataclass
class Stamp:
    raw: str
    day: Optional[date] = None
    minute: Optional[int] = None
    issue: str = ""


def timestamp(text, as_of):
    value = unicodedata.normalize("NFKC", text).strip()
    clock = CLOCK.search(value)
    prefix = re.sub(r"\s+", "", value[: clock.start()] if clock else value)
    daypart, minute = "", None
    if clock:
        daypart, hour, mm = clock.groups()
        hour, mm = int(hour), int(mm)
        if mm >= 60 or hour >= 24 or (daypart and hour > 12):
            minute = -1
        else:
            if daypart in ("下午", "晚上") and hour < 12:
                hour += 12
            elif daypart in ("凌晨", "早上", "上午") and hour == 12:
                hour = 0
            elif daypart == "中午" and hour <= 5:
                hour += 12
            minute = hour * 60 + mm

    weekday = WEEKDAY.search(prefix)
    if weekday:
        prefix = prefix[: weekday.start()]
        weeknum = WEEKDAYS.index(weekday[1].replace("天", "日"))
    resolved = None
    try:
        if prefix in RELATIVE:
            resolved = as_of - timedelta(days=RELATIVE[prefix])
        elif not prefix and weekday:
            age = (as_of.weekday() - weeknum) % 7
            if age == 0:
                raise ValueError
            resolved = as_of - timedelta(days=age)
        elif prefix:
            full = re.fullmatch(r"(\d{4})([-./])(\d{1,2})\2(\d{1,2})", prefix)
            cn = re.fullmatch(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日?", prefix)
            short = re.fullmatch(r"(\d{1,2})[-./](\d{1,2})", prefix)
            if full:
                y, m, d = full[1], full[3], full[4]
            elif cn:
                y, m, d = cn.groups()
            elif short:
                y, m, d = None, short[1], short[2]
            else:
                return (
                    Stamp(text, issue="invalidLabel")
                    if TYPICAL_LABEL.fullmatch(re.sub(r"\s+", "", value))
                    else None
                )
            month, day = int(m), int(d)
            year = int(y) if y else as_of.year
            if not y and (month, day) > (as_of.month, as_of.day):
                # Recent Dec→Jan history may lack a year. An apparent future
                # day in the same season is insufficient to infer last year.
                if month >= 11 and as_of.month <= 2:
                    year -= 1
                else:
                    raise ValueError
            resolved = date(year, month, day)
        elif not clock:
            return None

        if minute == -1 or (
            resolved
            and (
                resolved > as_of
                or resolved.year < 2011
                or (weekday and resolved.weekday() != weeknum)
            )
        ):
            raise ValueError
    except (ValueError, OverflowError):
        return Stamp(text, issue="invalidLabel")
    return Stamp(text, resolved, minute)


def marker(image, line, as_of):
    width = image["width"]
    if width <= 0:
        return None
    center = (line["x"] + line["width"] / 2) / width
    if abs(center - 0.5) > 0.045 or line["width"] > width * 0.67:
        return None
    stamp = timestamp(line["text"], as_of)
    if stamp and line["confidence"] < 0.30:
        return Stamp(line["text"], issue="lowConfidence")
    return stamp


def conflicts(stamps):
    previous = None
    for current in stamps:
        if previous and (
            current.day < previous.day
            or (
                current.day == previous.day
                and previous.minute is not None
                and current.minute is not None
                and current.minute < previous.minute
            )
        ):
            return True
        previous = current
    return False


def page_days(image, as_of):
    """Return independent, ordered day anchors for a live page (never bare clocks)."""
    stamps = [marker(image, line, as_of) for line in image["lines"]]
    dated = [stamp for stamp in stamps if stamp and stamp.day]
    if any(stamp and stamp.issue for stamp in stamps) or conflicts(dated):
        return []
    return [stamp.day for stamp in dated]


def write_range(records, out_dir, start, end, as_of, capture_issue=None):
    """Write range.txt/range.json in an export directory. Bounds are inclusive."""
    if not start <= end <= as_of:
        raise ValueError("Invalid date range or observation date.")
    uncertainties = []
    segments = []
    segment = []
    for page_no, record in enumerate(records, 1):
        boundary, image = record["boundary"], record["image"]
        status = boundary["status"]
        if status not in ("first", "aligned", "identicalImage") or (
            page_no > 1 and status == "first"
        ):
            if segment:
                segments.append(segment)
            segment = []
            uncertainties.append(f"第 {page_no} 屏衔接或识别待核对 ({status})")
        omitted = set(boundary.get("matchedLineIndices", []))
        for index, line in enumerate(image["lines"]):
            if index not in omitted:
                segment.append(
                    (page_no, index, line["text"], marker(image, line, as_of))
                )
    if segment:
        segments.append(segment)

    anchors, output, transcript_blocks = [], [], []
    ignored = 0
    bracketed = False
    count = 0
    for rows in segments:
        dated = [s for _, _, _, s in rows if s and s.day]
        if conflicts(dated):
            uncertainties.append(
                f"第 {rows[0][0]}–{rows[-1][0]} 屏时间顺序矛盾，该段未归日"
            )
            ignored += sum(s is None for _, _, _, s in rows)
            continue
        # A bare time can belong to today or follow a previous day's label.
        # Use the enclosing independent calendar labels to resolve it.
        next_stamps = {}
        future = None
        for i in range(len(rows) - 1, -1, -1):
            stamp = rows[i][3]
            if stamp:
                next_stamps[i] = future
                if stamp.day or stamp.issue:
                    future = stamp if stamp.day else None
        current = None
        last_minute = None
        before = False
        emitted_heading = None
        block = None
        for i, (page, index, text, stamp) in enumerate(rows):
            if stamp:
                day = stamp.day
                following = next_stamps.get(i)
                if (
                    day is None
                    and not stamp.issue
                    and current
                    and (current == as_of or (following and current == following.day))
                    and (last_minute is None or last_minute <= stamp.minute)
                    and (
                        not following
                        or current != following.day
                        or following.minute is None
                        or stamp.minute <= following.minute
                    )
                ):
                    day = current
                if day is None:
                    # Do not carry a previous date over an ambiguous midnight.
                    uncertainties.append(f"第 {page} 屏第 {index+1} 行日期待核对")
                    current = None
                    last_minute = None
                    before = False
                    emitted_heading = None
                    continue
                if day != current or stamp.minute is not None:
                    last_minute = stamp.minute
                current = day
                if stamp.day:
                    anchors.append(
                        {
                            "page": page,
                            "line": index + 1,
                            "day": str(day),
                            "label": text,
                        }
                    )
                    before = before or day < start
                    bracketed = bracketed or (before and day > end)
                if start <= day <= end:
                    output.extend(["", f"〔{day} · 第 {page} 屏〕 {text}"])
                    emitted_heading = (page, day)
                    block = {
                        "date": str(day),
                        "label": text,
                        "lines": [],
                        "pages": [page],
                    }
                    transcript_blocks.append(block)
            elif current is None:
                ignored += 1
            elif start <= current <= end:
                if emitted_heading != (page, current):
                    output.append(f"〔{current} · 第 {page} 屏〕")
                    emitted_heading = (page, current)
                output.append(text)
                if block is not None:
                    block["lines"].append(text)
                    if page != block["pages"][-1]:
                        block["pages"].append(page)
                count += 1
    earlier = any(date.fromisoformat(a["day"]) < start for a in anchors)
    later = any(date.fromisoformat(a["day"]) > end for a in anchors)
    if not earlier:
        uncertainties.append("未读到起始日期之前的可靠日期分隔行")
    if not later:
        uncertainties.append("未读到结束日期之后的可靠日期分隔行")
    if earlier and later and not bracketed:
        uncertainties.append("两侧日期边界之间缺少连续可核对的画面")
    if capture_issue:
        uncertainties.append(str(capture_issue))
    result = {
        "startInclusive": str(start),
        "endInclusive": str(end),
        "observationDate": str(as_of),
        "status": "bounded" if bracketed and not uncertainties else "partial",
        "earlierBoundarySeen": earlier,
        "laterBoundarySeen": later,
        "messageLineCount": count,
        "undatedLinesExcluded": ignored,
        "anchors": anchors,
        "transcriptBlocks": transcript_blocks,
        "uncertainties": uncertainties,
    }
    summary = (
        "已读到连续截图中的日期区间两侧"
        if result["status"] == "bounded"
        else "部分覆盖"
    )
    lines = [
        f"微信 OCR · {start} 至 {end}",
        f"{summary}。区间内可归日的正文共 {count} 行。",
    ]
    if ignored:
        lines.append(f"另有 {ignored} 行缺少可靠日期，已从本文件略去。")
    lines.extend(uncertainties)
    lines.extend(output)
    base = Path(out_dir)
    with (base / "range.txt").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    try:
        with (base / "range.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except BaseException:
        (base / "range.txt").unlink()
        raise
    return result
