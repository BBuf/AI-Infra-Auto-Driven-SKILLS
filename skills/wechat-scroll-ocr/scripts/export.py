#!/usr/bin/env python3
"""Export visible WeChat history or transcribe user-supplied chat screenshots."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent


class ExportError(Exception):
    pass


def run(*args):
    command = list(map(str, args))
    if command[1:2] == ["shot"] and command[-2:] == ["--mode", "native"]:
        # Let the helper dismiss its own screenshot editor even when the user
        # interrupts the export while that editor has the keyboard focus.
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as child:
            try:
                stdout, stderr = child.communicate()
            except KeyboardInterrupt:
                while child.returncode is None:
                    try:
                        child.communicate()
                    except KeyboardInterrupt:
                        continue
                raise
        proc = subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
    else:
        proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise ExportError(
            proc.stderr.strip() or f"{args[0]} exited with {proc.returncode}"
        )
    return proc.stdout


def build(name, work):
    binary = work / name
    run("/usr/bin/swiftc", HERE / (name + ".swift"), "-o", binary)
    return binary


def group_key(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def native_key(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def matching_group(lines, group, native=False):
    key = native_key if native else group_key
    expected = key(group)
    # Only the title row establishes identity. A later row may be a pinned
    # message mentioning another group.
    title = next((key(line) for line in lines if line.strip()), "")
    return title == expected or re.sub(r"\s*\(\d+\)$", "", title) == expected


def new_output(path):
    path = path.expanduser().absolute()
    path.mkdir(parents=True, mode=0o700, exist_ok=False)
    return path


def imported(images, target):
    pages = []
    for i, original in enumerate(images, 1):
        name = f"page-{i:04d}{original.suffix.lower()}"
        dest = target / "pages" / name
        shutil.copyfile(original, dest)
        pages.append(dest)
    return pages


def get_window(cap, window_id, native=False):
    for window in json.loads(run(cap, "list")):
        if window["id"] == window_id:
            if not native and window.get("shareable") is False:
                raise ExportError(
                    "系统的 ScreenCaptureKit 可选窗口列表中没有这个微信窗口。请核对窗口是否在当前桌面。"
                )
            return window
    raise ExportError("找不到指定的屏幕上微信窗口。请重新运行 windows。")


def read_frame(cap, ocr, args, work, window_size):
    # A single capture supplies both identity and body, so a chat switch between
    # two screenshots cannot cause another conversation to enter the export.
    pane, header, body = [
        work / name for name in ("pane.png", "header.png", "body.png")
    ]
    pane.unlink(missing_ok=True)
    now = get_window(cap, args.window, args.native)
    if (now["width"], now["height"]) != window_size:
        raise ExportError("窗口大小发生变化，请重新校准裁剪区域。")
    mode = ["--mode", "native"] if args.native else []
    run(cap, "shot", args.window, pane, "--rect", ",".join(map(str, args.pane)), *mode)
    header.unlink(missing_ok=True)
    body.unlink(missing_ok=True)
    run(cap, "bands", pane, args.header_end, args.body_top, args.body_end, header, body)
    lines = json.loads(run(ocr, "--lines", header))
    if not matching_group(lines, args.group, args.native):
        raise ExportError("本屏标题与指定会话不符或无法读清。本屏未计入结果。")
    if args.native:
        page = json.loads(run(ocr, "--page", body))
        if not page["lines"]:
            raise ExportError("已核实群名，但微信截图的正文未识别到文字。")
        # The frozen editor can change its tint between frames. Text and position
        # identify stationary messages without relying on identical PNG bytes.
        fingerprint = tuple(
            (native_key(line["text"]), round(line["x"] / 4), round(line["y"] / 4))
            for line in page["lines"]
        )
        if any(
            text in {"坐标", "座標", "色值", "colorvalue"}
            or any(hint in text for hint in ("复制色值", "複製色值", "copycolorvalue"))
            for text, _, _ in fingerprint
        ):
            raise ExportError("微信截图取色器遮挡正文。本屏未计入结果。")
        return body, fingerprint, page
    digest = hashlib.sha256(body.read_bytes()).hexdigest()
    return body, digest, None


def capture_pages(args, cap, ocr, target, work, interval):
    window = get_window(cap, args.window, args.native)
    size = (window["width"], window["height"])
    x, y, width, height = args.pane
    point = (x + width / 2, y + height * (args.body_top + args.body_end) / 2)
    step = max(1, round(size[1] * height * (args.body_end - args.body_top) * 0.48))
    pages = []
    digest = None
    try:
        for i in range(args.pages):
            if interval and date.today() != interval[2]:
                return pages, "采集期间本地日期已变更，请重新核对相对日期。"
            if i:
                if args.manual:
                    print("请在目标群向上滚动约半屏，然后停住。", flush=True)
                else:
                    action = "native-scroll" if args.native else "scroll"
                    run(cap, action, args.window, *point, step)
                previous_sample = None
                deadline = time.monotonic() + (args.wait if args.manual else 10)
                while time.monotonic() < deadline:
                    time.sleep(0.5)
                    image, candidate, page = read_frame(cap, ocr, args, work, size)
                    if candidate != digest and candidate == previous_sample:
                        break
                    previous_sample = candidate
                else:
                    return pages, "未观察到新的稳定画面。仅导出已核对的屏幕。"
            else:
                image, candidate, page = read_frame(cap, ocr, args, work, size)
            dest = target / "pages" / f"capture-{i+1:04d}.png"
            shutil.copyfile(image, dest)
            pages.insert(0, dest)  # Capture moves toward older history.
            digest = candidate
            print(f"已采集 {i+1}/{args.pages} 屏", flush=True)
            if interval:
                from chat_dates import page_days

                start, _, as_of = interval
                if date.today() != as_of:
                    # This screen may mix two interpretations of “昨天”.
                    pages.pop(0)
                    dest.unlink()
                    return pages, "采集期间本地日期已变更，请重新核对相对日期。"
            if interval or args.native:
                if page is None:
                    page = json.loads(run(ocr, "--page", dest))
                page["file"] = dest.name
                (work / (dest.stem + ".json")).write_text(
                    json.dumps(page, ensure_ascii=False), encoding="utf-8"
                )
            if interval:
                days = page_days(page, as_of)
                if days and days == sorted(days) and days[0] < start:
                    return pages, None
    except KeyboardInterrupt:
        return pages, "已停止采集。"
    except ExportError as error:
        return pages, str(error)
    if interval:
        return pages, f"已达 {args.pages} 屏上限，仍未看见早于起日的可信日期标签。"
    return pages, None


def iso_day(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def add_date_options(command):
    group = command.add_mutually_exclusive_group()
    group.add_argument(
        "--previous-week", action="store_true", help="previous complete Monday–Sunday"
    )
    group.add_argument(
        "--last-7-days",
        action="store_true",
        help="seven completed local dates, excluding today",
    )
    group.add_argument(
        "--start", type=iso_day, metavar="YYYY-MM-DD", help="first included date"
    )
    command.add_argument(
        "--end",
        type=iso_day,
        metavar="YYYY-MM-DD",
        help="last included date, used with --start",
    )


def requested_interval(args, parser):
    if bool(args.start) != bool(args.end):
        parser.error("--start and --end must be used together")
    if not (args.previous_week or args.last_7_days or args.start):
        if getattr(args, "as_of", None):
            parser.error("--as-of requires a date range")
        return None
    as_of = args.as_of if args.cmd == "images" else date.today()
    if as_of is None:
        parser.error(
            "图片按日期导出需要 --as-of YYYY-MM-DD（截图时的本地日期），以识别昨天、星期等标签。"
        )
    if args.previous_week:
        end = as_of - timedelta(days=as_of.weekday() + 1)
        start = end - timedelta(days=6)
    elif args.last_7_days:
        start, end = as_of - timedelta(days=7), as_of - timedelta(days=1)
    else:
        start, end = args.start, args.end
    if start > end or end > as_of:
        parser.error("expected start <= end <= capture date")
    return start, end, as_of


def rect_value(value):
    try:
        x, y, w, h = (float(n) for n in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected X,Y,W,H")
    if not (
        x >= 0
        and y >= 0
        and w > 0
        and h > 0
        and x + w <= 1.000000001
        and y + h <= 1.000000001
    ):
        raise argparse.ArgumentTypeError(
            "crop must fit inside normalized window bounds"
        )
    return x, y, w, h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "windows", help="list only visible WeChat windows and capture permissions"
    )
    images = sub.add_parser(
        "images", help="transcribe cropped chat screenshots in oldest-to-newest order"
    )
    images.add_argument("--out", type=Path, required=True)
    images.add_argument("images", nargs="+", type=Path)
    images.add_argument(
        "--as-of",
        type=iso_day,
        metavar="YYYY-MM-DD",
        help="local date shown by WeChat when all imported screenshots were taken",
    )
    add_date_options(images)
    live = sub.add_parser(
        "live",
        help="capture an identified conversation, starting at its newest desired page",
    )
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--window", type=int, required=True)
    live.add_argument("--group", required=True)
    live.add_argument(
        "--native",
        action="store_true",
        help="capture each page using WeChat's own screenshot editor",
    )
    live.add_argument(
        "--pane",
        type=rect_value,
        required=True,
        help="chat column X,Y,W,H relative to window, including title",
    )
    live.add_argument("--header-end", type=float, default=0.08)
    live.add_argument("--body-top", type=float, default=0.09)
    live.add_argument("--body-end", type=float, default=0.80)
    live.add_argument(
        "--pages",
        type=int,
        help="total page limit including first (default 3, or 300 for date ranges)",
    )
    live.add_argument(
        "--manual", action="store_true", help="observe scrolling performed by user"
    )
    live.add_argument(
        "--wait", type=float, default=45, help="seconds to wait per manual scroll"
    )
    add_date_options(live)
    args = parser.parse_args()
    interval = requested_interval(args, parser) if args.cmd != "windows" else None
    if args.cmd == "live":
        if args.pages is None:
            args.pages = 300 if interval else 3
        if not (
            args.group.strip()
            and 0 < args.header_end <= args.body_top < args.body_end <= 1
            and args.pages >= 1
            and math.isfinite(args.wait)
            and args.wait > 0
        ):
            parser.error(
                "expected a group name, ordered crop bounds, and a positive page count and wait"
            )
    if args.cmd == "images" and not all(p.is_file() for p in args.images):
        parser.error("an input image does not exist")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="wechat-scroll-ocr-") as temp:
        work = Path(temp)
        if args.cmd in ("windows", "live"):
            cap = build("capture", work)
        if args.cmd == "windows":
            print(
                json.dumps(
                    {
                        "permissions": json.loads(run(cap, "check")),
                        "windows": json.loads(run(cap, "list")),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        ocr = build("transcribe", work)
        if args.cmd == "live":
            get_window(cap, args.window, args.native)
        target = new_output(args.out)
        evidence = target / "evidence" if interval else target
        (evidence / "pages").mkdir(parents=True, mode=0o700)
        stop = None
        if args.cmd == "images":
            pages = imported(args.images, evidence)
        else:
            pages, stop = capture_pages(args, cap, ocr, evidence, work, interval)
        note = {
            "origin": "wechat-scroll-ocr-v1",
            "runId": uuid.uuid4().hex,
            "mode": args.cmd,
            "group": getattr(args, "group", None),
            "ownedImages": [
                {
                    "image": p.relative_to(target).as_posix(),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
                for p in pages
            ],
            "pagesInReadingOrder": [
                str(p.relative_to(target)) if interval else p.name for p in pages
            ],
            "stop": stop,
        }
        if args.cmd == "live" and args.native:
            note["captureMethod"] = "wechat-native"
        if pages:
            try:
                cached = [work / (p.stem + ".json") for p in pages]
                use_cache = args.cmd == "live" and (interval or args.native)
                if use_cache and all(p.is_file() for p in cached):
                    run(ocr, "--from-pages", evidence, *cached)
                else:
                    run(ocr, "--output", evidence, *pages)
            except ExportError as error:
                note["ocrError"] = str(error)
        coverage = None
        if interval:
            from chat_dates import write_range

            start, end, as_of = interval
            metadata = evidence / "ocr.json"
            records = (
                json.loads(metadata.read_text(encoding="utf-8"))
                if metadata.is_file()
                else []
            )
            coverage = write_range(
                records,
                target,
                start,
                end,
                as_of,
                capture_issue=stop or note.get("ocrError"),
            )
            note["range"] = {
                "start": start.isoformat(),
                "end": end.isoformat(),
                "asOf": as_of.isoformat(),
                "status": coverage["status"],
                "details": "range.json",
                "transcript": "range.txt",
                "unfilteredEvidence": "evidence/",
            }
        (target / "run.json").write_text(
            json.dumps(note, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if interval:
            print(target / "range.txt", flush=True)
        if stop or "ocrError" in note or (coverage and coverage["status"] != "bounded"):
            print(
                stop
                or note.get("ocrError")
                or "日期范围尚未核实完整，详见 range.json。",
                file=sys.stderr,
            )
            if pages:
                print(f"已保留 {len(pages)} 屏供核对。", file=sys.stderr)
            return 2
        if not interval:
            print(target / "transcript.txt")
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ExportError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
