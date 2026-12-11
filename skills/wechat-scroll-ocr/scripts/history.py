"""Capture only the verified group's visible, newest-first WeChat history list."""

import argparse
import collections
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from datetime import date, datetime
from pathlib import Path

import numpy as np
from history_geometry import corroborate, edges, evidence
from PIL import Image
from report_workflow import json_lines

HERE = Path(__file__).resolve().parent
CAP = None
OCR = None
DATE_RE = re.compile(
    r"(?P<year>20\d\d)\s*[年/.\-]\s*(?P<month>\d{1,2})\s*[月/.\-]\s*(?P<day>\d{1,2})\s*[日号]?\s*(?P<hour>\d{1,2})\s*[:：]\s*(?P<minute>\d{2})\s*$"
)


def cmd(*args):
    p = subprocess.run(list(map(str, args)), capture_output=True, text=True, timeout=18)
    if p.returncode:
        raise ValueError(p.stderr.strip() or f"{Path(args[0]).name} failed")
    return p.stdout


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split())


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def load_rows(path):
    return json_lines(path) if path.exists() else []


def correct_title(raw, group):
    s = norm(raw).translate(
        str.maketrans({"“": '"', "”": '"', "「": '"', "」": '"', "'": '"'})
    )
    s = re.sub(r"\(\d+\)$", "", s)
    return s in {f'"{norm(group)}"的聊天记录', f"{norm(group)}的聊天记录"}


def history_window(group, wid):
    candidates = [
        w
        for w in json.loads(cmd(CAP, "list"))
        if correct_title(w["title"], group) and (not wid or w["id"] == wid)
    ]
    if len(candidates) != 1:
        raise ValueError("目标群的独立聊天记录窗口缺失或不唯一")
    w = candidates[0]
    if not w["frontmost"]:
        raise ValueError("微信未处于前台")
    return w


def timestamp(line, width):
    raw = unicodedata.normalize("NFKC", line["text"]).strip()
    hit = DATE_RE.search(raw)
    if not hit:
        return None
    # Single OCR observation may contain the sender and the date at opposite ends.
    if line["x"] + line["width"] < width * 0.84:
        return None
    if hit.start() == 0 and line["x"] < width * 0.39:
        return None
    try:
        when = datetime(
            *[int(hit[k]) for k in ("year", "month", "day", "hour", "minute")]
        )
    except ValueError:
        return None
    return when, raw[: hit.start()].strip()


def interior_stamps(info):
    labels = []
    for line in info["lines"]:
        parsed = timestamp(line, info["width"])
        if not parsed:
            continue
        margin = min(line["y"], info["height"] - line["y"] - line["height"])
        if margin < max(info["scale"] * 4, line["height"] * 1.1):
            continue
        labels.append((parsed[0], line))
    return labels


def crossed_start(info, start, page):
    # A clipped digit can turn 2026 into 2020. Require at least TWO distinct
    # chronological interior header positions below the cutoff and independently
    # reread their timestamp windows at enlarged resolution.
    records = interior_stamps(info)
    if any(b[0] > a[0] for a, b in zip(records, records[1:])):
        return False
    out = [item for item in records if item[0].date() < start]
    if len(out) < 2 or len({d for d, _ in out}) < 2:
        return False
    from history_audit import read_box

    verified = set()
    with Image.open(page) as src:
        for dt, ln in out:
            if ln["x"] < info["width"] * 0.4:
                continue
            sc = info["scale"]
            x, y, w, h = [ln[k] for k in ("x", "y", "width", "height")]
            box = (
                max(0, math.floor(x - 6 * sc)),
                max(0, math.floor(y - 3 * sc)),
                min(src.width, math.ceil(x + w + 6 * sc)),
                min(src.height, math.ceil(y + h + 3 * sc)),
            )
            words = " ".join(read_box(src, box))
            check = timestamp(dict(ln, text=words), info["width"])
            if check and check[0] == dt:
                verified.add(dt)
            if len(verified) >= 2:
                return True
    return False


def inspect_page(pane, group, size):
    result = json.loads(cmd(OCR, "--page", pane))
    w, h = result["width"], result["height"]
    scale = w / size["width"]
    header = [r for r in result["lines"] if r["y"] / scale < 39]
    if not any(correct_title(r["text"], group) for r in header):
        raise ValueError("原生截图内没有核实目标群的聊天记录标题")
    tabs = [r for r in result["lines"] if 95 < r["y"] / scale < 131]
    tabtext = "".join(norm(r["text"]) for r in tabs)
    if not all(x in tabtext for x in ("日期", "群成员")):
        raise ValueError("未能核对聊天记录分类栏")
    search = [norm(r["text"]) for r in result["lines"] if 44 < r["y"] / scale < 90]
    if not any(
        re.fullmatch(r"[^\w\u4e00-\u9fff]{0,3}搜索", s)
        or s in ("q搜索", "搜索", "a搜索", "o搜索")
        for s in search
    ):
        raise ValueError("搜索框不是空白的「搜索」状态")
    top = round(138 * scale)
    bottom = h - round(2 * scale)
    info = {"width": w, "height": bottom - top, "scale": scale, "lines": []}
    for line in result["lines"]:
        yc = line["y"] + line["height"] / 2
        if top <= yc < bottom:
            info["lines"].append(dict(line, y=line["y"] - top))
    if any(
        "复制色值" in line["text"] or "选择发送日期" in line["text"]
        for line in info["lines"]
    ):
        raise ValueError("正文被原生取色工具或日期选择器遮挡")
    return info, top, bottom


def shoot(w, group, path, scratch):
    src = scratch / "pane.png"
    src.unlink(missing_ok=True)
    cmd(CAP, "shot", w["id"], src, "--mode", "native", "--rect", "0,0,1,1")
    info, top, bottom = inspect_page(src, group, w)
    with Image.open(src) as im:
        body = im.crop((0, top, im.width, bottom))
        body.save(path, format="PNG", compress_level=2)
    return info


def align(old, new):
    a_path, a_info, a_edges = old
    b_path, b_info, b_edges = new
    seam = evidence(*a_edges, *b_edges)
    corroborate(a_info, b_info, seam)
    if seam["status"] != "gap":
        return seam
    # A looping sticker can change most of its own region while adjacent timestamp,
    # sender and body text remain exactly registered. Confirm the proposed pixel
    # displacement on independent x strips and uniquely positioned text rows.
    dy = seam.get("shift_candidate")
    if (
        dy is not None
        and seam.get("score", 0) > 0.79
        and seam["score"] - seam.get("rival", 1) > 0.052
    ):
        left = a_edges[1][dy:]
        right = b_edges[1][: len(left)]
        lanes = []
        for xlo in range(0, 384, 64):
            a = left[:, xlo : xlo + 64]
            b = right[:, xlo : xlo + 64]
            ink = int(a.sum() + b.sum())
            overlap = a & b
            rows = np.where(overlap.sum(axis=1) >= 2)[0]
            if (
                ink >= 140
                and len(rows) >= 13
                and rows[-1] - rows[0] >= 45
                and 2 * int(overlap.sum()) / ink >= 0.91
            ):
                lanes.append(xlo // 64)
        matches = []
        bykey = collections.defaultdict(list)
        for line in b_info["lines"]:
            bykey[norm(line["text"])].append(line)
        for line in a_info["lines"]:
            key = norm(line["text"])
            if len(key) < 3 or key == "定位到聊天位置":
                continue
            y = line["y"] + line["height"] / 2 - dy
            if not 0 <= y < len(left):
                continue
            if any(
                abs(n["x"] - line["x"]) < 18 and abs(n["y"] + n["height"] / 2 - y) < 5
                for n in bykey.get(key, [])
            ):
                matches.append((key, y))
        distinct = len(set(k for k, _ in matches))
        spread = max((y for _, y in matches), default=0) - min(
            (y for _, y in matches), default=0
        )
        strong_text = (
            distinct >= 3
            and spread > 65
            and sum(min(30, len(k)) for k in set(k for k, _ in matches)) >= 18
        )
        ys = set(round(y / 12) for _, y in matches)
        independent = (
            strong_text
            and distinct >= 4
            and len(ys) >= 3
            and spread > max(150, 0.38 * len(left))
            and any(len(k) >= 7 and not k.startswith("20") for k, _ in matches)
            and seam["pixel_dice"] > 0.59
            and seam["score"] > 0.80
            and seam["score"] - seam["rival"] > 0.13
        )
        if (
            independent
            or (len(lanes) >= 2 and strong_text)
            or (len(lanes) >= 3 and seam["pixel_dice"] > 0.78 and seam["score"] > 0.87)
            or (strong_text and seam["pixel_dice"] > 0.76 and seam["score"] > 0.88)
        ):
            return dict(
                seam,
                status="same-view" if dy <= 2 else "alignedHybrid",
                pixel_lanes=lanes,
                matched_labels=distinct,
            )

    # Background accents and animated media may vary across successive snips.
    # Derive a displacement independently from several unique OCR observations.
    def unique(info):
        groups = collections.defaultdict(list)
        for line in info["lines"]:
            t = norm(line["text"])
            if len(t) >= 3:
                groups[t].append(line)
        return {t: ls[0] for t, ls in groups.items() if len(ls) == 1}

    aa, bb = unique(a_info), unique(b_info)
    shifts = []
    for t in aa.keys() & bb.keys():
        a, b = aa[t], bb[t]
        dy = (a["y"] + a["height"] / 2) - (b["y"] + b["height"] / 2)
        if -4 <= dy < a_info["height"] - 65 and abs(a["x"] - b["x"]) < 14:
            shifts.append((dy, b["y"], t))
    if not shifts:
        return seam
    groups = [
        [(d, y, t) for d, y, t in shifts if abs(d - k) <= 4] for k, _, _ in shifts
    ]
    best = max(groups, key=len)
    if len(best) < 4 or len(best) < len(shifts) * 0.75:
        return seam
    if max(y for _, y, _ in best) - min(y for _, y, _ in best) < 75:
        return seam
    if sum(min(20, len(t)) for _, _, t in best) < 20:
        return seam
    off = max(0, round(float(np.median([d for d, _, _ in best]))))
    return dict(
        seam,
        status="same-view" if off <= 2 else "alignedOCR",
        shift_candidate=off,
        ocrAgreement=len(best),
        overlap_rows=a_info["height"] - off,
    )


def seek_recent(w, group, cutoff, scratch):
    """Begin at a verified top of the unfiltered list or above the requested end."""
    prior = None
    repeated = 0
    for _ in range(2500):
        file = scratch / "seek.png"
        info = shoot(w, group, file, scratch)
        marked = interior_stamps(info)
        if marked and max(d for d, _ in marked).date() > cutoff:
            return "later-date-visible"
        # Date and sender positions plus the actual image content establish movement.
        frame = (file, info, edges(file))
        if prior is not None:
            edge = align(
                frame, prior
            )  # The inspected physical motion is towards newer.
            if edge["status"] == "same-view":
                repeated += 1
                if repeated >= 2:
                    return "stationary-top"
            else:
                repeated = 0
        prior = frame
        cmd(CAP, "native-scroll", w["id"], ".60", ".70", 850)
        time.sleep(0.55 if not repeated else 1.2)
    raise ValueError(
        "未能确认最新消息或截止日之后的消息，请重新打开该群的未筛选聊天记录"
    )


def track(args):
    root = args.run
    if root.is_symlink():
        raise ValueError("运行目录不可为符号链接")
    if root.exists() and any(root.iterdir()) and not (root / "run.json").is_file():
        raise ValueError("输出目录须为空，或是已有的本技能历史运行")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    import fcntl

    lock = (root / ".capture.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for sub in ("pages", "cache"):
        if (root / sub).is_symlink():
            raise ValueError("受管理目录不可为符号链接")
        (root / sub).mkdir(mode=0o700, exist_ok=True)
    manifest = root / "pages.jsonl"
    states = load_rows(manifest)
    statefile = root / "run.json"
    state = json.loads(statefile.read_text()) if statefile.exists() else {}
    expected = dict(
        group=args.group,
        startInclusive=str(args.start),
        endInclusive=str(args.end),
        kind="wechat-native-history",
    )
    if state and (
        state.get("origin") != "wechat-history-capture-v1"
        or any(state.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("已有运行与目标群或日期不符")
    w = history_window(args.group, args.window)
    old_detail = state.pop("detail", "")
    state.pop("finishedAt", None)
    state.update(
        expected,
        stop="running",
        pages=len(states),
        historyWindowID=w["id"],
        origin="wechat-history-capture-v1",
        runId=state.get("runId") or uuid.uuid4().hex,
        start=str(args.start),
        end=str(args.end),
        records="messages.jsonl",
    )
    write_json(statefile, state)
    prev = None
    offset = 0
    resume = bool(states)
    if states:
        last = states[-1]
        path = root / last["image"]
        info = json.loads((root / last["ocr"]).read_text())
        prev = path, info, edges(path)
        offset = last["offset"]
    effective_step = args.step
    stable = 0
    try:
        with tempfile.TemporaryDirectory(dir=root) as temp:
            scratch = Path(temp)
            if not states:
                state["upperVerification"] = seek_recent(
                    w, args.group, args.end, scratch
                )
                write_json(statefile, state)
            while True:
                page = scratch / "body.png"
                info = shoot(w, args.group, page, scratch)
                cur = (page, info, edges(page))
                seam = (
                    {"status": "first", "shift_candidate": 0}
                    if prev is None
                    else align(prev, cur)
                )
                if seam["status"] == "gap":
                    # If the UI is still loading a thumbnail, retry the SAME position.
                    for delay in (0.45, 1.2):
                        time.sleep(delay)
                        info = shoot(w, args.group, page, scratch)
                        cur = (page, info, edges(page))
                        seam = align(prev, cur)
                        if seam["status"] != "gap":
                            break
                if (
                    seam["status"] == "gap"
                    and prev is not None
                    and (not resume or "相邻屏" in old_detail)
                ):
                    # Return partway toward the last verified viewport. Only a frame
                    # with a new independently verified overlap can be committed.
                    for _ in range(2):
                        back = max(28, effective_step // 2)
                        cmd(CAP, "native-scroll", w["id"], ".60", ".70", back)
                        time.sleep(max(0.45, args.settle))
                        info = shoot(w, args.group, page, scratch)
                        cur = (page, info, edges(page))
                        seam = align(prev, cur)
                        effective_step = max(60, back)
                        if seam["status"] != "gap":
                            break
                if seam["status"] == "gap":
                    q = root / "candidate"
                    q.mkdir(exist_ok=True)
                    page.replace(q / "body.png")
                    write_json(q / "ocr.json", info)
                    write_json(q / "seam.json", seam)
                    raise ValueError("相邻屏没有可靠重叠；已保留待核对候选图，没有跳过")
                if seam["status"] == "same-view":
                    if not resume:
                        stable += 1
                else:
                    stable = 0
                    offset += seam["shift_candidate"]
                    n = len(states) + 1
                    name = f"{n:08d}"
                    img = root / "pages" / f"{name}.png"
                    cache = root / "cache" / f"{name}.json"
                    info["sha256"] = hashlib.sha256(page.read_bytes()).hexdigest()
                    img_tmp = page
                    img_tmp.replace(img)
                    write_json(cache, info)
                    cache_hash = hashlib.sha256(cache.read_bytes()).hexdigest()
                    stamps = [
                        t.isoformat(" ", timespec="minutes")
                        for t, _ in interior_stamps(info)
                    ]
                    row = {
                        "index": n,
                        "image": str(img.relative_to(root)),
                        "sha256": info["sha256"],
                        "ocr": str(cache.relative_to(root)),
                        "ocrSha256": cache_hash,
                        "offset": offset,
                        "times": stamps,
                        "seam": seam["status"],
                        "shift": seam["shift_candidate"],
                    }
                    with manifest.open("a") as fp:
                        fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    states.append(row)
                    prev = img, info, cur[2]
                    state.update(
                        pages=n,
                        latest=state.get("latest") or max(stamps, default=None),
                        earliest=min(
                            filter(
                                None, [state.get("earliest"), min(stamps, default=None)]
                            ),
                            default=None,
                        ),
                    )
                    write_json(statefile, state)
                    print(
                        n, min(stamps, default="no clock"), seam["status"], flush=True
                    )
                    if (
                        stamps
                        and min(stamps)[:10] < str(args.start)
                        and crossed_start(info, args.start, img)
                    ):
                        state["stop"] = "crossed-start"
                        break
                    if n >= args.max_pages:
                        state["stop"] = "page-limit"
                        break
                resume = False
                if stable >= 4:
                    state["stop"] = "stationary-bottom"
                    state["stationaryChecks"] = stable
                    break
                # Scrolling the WeChat historical list down means older records.
                cmd(CAP, "native-scroll", w["id"], ".60", ".70", -effective_step)
                time.sleep(args.settle if stable == 0 else [0, 0.7, 1.5, 3.0][stable])
    except (OSError, ValueError, KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
        state.update(stop="interrupted", detail=str(exc) or "interrupted by user")
        print(state["detail"], file=sys.stderr)
    finally:
        state["finishedAt"] = datetime.now().isoformat(timespec="seconds")
        write_json(statefile, state)
    return 0 if state["stop"] in ("crossed-start", "stationary-bottom") else 2


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="operation", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("run", type=Path)
    cap.add_argument("--group", required=True)
    cap.add_argument("--window", type=int)
    cap.add_argument("--start", type=date.fromisoformat, required=True)
    cap.add_argument("--end", type=date.fromisoformat, required=True)
    cap.add_argument("--max-pages", type=int, default=100000)
    cap.add_argument("--step", type=int, default=260)
    cap.add_argument("--settle", type=float, default=0.36)
    assemble = sub.add_parser("assemble")
    assemble.add_argument("run", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    global CAP, OCR
    with tempfile.TemporaryDirectory(prefix="wechat-history-tools-") as tmp:
        native_dir = Path(tmp)
        OCR = native_dir / "transcribe"
        subprocess.run(
            ["/usr/bin/swiftc", "-O", str(HERE / "transcribe.swift"), "-o", str(OCR)],
            check=True,
        )
        if args.operation == "assemble":
            from history_assemble import assemble as run_assembly

            return run_assembly(args.run)
        if (
            args.start > args.end
            or not (0 < args.step <= 700)
            or args.max_pages < 1
            or args.settle < 0
        ):
            p.error("Invalid capture settings")
        CAP = native_dir / "capture"
        subprocess.run(
            ["/usr/bin/swiftc", "-O", str(HERE / "capture.swift"), "-o", str(CAP)],
            check=True,
        )
        return track(args)


if __name__ == "__main__":
    sys.modules["history"] = sys.modules[__name__]
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
