#!/usr/bin/env python3
"""Export bounded native WeChat selections through its frontmost history window."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import date, datetime
from pathlib import Path

import history
import numpy as np
import report_workflow as wf
from native_assemble import join_length, parse, verify_independent_overlap
from PIL import Image

HERE = Path(__file__).resolve().parent


class WeakSeam(ValueError):
    """The clipboard contains a valid selection, but its starting overlap is weak."""


class FullBatch(WeakSeam):
    """A capped selection needs a shorter scroll even when both endpoints look right."""


def command(*args):
    p = subprocess.run(
        [str(a) for a in args], text=True, capture_output=True, timeout=45
    )
    if p.returncode:
        raise ValueError(p.stderr.strip() or p.stdout.strip() or f"{args[0]} failed")
    return p.stdout


def selection_rows(path):
    return parse(
        path.read_bytes().decode("utf-8"), wf.json_file(path.with_suffix(".json"))
    )


def clock(row):
    return row["date"] + " " + row["time"]


def append(path, obj):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def green_checkbox(path, window, row):
    with Image.open(path) as img:
        sx, sy = img.width / window["width"], img.height / window["height"]
        patch = np.asarray(
            img.convert("RGB").crop(
                tuple(
                    map(
                        round,
                        (23 * sx, (row["y"] - 1) * sy, 37 * sx, (row["y"] + 13) * sy),
                    )
                )
            ),
            dtype=int,
        )
    red, green, blue = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    return ((green > 1.25 * red) & (green > 1.08 * blue)).sum() > 10


def parse_view(lines, group, width, height):
    if not any(
        ln["y"] < 40 and history.correct_title(ln["text"], group) for ln in lines
    ) or not any(
        40 < ln["y"] < 90
        and re.fullmatch(
            r"(?:[^\w\u4e00-\u9fff]{0,3}|[qao])搜索", history.norm(ln["text"])
        )
        for ln in lines
    ):
        raise ValueError("目标群名或空白搜索栏没有核实")
    tabs = "".join(ln["text"] for ln in lines if 90 < ln["y"] < 131)
    if "日期" not in tabs or "群成员" not in tabs:
        raise ValueError("当前画面不是未筛选的聊天记录窗口")
    rows = []
    for ln in lines:
        stamp = history.timestamp(ln, width)
        if stamp and 138 < ln["y"] < height - 2:
            rows.append(
                dict(
                    dt=stamp[0].strftime("%Y-%m-%d %H:%M"), y=ln["y"] + ln["height"] / 2
                )
            )
    toolbar = [
        ln
        for ln in lines
        if ln["y"] > height - 104 and ln["text"].strip() in ("复制", "拷贝")
    ]
    if any(a["dt"] < b["dt"] for a, b in zip(rows, rows[1:])):
        raise ValueError("当前截图中的日期顺序不连续")
    return rows, toolbar


class Capture:
    def __init__(self, root, group, window, tools):
        self.root, self.group, self.window, self.tools = root, group, window, tools
        self.attempt = None

    def active(self):
        return history.history_window(self.group, self.window)

    def point(self, action, window, x, y):
        command(
            self.tools / "capture",
            "point",
            window["id"],
            action,
            x / window["width"],
            y / window["height"],
        )

    def lines(self, path, window):
        page = json.loads(command(self.tools / "transcribe", "--page", path))
        sx, sy = page["width"] / window["width"], page["height"] / window["height"]
        return [
            dict(
                ln,
                x=ln["x"] / sx,
                y=ln["y"] / sy,
                width=ln["width"] / sx,
                height=ln["height"] / sy,
            )
            for ln in page["lines"]
        ]

    def screen(self, label, window, menu=False):
        path = self.attempt / (label + ".png")
        if path.exists():
            path = self.attempt / (label + "-" + str(time.time_ns()) + ".png")
        if menu:
            command(self.tools / "capture", "menu-shot", window["id"], path)
        else:
            command(
                self.tools / "capture",
                "shot",
                window["id"],
                path,
                "--mode",
                "native",
                "--rect",
                "0,0,1,1",
            )
        append(
            self.root / "ui-images.jsonl",
            dict(
                image=path.relative_to(self.root).as_posix(), sha256=wf.hash_file(path)
            ),
        )
        return path, self.lines(path, window)

    def frame(self, label):
        for trial in range(3):
            window = self.active()
            path, lines = self.screen(label, window)
            try:
                rows, bar = parse_view(
                    lines, self.group, window["width"], window["height"]
                )
                return window, path, rows, bar
            except ValueError:
                if trial == 2:
                    raise
                # Scroll animation can blend the old and new date columns.
                time.sleep(0.35 * (trial + 1))

    def scroll(self, delta):
        w = self.active()
        command(self.tools / "capture", "native-scroll", w["id"], ".61", ".60", delta)
        time.sleep(0.32)

    def enter_selection(self, w, anchor):
        def surfaces():
            return json.loads(command(self.tools / "capture", "surfaces"))

        prior = {win["id"] for win in surfaces()}
        self.point("right", w, 88, min(w["height"] - 4, anchor["y"] + 25))
        for _ in range(6):
            time.sleep(0.08)
            appeared = [m for m in surfaces() if m["id"] not in prior]
            if appeared:
                break
        if not appeared:
            return False
        menus = [
            m
            for m in appeared
            if m["frontmost"] and 120 < m["width"] < 340 and m["height"] > 85
        ]
        if len(menus) != 1:
            raise ValueError("没有出现唯一属于微信的消息菜单")
        menu = menus[0]
        _, lines = self.screen("context", menu, True)
        labels = [ln for ln in lines if history.norm(ln["text"]) == "多选"]
        if len(labels) != 1:
            command(self.tools / "capture", "dismiss-menu", menu["id"])
            return False
        label = labels[0]
        self.point(
            "click",
            menu,
            label["x"] + label["width"] / 2,
            label["y"] + label["height"] / 2,
        )
        time.sleep(0.16)
        return True

    def choose(self, index, last, step):
        self.attempt = self.root / "ui" / f"{index:06d}-{time.time_ns()}"
        self.attempt.mkdir()
        w, _, rows, bar = self.frame("before")
        if bar:
            raise ValueError("请退出之前的多选状态后重试")
        if not last:
            usable = [r for r in rows if r["y"] < w["height"] - 50]
        else:
            bound = clock(last[-1])
            # Reposition a few messages towards the last accepted batch after a restart.
            for attempt in range(21):
                usable = [
                    r for r in rows if r["y"] < w["height"] - 50 and r["dt"] >= bound
                ]
                if (
                    len(usable) >= 3
                    or usable
                    and (attempt or all(r["dt"] >= bound for r in rows))
                ):
                    break
                self.scroll(330 if usable else 480 if rows else 600)
                w, _, rows, bar = self.frame("before")
                if bar:
                    raise ValueError("微信已进入其他选择状态")
        if not usable:
            raise ValueError(
                "找不到可验证的起点；请将历史窗口定位到上一批最后一条附近再继续"
            )
        for anchor in usable:
            if self.enter_selection(w, anchor):
                break
        else:
            raise ValueError("时间行附近的消息菜单中没有「多选」")
        for step_no, adjust in enumerate((0, -300, -400, 950, 470)):
            if adjust:
                self.scroll(adjust)
            w, image, starts, bar = self.frame(
                "anchor" if not adjust else "check" + str(step_no)
            )
            if len(bar) != 1:
                raise ValueError("多选起点的复制工具栏未能核实")
            selected = [
                r
                for r in starts
                if r["dt"] == anchor["dt"] and green_checkbox(image, w, r)
            ]
            if len(selected) == 1:
                break
            if len(selected) > 1:
                raise ValueError("同一时间存在多个勾选标志")
        else:
            raise ValueError("选择标志与可见起点不符")
        self.scroll(-step)
        for extend in range(26):
            if extend:
                self.scroll(-550)
            w, _, ends, bar = self.frame(
                "end" if not extend else "extend" + str(extend)
            )
            if len(bar) != 1:
                raise ValueError("末端的复制工具栏未能核实")
            limit = min(bar[0]["y"] - 36, w["height"] - 70)
            visible = [r for r in ends if r["y"] < limit]
            if visible:
                break
        else:
            raise ValueError("末端没有完整的消息时间")
        end = visible[-1]
        stable = False
        if last and end["dt"] >= clock(last[-1]):

            def signature(seq):
                return [(r["dt"], round(r["y"] / 2)) for r in seq]

            signatures = [signature(ends)]
            for wait in (0.7, 1.3):
                self.scroll(-min(step, 650))
                time.sleep(wait)
                w, _, more, bar = self.frame("end")
                if len(bar) != 1:
                    raise ValueError("定位末端时复制工具栏发生变化")
                signatures.append(signature(more))
                visible = [r for r in more if r["y"] < bar[0]["y"] - 36]
                if not visible:
                    raise ValueError("末端消息没有可认证的时间行")
                end = visible[-1]
            stable = all(s == signatures[0] for s in signatures[1:])
            if stable and more and end != more[-1]:
                raise ValueError(
                    "末条可见时间被工具栏遮挡；请增大聊天记录窗口后继续核对"
                )
        self.point("shift-click", w, 30, end["y"] + 6)
        time.sleep(0.14)
        cap = self.tools / "capture"
        version = int(command(cap, "clipboard-version"))
        label = bar[0]
        self.point("click", w, label["x"] + label["width"] / 2, label["y"] - 13)
        for _ in range(12):
            time.sleep(0.18)
            if int(command(cap, "clipboard-version")) > version:
                break
        else:
            raise ValueError("复制操作没有更新系统剪贴板")
        return anchor["dt"], end["dt"], version, stable


def finish_pending(root):
    statefile = wf.child_file(root, "pending.json")
    if not statefile.exists():
        return
    item = wf.json_file(statefile)
    if not re.fullmatch(r"copy-[a-zA-Z0-9_\-]+", item["stage"]):
        raise ValueError("Invalid batch staging location")
    stage = wf.child_file(root, item["stage"])
    receipt = item["receipt"]
    index = receipt["index"]
    if not isinstance(index, int) or index < 1:
        raise ValueError("Invalid pending batch index")
    stems = {f"selections/{index:06d}.{ext}" for ext in ("txt", "json")}
    if not stems <= set(item["files"]):
        raise ValueError("Incomplete pending selection")
    for name, sha in item["files"].items():
        if name not in stems and not re.fullmatch(
            r"media/[a-f0-9]{64}\.(?:png|jpg|webp)", name
        ):
            raise ValueError("Unexpected file in pending batch")
        src = wf.child_file(stage, name)
        dst = wf.child_file(root, name)
        if src.exists() and wf.hash_file(src) != sha:
            raise ValueError("Pending batch hash mismatch")
        if not dst.exists():
            os.link(src, dst)
        if wf.hash_file(dst) != sha:
            raise ValueError("A committed selection file differs from pending data")
    records = history.load_rows(root / "receipts.jsonl")
    if len(records) == index - 1:
        append(root / "receipts.jsonl", receipt)
    elif len(records) != index or records[-1] != receipt:
        raise ValueError("Pending batch conflicts with earlier receipts")
    # Staging contains only links to validated files from this one published batch.
    for name in item["files"]:
        wf.child_file(stage, name).unlink(missing_ok=True)
    for name in ("media", "selections"):
        path = wf.child_file(stage, name)
        if path.is_dir():
            path.rmdir()
    if stage.is_dir():
        stage.rmdir()
    statefile.unlink()


def obtain(
    root, tools, group, index, last, previous_receipt, times, *, accept_capped=False
):
    start, end, version, stable = times
    stage = Path(tempfile.mkdtemp(prefix="copy-", dir=root))
    try:
        prefix = stage / "selections" / f"{index:06d}"
        command(
            tools / "bulk_snapshot",
            prefix,
            "auto",
            group,
            last[-1]["date"] if last else start[:10],
            "--after",
            version,
        )
        text = prefix.with_suffix(".txt")
        meta = wf.json_file(prefix.with_suffix(".json"))
        new = selection_rows(text)
        if len(new) == 100 and not accept_capped:
            raise FullBatch("批次已达到微信的 100 条上限，须缩小选择范围")
        if (
            not new
            or meta["group"] != group
            or len(new) != meta["selectedCount"]
            or wf.hash_file(text) != meta["sha256"]
        ):
            raise ValueError("剪贴板批次与选中数、端点时间或原始哈希不符")
        shared = join_length(last, new, allow_single=stable) if last else 0
        if shared is None or (
            last and shared < 2 and not (stable and shared == len(new))
        ):
            raise WeakSeam("相邻批次没有足够的连续相同消息；保留原来的接缝以便恢复")
        actual_start, actual_end = clock(new[0]), clock(new[-1])
        if not last and actual_start != start:
            raise ValueError("首批第一条时间必须与屏幕完全一致")
        if last and shared == len(new):
            previous_meta = wf.json_file(
                wf.child_file(root, f"selections/{index-1:06d}.json")
            )
            if (
                not stable
                or end != actual_end
                or previous_receipt.get("bottomVisible") != actual_end
                or meta["changeCount"] <= previous_meta["changeCount"]
            ):
                raise WeakSeam("此批全部重复；尚未在实屏上独立确认列表底端")
            for file in meta.get("publicFiles", []):
                if file.get("status") != "public-image":
                    continue
                name = file["asset"]
                if not re.fullmatch(r"media/[a-f0-9]{64}\.(?:png|jpg|webp)", name):
                    raise ValueError("Unrecognized image in terminal copy")
                existing = wf.child_file(root, name)
                if not existing.is_file() or wf.hash_file(existing) != file["sha256"]:
                    stage.rename(root / ("terminal-review-" + uuid.uuid4().hex))
                    raise ValueError(
                        "探底批次出现此前未取得的媒体；已保留该次复制供核对"
                    )
            terminal = dict(
                kind="stationary-native-terminal",
                group=group,
                previousIndex=index - 1,
                previousSha256=previous_meta["sha256"],
                stationaryChecks=2,
                bottomVisible=end,
                lastRecordSha256=new[-1]["fingerprint"],
                copy=meta,
                text=text.read_bytes().decode("utf-8"),
            )
            wf.atomic_json(root / "native-terminal-check.json", terminal)
            return new, terminal
        if last and (
            actual_start != start
            or previous_receipt.get("endVerification") == "next-native-overlap"
        ):
            previous_meta = wf.json_file(
                wf.child_file(root, f"selections/{index-1:06d}.json")
            )
            try:
                verify_independent_overlap(previous_meta, meta, last, new, shared)
            except ValueError as err:
                raise WeakSeam("重影端点缺少两次独立复制的三条不同完整消息") from err
        if last and stable and shared == 1:
            meta["singleOverlapVerified"] = True
            wf.atomic_json(prefix.with_suffix(".json"), meta)
        files = {
            p.relative_to(stage).as_posix(): wf.hash_file(p)
            for p in stage.rglob("*")
            if p.is_file()
        }
        needs_successor = actual_end != end or len(new) == 100
        receipt = dict(
            index=index,
            count=len(new),
            overlap=shared,
            first=actual_start,
            last=actual_end,
            topVisible=start if start == actual_start else None,
            bottomVisible=None if needs_successor else end,
        )
        if actual_start != start:
            receipt.update(
                startVerification="previous-native-overlap",
                startRecordSha256=new[0]["fingerprint"],
            )
        if needs_successor:
            receipt.update(
                endVerification="next-native-overlap",
                endRecordSha256=new[-1]["fingerprint"],
            )
        if stable:
            receipt["stationaryChecks"] = 2
        wf.atomic_json(
            root / "pending.json",
            dict(stage=stage.name, receipt=receipt, files=files),
            create=True,
        )
        finish_pending(root)
        return new, receipt
    finally:
        if stage.exists() and not (root / "pending.json").exists():
            shutil.rmtree(stage)


def capture(args, tools):
    root = args.run.absolute()
    if root.resolve() != root or (
        root.exists() and any(root.iterdir()) and not (root / "run.json").is_file()
    ):
        raise ValueError("使用新的目录或本技能此前建立的同一次原生采集")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with wf.capture_lock(root):
        statefile = wf.child_file(root, "run.json")
        expected = dict(
            group=args.group,
            start=str(args.start),
            end=str(args.end),
            origin=wf.NATIVE,
            records="messages.jsonl",
        )
        state = (
            wf.json_file(statefile)
            if statefile.exists()
            else dict(expected, runId=uuid.uuid4().hex)
        )
        if any(state.get(k) != v for k, v in expected.items()):
            raise ValueError("目标群、日期或原生采集类型不一致")
        if (root / "image-cleanup.json").exists():
            raise ValueError("此运行已完成图片清理，请使用新目录")
        for name in ("selections", "media", "ui"):
            wf.child_file(root, name).mkdir(mode=0o700, exist_ok=True)
        history.CAP = tools / "capture"
        history.OCR = tools / "transcribe"
        window = history.history_window(args.group, args.window)
        ui = Capture(root, args.group, window["id"], tools)
        finish_pending(root)
        receipts = history.load_rows(wf.child_file(root, "receipts.jsonl"))
        index = len(receipts) + 1
        previous_receipt = receipts[-1] if receipts else {}
        last = (
            selection_rows(root / "selections" / f"{index-1:06d}.txt")
            if receipts
            else []
        )
        state.update(stop="running", historyWindowID=window["id"])
        state.pop("detail", None)
        wf.atomic_json(statefile, state)
        try:
            if not last:
                with tempfile.TemporaryDirectory(dir=root) as temp:
                    state["upperVerification"] = history.seek_recent(
                        window, args.group, args.end, Path(temp)
                    )
                wf.atomic_json(statefile, state)
            for _ in range(args.max_batches):
                if last:
                    ui.scroll(290)
                step = args.step
                for trial in range(3):
                    times = ui.choose(index, last, step)
                    try:
                        new, receipt = obtain(
                            root,
                            tools,
                            args.group,
                            index,
                            last,
                            previous_receipt,
                            times,
                            accept_capped=trial == 2,
                        )
                        break
                    except WeakSeam as err:
                        if trial == 2:
                            raise
                        ui.scroll(step)
                        ui.scroll(350 * (trial + 1))
                        if isinstance(err, FullBatch):
                            step = max(200, step // 2)
                if receipt.get("kind") == "stationary-native-terminal":
                    state.update(
                        stop="stationary-bottom",
                        stationaryChecks=2,
                        batches=index - 1,
                        pendingLowerEdge=False,
                    )
                    break
                index += 1
                shared = receipt["overlap"]
                previous_receipt = receipt
                pending = receipt["bottomVisible"] is None
                state.update(
                    batches=index - 1,
                    earliest=clock(new[-1]),
                    latest=state.get("latest") or clock(new[0]),
                    pendingLowerEdge=pending,
                )
                print(
                    f"{index-1}: {clock(new[0])} → {clock(new[-1])} ({len(new)}, overlap {shared})",
                    flush=True,
                )
                if not pending and clock(new[-1])[:10] < str(args.start):
                    state["stop"] = "crossed-start"
                    break
                last = new
                wf.atomic_json(statefile, state)
            else:
                state["stop"] = "batch-limit"
        except (
            OSError,
            ValueError,
            KeyboardInterrupt,
            subprocess.TimeoutExpired,
        ) as err:
            state.update(stop="interrupted", detail=str(err) or "Interrupted")
            print(state["detail"], file=sys.stderr)
        finally:
            state["finishedAt"] = datetime.now().isoformat(timespec="seconds")
            wf.atomic_json(statefile, state)
    return 0 if state["stop"] in ("crossed-start", "stationary-bottom") else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--window", type=int)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--step", type=int, default=3500)
    parser.add_argument("--max-batches", type=int, default=10000)
    args = parser.parse_args()
    if args.start > args.end or not 0 < args.step <= 4000 or args.max_batches < 1:
        parser.error("Invalid date range, step or batch bound")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="wechat-selection-tools-") as tmp:
        directory = Path(tmp)
        for name in ("capture", "transcribe", "bulk_snapshot"):
            subprocess.run(
                [
                    "/usr/bin/swiftc",
                    "-O",
                    str(HERE / (name + ".swift")),
                    "-o",
                    str(directory / name),
                ],
                check=True,
            )
        return capture(args, directory)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
