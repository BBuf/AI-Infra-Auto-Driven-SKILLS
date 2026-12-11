"""Recover unambiguous media previews at native copy block boundaries from registered screenshots."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from history import correct_title, timestamp
from history_audit import bands_for
from PIL import Image
from report_workflow import json_lines as rows


def sha(data):
    return hashlib.sha256(data).hexdigest()


def recover(root, ocr, minimum, maximum):
    os.umask(0o077)
    if (
        root.resolve() != root
        or json.loads((root / "run.json").read_bytes()).get("origin")
        != "wechat-native-copy-v1"
    ):
        raise ValueError("Expected an original native-copy run")
    chunks = rows(root / "blocks.jsonl")
    records = rows(root / "messages.jsonl")
    byid = {r["id"]: r for r in records}
    by_stamp = defaultdict(list)
    for r in records:
        by_stamp[r["date"] + " " + r["time"]].append(r)
    ids_for = {b["index"]: set(b["recordIDs"]) for b in chunks}
    group = json.loads((root / "run.json").read_text())["group"]
    managed = {x["image"]: x["sha256"] for x in rows(root / "ui-images.jsonl")}
    out = root / "ui-previews.jsonl"
    found = {x["id"]: x for x in rows(out)} if out.exists() else {}
    cache = root / "ui-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    used_screens = 0
    possible_hits = 0
    for name, expected in managed.items():
        m = re.fullmatch(r"ui/(\d{6})-\d+/(anchor|end)\.png", name)
        if not m:
            continue
        bid = int(m[1])
        if not minimum <= bid <= maximum or bid not in ids_for:
            continue
        # Only inspect the latest registered sources for completed selections.
        records_in = ids_for[bid]
        if not any(
            byid.get(k, {})
            .get("text", "")
            .startswith(("[动画表情]", "[图片]", "[视频]"))
            and not any(
                im.get("attribution") != "selection-only" for im in byid[k]["images"]
            )
            for k in records_in
            if k in byid
        ):
            continue
        file = root / name
        if file.resolve() != file.absolute() or sha(file.read_bytes()) != expected:
            raise ValueError("Unexpected source screenshot")
        store = cache / (expected + ".json")
        if store.exists():
            info = json.loads(store.read_text())
        else:
            runtime = subprocess.run(
                [str(ocr), "--page", str(file)],
                text=True,
                capture_output=True,
                timeout=20,
                check=True,
            )
            info = json.loads(runtime.stdout)
            store.write_text(json.dumps(info, ensure_ascii=False))
        w, h = info["width"], info["height"]
        sc = w / 560
        lines = info["lines"]
        if abs(w / h - 560 / 720) > 0.025:
            continue
        if any("已复制" in line["text"] or "已拷贝" in line["text"] for line in lines):
            continue
        if not any(
            line["y"] < 38 * sc and correct_title(line["text"], group) for line in lines
        ):
            continue
        if not any(
            40 * sc < line["y"] < 90 * sc and "搜索" in line["text"] for line in lines
        ):
            continue
        upper = 140 * sc
        lower = h - 151 * sc
        clocks = []
        for line in lines:
            mark = timestamp(line, w)
            if mark and upper < line["y"] < lower - 16 * sc:
                clocks.append((line, mark[0].strftime("%Y-%m-%d %H:%M")))
        clocks.sort(key=lambda v: v[0]["y"])
        if len(clocks) < 2 or any(a[1] < b[1] for a, b in zip(clocks, clocks[1:])):
            continue
        used_screens += 1
        with Image.open(file) as src:
            # A screenshot taken during a WeChat animation can superimpose old
            # and new rows. Discard it when the independently detected date ink
            # does not register with the recognized timestamp positions.
            grey = [
                (top + bottom) / 2
                for _, top, _, bottom in bands_for(src, sc)
                if upper < top < lower - 16 * sc
            ]
            centers = [ln["y"] + ln["height"] / 2 for ln, _ in clocks]
            if any(all(abs(pos - y) > 6 * sc for y in centers) for pos in grey):
                continue
            for (line, t), (next_line, t2) in zip(clocks, clocks[1:]):
                centers_pair = [ln["y"] + ln["height"] / 2 for ln in (line, next_line)]
                if any(
                    all(abs(pos - y) > 6 * sc for pos in grey) for y in centers_pair
                ):
                    continue
                # Never infer one sender from a nickname or minute shared by multiple rows.
                matches = by_stamp[t]
                if len(matches) != 1:
                    continue
                row = matches[0]
                rid = row["id"]
                if (
                    rid not in records_in
                    or rid in found
                    or not row["text"].startswith(("[动画表情]", "[图片]", "[视频]"))
                ):
                    continue
                if any(
                    im.get("attribution") != "selection-only" for im in row["images"]
                ):
                    continue
                # The next visible timestamp must be that of the actual next physical message.
                next_id = f"M{int(rid[1:])+1:07d}"
                following = byid.get(next_id)
                if not following or following["date"] + " " + following["time"] != t2:
                    continue
                possible_hits += 1
                x0 = int(109 * sc)
                x1 = round(w - 18 * sc)
                y0 = round(line["y"] + line["height"] + 1 * sc)
                y1 = round(next_line["y"] - 6 * sc)
                if y1 - y0 < 30 * sc:
                    continue
                view = src.crop((x0, y0, x1, y1)).convert("RGB")
                arr = np.asarray(view).astype("int16")
                bg = np.median(arr[:, -4:, :].reshape(-1, 3), axis=0)
                active = np.max(np.abs(arr - bg), axis=2) > 24
                # Ignore a right-hand hover cue or scrollbar without modifying the original region.
                active[:, round(active.shape[1] * 0.84) :] = False
                yy, xx = np.nonzero(active)
                if (
                    not len(xx)
                    or xx.ptp() < 25 * sc
                    or yy.ptp() < 25 * sc
                    or len(xx) < 230 * sc * sc
                ):
                    continue
                ax = max(0, int(xx.min() - 2 * sc))
                bx = min(view.width, int(xx.max() + 2 * sc + 1))
                ay = max(0, int(yy.min() - 2 * sc))
                by = min(view.height, int(yy.max() + 2 * sc + 1))
                tile = view.crop((ax, ay, bx, by))
                if 90 < bg.mean() < 160:
                    tile = tile.point(
                        [
                            min(255, round(v * 248 / float(bg.mean())))
                            for v in range(256)
                        ]
                        * 3
                    )
                import io

                buffer = io.BytesIO()
                tile.save(buffer, format="PNG", compress_level=4)
                data = buffer.getvalue()
                checksum = sha(data)
                dest = "media/ui-" + checksum + ".png"
                path = root / dest
                if path.exists():
                    if (
                        path.resolve() != path.absolute()
                        or sha(path.read_bytes()) != checksum
                    ):
                        raise ValueError("Unowned preview would be overwritten")
                else:
                    with path.open("xb") as f:
                        f.write(data)
                found[rid] = {
                    "id": rid,
                    "fingerprint": row["fingerprint"],
                    "sha256": checksum,
                    "path": dest,
                    "width": tile.width,
                    "height": tile.height,
                    "source": name,
                    "sourceSha256": expected,
                    "sourceRect": [x0 + ax, y0 + ay, bx - ax, by - ay],
                    "dateTime": t,
                    "nextID": next_id,
                    "nextDateTime": t2,
                }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in sorted(found.values(), key=lambda r: r["id"])
        )
    )
    tmp.replace(out)
    print(
        "registered previews",
        len(found),
        "eligible unique rows",
        possible_hits,
        "checked screens",
        used_screens,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("ocr", type=Path, nargs="?")
    p.add_argument("--minimum", type=int, default=1)
    p.add_argument("--maximum", type=int, default=100000)
    a = p.parse_args()
    from native_assemble import run_lock

    with run_lock(a.root):
        if a.ocr:
            recover(a.root.absolute(), a.ocr.absolute(), a.minimum, a.maximum)
        else:
            with tempfile.TemporaryDirectory(prefix="wechat-preview-tools-") as tmp:
                binary = Path(tmp) / "transcribe"
                subprocess.run(
                    [
                        "/usr/bin/swiftc",
                        "-O",
                        str(Path(__file__).with_name("transcribe.swift")),
                        "-o",
                        str(binary),
                    ],
                    check=True,
                )
                recover(a.root.absolute(), binary, a.minimum, a.maximum)
