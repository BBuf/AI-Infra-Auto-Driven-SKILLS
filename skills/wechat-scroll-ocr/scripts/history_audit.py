"""Independently locate native right-aligned timestamp ink and retry missed rows."""

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from history import OCR, timestamp
from PIL import Image, ImageOps


def tooltip(line, width):
    return (
        line["x"] > width * 0.765
        and line["x"] + line["width"] > width * 0.90
        and "".join(line["text"].split()) == "定位到聊天位置"
    )


def bands_for(im, sc):
    w, h = im.size
    x0 = round(w - 165 * sc)
    x1 = round(w - 17 * sc)
    a = np.asarray(im.crop((x0, 0, x1, h)).convert("RGB")).astype(np.int16)
    bg = int(np.median(a[:, 0:3, 0]))
    # Native grey date text has a slight blue component and its solid strokes
    # have the same sRGB shade for every timestamp in one display/theme.
    # Calibrate on light and dim native preview surfaces.
    if not 94 <= bg <= 255:
        return []
    red = round(bg * (74 / 117))
    blue = round(bg * (77 / 117))
    grey = (
        (abs(a[:, :, 0] - red) <= max(2, round(bg * 0.012)))
        & (abs(a[:, :, 1] - red) <= max(2, round(bg * 0.012)))
        & (abs(a[:, :, 2] - blue) <= max(3, round(bg * 0.015)))
    )
    ys = np.where(grey.sum(axis=1) >= 3 * sc)[0]
    output = []
    for run in np.split(ys, np.where(np.diff(ys) > max(2, round(2 * sc)))[0] + 1):
        if len(run) < 4 * sc:
            continue
        top = int(run.min())
        bot = int(run.max() + 1)
        if top < 7 * sc or bot > h - 7 * sc or not 7 * sc <= bot - top <= 19 * sc:
            continue
        xs = np.where(grey[top:bot].sum(axis=0) > 0)[0]
        if not len(xs):
            continue
        left, right = x0 + xs[0], x0 + xs[-1] + 1
        if not (70 * sc < right - left < 162 * sc and 20 * sc <= w - right <= 36 * sc):
            continue
        if grey[top:bot].sum() < 55 * sc * sc:
            continue
        output.append((int(left), int(top), int(right), int(bot)))
    return output


def read_box(image, rect):
    crop = image.crop(rect).convert("L")
    # Content in the native snip's preview may be dim; normalize the local ink.
    view = ImageOps.autocontrast(crop, cutoff=0)
    view = view.resize((view.width * 2, view.height * 2), Image.Resampling.LANCZOS)
    with tempfile.TemporaryDirectory(prefix="wx-ocr-audit-") as d:
        f = Path(d) / "roi.png"
        view.save(f)
        p = subprocess.run(
            [str(OCR), "--lines", str(f)], text=True, capture_output=True, timeout=15
        )
        if p.returncode:
            raise ValueError(p.stderr.strip())
        import json

        return json.loads(p.stdout)


def augment(image, info, page):
    scale = info["scale"]
    w, h = image.size
    stamps = [line for line in info["lines"] if timestamp(line, w)]
    candidates = bands_for(image, scale)
    recovered = []
    unresolved = []
    for line, t, r, b in candidates:
        cy = (t + b) / 2
        if any(abs(sl["y"] + sl["height"] / 2 - cy) < 9 * scale for sl in stamps):
            continue
        rect = (
            max(0, round(line - 9 * scale)),
            max(0, round(t - 3 * scale)),
            min(w, round(r + 9 * scale)),
            min(h, round(b + 3 * scale)),
        )
        text = " ".join(read_box(image, rect))
        line = {
            "text": text,
            "x": line,
            "y": t,
            "width": r - line,
            "height": b - t,
            "confidence": 0.55,
            "cropRecovered": True,
        }
        if timestamp(line, w):
            recovered.append(line)
            stamps.append(line)
        elif re.search(r"\d{2,4}[^\n]{0,7}[月年/.\-]|\d{1,2}[:：]\d\d", text):
            unresolved.append(
                {
                    "kind": "unresolved-time-candidate",
                    "page": page,
                    "y": t,
                    "text": text,
                    "rect": rect,
                }
            )
    return recovered, unresolved
