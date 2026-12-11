"""Verify scrolling displacement and reconcile OCR observations of the same row."""

import re

import numpy as np
from PIL import Image


def edges(path):
    with Image.open(path) as page:
        w, h = page.size
        if w < 64 or h < 70:
            raise ValueError(f"Image too small: {path}")
        # Drop the scroll track and moving edge indicators. Retain avatars and text.
        sample = (
            page.crop((6, 0, w - 12, h))
            .convert("L")
            .resize((384, h), Image.Resampling.BILINEAR)
        )
    gray = np.asarray(sample, dtype=np.int16)
    # x-gradients remove flat areas, and tolerate a uniform overlay tint.
    return (w, h), np.abs(np.diff(gray, prepend=gray[:, :1], axis=1)) >= 9


def evidence(old_size, old, new_size, new):
    if old_size != new_size:
        return {"status": "gap", "reason": "different geometry"}
    h = len(new)
    min_overlap = max(80, int(h * 0.15))
    if min_overlap >= h:
        return {"status": "gap", "reason": "short pages"}
    shifts = np.arange(h - min_overlap + 1)
    # Summarize individual rows without discarding their horizontal distribution.
    a = old.reshape(h, 32, 12).sum(axis=2).astype(float)
    b = new.reshape(h, 32, 12).sum(axis=2).astype(float)
    fft_size = 1 << (2 * h - 1).bit_length()
    dots = np.fft.irfft(
        np.sum(
            np.fft.rfft(a, n=fft_size, axis=0)
            * np.conj(np.fft.rfft(b, n=fft_size, axis=0)),
            axis=1,
        ),
        n=fft_size,
    )[shifts]
    anorm = np.cumsum(np.sum(a * a, axis=1)[::-1])[::-1][shifts]
    bnorm = np.cumsum(np.sum(b * b, axis=1))[h - shifts - 1]
    scores = dots / np.maximum(1, np.sqrt(anorm * bnorm))
    best = int(np.argmax(scores))
    rivals = scores[np.abs(shifts - best) > 5]
    runner_up = float(np.max(rivals)) if rivals.size else 0.0
    left, right = old[best:], new[: h - best]
    common = np.logical_and(left, right)
    ink = int(left.sum() + right.sum())
    dice = 2.0 * int(common.sum()) / max(1, ink)
    informative = np.nonzero((common.sum(axis=1) >= 3))[0]
    spread = int(informative[-1] - informative[0]) if len(informative) > 1 else 0
    ok = (
        min(int(left.sum()), int(right.sum())) >= 300
        and len(informative) >= 12
        and spread >= max(40, len(left) * 0.16)
        and scores[best] >= 0.92
        and float(scores[best]) - runner_up >= 0.05
        and dice >= 0.84
    )
    return {
        "status": ("same-view" if best == 0 else "aligned") if ok else "gap",
        "shift_candidate": best,
        "overlap_rows": h - best,
        "score": round(float(scores[best]), 4),
        "rival": round(runner_up, 4),
        "pixel_dice": round(dice, 4),
        "informative_rows": len(informative),
        "informative_spread": spread,
    }


def corroborate(left_info, right_info, result):
    if (
        result["status"] != "gap"
        or result.get("score", 0) < 0.82
        or (result["score"] - result["rival"] < 0.045 or result["pixel_dice"] < 0.52)
    ):
        return

    def observations(info):
        grouped = {}
        for ln in info["lines"]:
            key = re.sub(r"\s+", "", ln["text"])
            if len(key) >= 3 and ln["confidence"] >= 0.3:
                grouped.setdefault(key, []).append(ln)
        return {k: vals[0] for k, vals in grouped.items() if len(vals) == 1}

    left, right = observations(left_info), observations(right_info)
    shift, overlap = result["shift_candidate"], result["overlap_rows"]
    matching = []
    for key in left.keys() & right.keys():
        a, b = left[key], right[key]
        ay, by = a["y"] + a["height"] / 2, b["y"] + b["height"] / 2
        if (
            0 <= by < overlap
            and abs((ay - by) - shift) <= 7
            and abs(a["x"] - b["x"]) < 15
            and abs(a["width"] - b["width"]) < max(15.0, a["width"] * 0.05)
        ):
            matching.append((key, by))
    if len(matching) < 2:
        return
    spread = max(y for _, y in matching) - min(y for _, y in matching)
    score = sum(min(50, len(key)) for key, _ in matching)
    if spread >= max(65.0, overlap * 0.22) and (
        (len(matching) >= 3 and score >= 13)
        or (score >= 25 and result["score"] > 0.90 and spread > 130)
    ):
        result.update(
            status="alignedOCR" if shift else "same-view",
            corroboratingUniqueRows=len(matching),
            corroboratingSpread=round(spread),
            corroboratingChars=score,
        )


def x_disjoint(candidate, lines):
    x0, x1 = candidate["x"], candidate["x"] + candidate["width"]
    for line in lines:
        a, b = line["x"], line["x"] + line["width"]
        if min(b, x1) - max(a, x0) >= 0.25 * min(line["width"], candidate["width"]):
            return False
    return True


def resolved_row(candidates):
    by_page = {}
    for line in candidates:
        by_page.setdefault(line["page"], []).append(line)

    # Prefer a complete observation over fragments clipped at a viewport edge.
    def rank(lines):
        score = sum(
            min(1.0, ln["confidence"] + 0.45) * min(120, len(ln["text"]))
            for ln in lines
        )
        return (
            min(ln["marginRatio"] for ln in lines) >= 1.1,
            score,
            min(6.0, min(ln["marginRatio"] for ln in lines)),
        )

    choices = sorted(by_page.values(), key=rank, reverse=True)
    result = list(choices[0])
    for alternatives in choices[1:]:
        for line in alternatives:
            if x_disjoint(line, result):
                result.append(line)
    return sorted(result, key=lambda ln: ln["x"])
