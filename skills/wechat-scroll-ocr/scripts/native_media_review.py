"""Compare original public images with only previously captured selected-group thumbnail crops."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from report_workflow import json_lines as rows
from scipy.signal import fftconvolve


@lru_cache(maxsize=256)
def thumb(path):
    with Image.open(path) as im:
        pic = ImageOps.exif_transpose(im).convert("L")
        pic.thumbnail((190, 190))
    return np.asarray(pic, dtype="float32")


def ncc(src, tpl):
    hh, ww = tpl.shape
    if src.shape[0] < hh or src.shape[1] < ww or min(hh, ww) < 5:
        return None
    centered = tpl - tpl.mean()
    power = (centered * centered).sum()
    if power < hh * ww * 24:
        return None
    dot = fftconvolve(src, centered[::-1, ::-1], mode="valid")

    def box(a):
        ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return ii[hh:, ww:] - ii[:-hh, ww:] - ii[hh:, :-ww] + ii[:-hh, :-ww]

    var = np.maximum(20, box(src**2) - box(src) ** 2 / tpl.size)
    scores = dot / np.sqrt(var * power)
    i = np.unravel_index(scores.argmax(), scores.shape)
    return float(scores[i]), int(i[1]), int(i[0])


@lru_cache(maxsize=5000)
def similarity(small, big):
    src = thumb(small)
    hh, ww = src.shape
    with Image.open(big) as fh:
        pic = ImageOps.exif_transpose(fh).convert("L")
        pic.thumbnail((720, 720))
    w, h = pic.size
    best = (0, 0)
    scales = set()
    for lo in (ww / w, hh / h, min(ww / w, hh / h), max(ww / w, hh / h)):
        for ratio in (0.98, 0.94, 0.88, 0.82, 0.72, 0.60, 0.52):
            scales.add(round(lo * ratio, 3))
    for scale in sorted(scales):
        sw, sh = round(w * scale), round(h * scale)
        if min(sw, sh) < 14 or max(sw, sh) > 380:
            continue
        scaled = np.asarray(
            pic.resize((sw, sh), Image.Resampling.LANCZOS), dtype="float32"
        )
        areas = []
        ax = max(7, min(42, sw // 3))
        ay = max(7, min(42, sh // 3))
        for x, y in (
            (0.08, 0.09),
            (0.55, 0.10),
            (0.10, 0.55),
            (0.58, 0.55),
            (0.34, 0.36),
        ):
            left = min(sw - ax, round(sw * x))
            top = min(sh - ay, round(sh * y))
            result = ncc(src, scaled[top : top + ay, left : left + ax])
            if result and result[0] > 0.53:
                areas.append((result[0], result[1] - left, result[2] - top))
        for _, x, y in areas:
            consistent = [
                s
                for s, ox, oy in areas
                if abs(x - ox) < max(4, sw * 0.045) and abs(y - oy) < max(4, sh * 0.045)
            ]
            if len(consistent) >= 2:
                score = sum(sorted(consistent, reverse=True)[:3]) / min(
                    3, len(consistent)
                )
                if len(consistent) == 2:
                    score -= 0.055
                best = max(best, (round(score, 5), len(consistent)))
    return best


def validate_alignment(ocr, native):
    common = list(zip(ocr, native))
    if not common or any(
        (a["date"], a["time"]) != (b["date"], b["time"]) for a, b in common
    ):
        raise ValueError(
            "Native and OCR date sequence differs; requires local alignment before media linking."
        )
    return common


def run(root, evidence):
    root = root.absolute()
    evidence = evidence.absolute()
    if root.resolve() != root or evidence.resolve() != evidence or root == evidence:
        raise ValueError("Use two separate original capture directories")
    native_run = json.loads((root / "run.json").read_bytes())
    old_run = json.loads((evidence / "run.json").read_bytes())
    if (
        native_run["origin"] != "wechat-native-copy-v1"
        or old_run["origin"] != "wechat-history-capture-v1"
        or native_run["group"] != old_run["group"]
    ):
        raise ValueError(
            "Expected matching native-copy and selected-group history capture identities"
        )
    registered = {row["image"]: row["sha256"] for row in rows(evidence / "media.jsonl")}
    native = rows(root / "messages.jsonl")[::-1]
    ocr = rows(evidence / "messages.jsonl")[::-1]
    pairs = validate_alignment(ocr, native)
    byid = {n["id"]: (o, n) for o, n in pairs}
    blocks = rows(root / "blocks.jsonl")
    visual = []
    confirmed_pairs = []
    allscore = {}
    coverage = []

    def sample_sha(file, expected):
        if file.resolve() != file or file.parent not in (
            root / "media",
            evidence / "media",
        ):
            raise ValueError("Unexpected source image path")
        if (
            file.parent == evidence / "media"
            and registered.get(str(file.relative_to(evidence))) != expected
        ):
            raise ValueError("Unregistered screenshot source")
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError("Visual source changed")

    for b in blocks:
        ids = [
            k
            for k in b["recordIDs"]
            if k in byid
            and byid[k][1]["text"].startswith("[图片]")
            and byid[k][0]["images"]
        ]
        files = [f for f in b["publicFiles"] if f.get("status") == "public-image"]
        if not ids or not files:
            continue
        scores = []
        for rid in ids:
            src = byid[rid][0]["images"][0]
            sample_sha(evidence / src["path"], src["sha256"])
            choices = []
            for fi, f in enumerate(files):
                sample_sha(root / f["asset"], f["sha256"])
                score, fragments = similarity(evidence / src["path"], root / f["asset"])
                choices.append((score, fragments, fi, f["sha256"]))
            choices.sort(reverse=True)
            best = choices[0]
            runner = max([v[0] for v in choices[1:] if v[3] != best[3]] + [0])
            outcome = dict(
                id=rid,
                batch=b["index"],
                sha256=best[3],
                score=best[0],
                fragments=best[1],
                margin=round(best[0] - runner, 5),
                fileIndex=best[2],
            )
            if (
                best[0] >= 0.77
                and best[1] >= 2
                and (runner == 0 or best[0] - runner >= 0.08)
            ):
                outcome["confirmed"] = True
                confirmed_pairs.append(outcome)
            scores.append(outcome)
        allscore[b["index"]] = scores
        confirmed = [o for o in scores if o.get("confirmed")]
        if len(ids) == len(files) and len(confirmed) == len(files):
            ii = [x["fileIndex"] for x in confirmed]
            coverage.append(
                dict(
                    batch=b["index"],
                    images=len(ii),
                    order=(
                        "forward"
                        if ii == list(range(len(ii)))
                        else (
                            "reverse"
                            if ii == list(range(len(ii) - 1, -1, -1))
                            else "mixed"
                        )
                    ),
                )
            )
    for o, n in pairs:
        if o["images"]:
            for im in o["images"]:
                sample_sha(evidence / im["path"], im["sha256"])
                visual.append(dict(id=n["id"], fingerprint=n["fingerprint"], source=im))
    # Copy only matching message previews from the named, already-validated
    # source run. The public originals and WeChat's own files are never modified.
    for row in visual:
        original = evidence / row["source"]["path"]
        name = "media/ocr-" + row["source"]["sha256"] + ".png"
        target = root / name
        if target.is_symlink():
            raise ValueError("Unsafe preview destination")
        if target.exists():
            sample_sha(target, row["source"]["sha256"])
        if not target.exists() or original.samefile(target):
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                dest = Path(temp) / "preview.png"
                attempt = subprocess.run(
                    ["/bin/cp", "-c", str(original), str(dest)], capture_output=True
                )
                if attempt.returncode:
                    import shutil

                    shutil.copyfile(original, dest)
                if (
                    hashlib.sha256(dest.read_bytes()).hexdigest()
                    != row["source"]["sha256"]
                ):
                    raise ValueError("Copy verification failed")
                dest.replace(target)
        if target.stat().st_nlink != 1:
            raise ValueError("Preview is not independently managed")

        row["previewPath"] = name
    for entry in confirmed_pairs:
        entry["fingerprint"] = byid[entry["id"]][1]["fingerprint"]
        entry["previewSha256"] = byid[entry["id"]][0]["images"][0]["sha256"]
    repeats = defaultdict(set)
    for entry in confirmed_pairs:
        repeats[(entry["id"], entry["sha256"])].add(entry["batch"])
    # Exact same native message and file actually reread in a distinct operation.
    repeated = sum(len(batches) > 1 for batches in repeats.values())
    usable = [r for r in coverage if r["images"] >= 2]
    forward = (
        len(usable) >= 4
        and all(r["order"] == "forward" for r in usable)
        and repeated >= 1
    )
    out = dict(
        covered=len(pairs),
        forwardOrderVerified=forward,
        repeatConfirmed=repeated,
        nativeRun=json.loads((root / "run.json").read_text())["runId"],
        ocrRun=json.loads((evidence / "run.json").read_text())["runId"],
        confirmed=confirmed_pairs,
        perBlock=coverage,
        allCandidates=allscore,
        visibleMedia=visual,
    )
    dest = root / "media-match-review.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(out, ensure_ascii=False))
    temp.replace(dest)
    print(
        "covered",
        len(pairs),
        "pixel matches",
        len(confirmed_pairs),
        "OCR-visible media",
        len(visual),
        "ordering",
        coverage,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("ocr", type=Path)
    a = p.parse_args()
    from native_assemble import run_lock

    with run_lock(a.native), run_lock(a.ocr):
        run(a.native, a.ocr)
