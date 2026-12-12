"""Check the files and the post text before publishing, so nothing wrong goes out.

Run it on the exact files you are about to upload and the exact text you are about to paste. It checks the
things the sites accept without a word, or that already went wrong once:

  the export has a video stream (apart from any cover art), an audio stream and a positive duration
  the upload copy is byte-identical to the render you mean to publish (a stale Desktop copy, or the
      previous video still selected in the file dialog, was uploaded once)
  the B站 cover is 1440×1080 (4:3)
  B站 title ≤ 80 characters (the input silently keeps the old value when the text is longer)
  小红书 title ≤ 20 (ASCII counts half)
  B站 简介 ≤ 2000 and 小红书 body ≤ 1000 characters
  B站 简介 carries the AI-voice line (配音为 AI 语音合成)
  no 「#」 right before a digit in the 小红书 body (it opens the topic popup)
  no PR status (OPEN / merged / 已合并 ...) in any text
  with --model: both titles, the 简介 and the 小红书 body name the model the PR involves (titles and
      descriptions that carry the model's name get more views)
  an SGLang video's B站 简介 carries a source link and a cookbook / docs link, and the 小红书 body names
      both (源码, Cookbook / 文档), the same ones as the video's last frame

It prints the video's duration and both text lengths: compare them with what the sites show after submit
(references/publishing.md §Checks).

    $SEV_PY -I $SEV_SKILL/scripts/publish_check.py --video ~/Desktop/小红书上传/NN_slug.mp4 \\
        --render $P/renders/video.mp4 --cover ~/Desktop/小红书上传/NN_slug_封面_B站.png \\
        --bili-title "..." --xhs-title "..." --bili-desc desc.txt --xhs-body body.txt --model "GLM-5.3"
"""

import argparse
import filecmp
import json
import math
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

STATUS = re.compile(
    r"\b(OPEN|MERGED|DRAFT)\b|已合并|未合并|待合并|已合入|还没合|review 中|待 review"
)
HASH_DIGIT = re.compile(r"#\s*\d")
AI_VOICE = re.compile(r"AI\s*语音合成|AI\s*配音|配音是\s*AI\s*合成的")
SOURCE_LINK = re.compile(r"github\.com/sgl-project/[\w.-]+/(blob|tree)/\S+")
DOCS_LINK = re.compile(r"cookbook\.sglang\.io|docs\.sglang\.io/\S+")


def xhs_len(s):
    """小红书 title length: ASCII counts half."""
    return sum(0.5 if ord(c) < 128 else 1 for c in s)


def text_problems(text, *, xhs):
    out = []
    m = STATUS.search(text)
    if m:
        out.append(f"PR status in the text: {m.group(0)!r}")
    if xhs:
        m = HASH_DIGIT.search(text)
        if m:
            out.append(f"「#」 before a digit opens the topic popup: {m.group(0)!r}")
    return out


def link_problems(text, *, xhs):
    """An SGLang video's text closes with the source and the cookbook / docs page (publishing.md)."""
    if (
        "SGLang" not in text
    ):  # a video about someone else's project carries no SGLang links
        return []
    out = []
    if xhs:  # 小红书 takes links as plain names
        if "源码" not in text:
            out.append("no 源码 line")
        if not re.search(r"Cookbook|文档", text):
            out.append("no Cookbook / 文档 line")
    else:
        if not SOURCE_LINK.search(text):
            out.append("no source link (github.com/sgl-project/<repo>/blob|tree/…)")
        if not DOCS_LINK.search(text):
            out.append(
                "no cookbook / docs link (cookbook.sglang.io or docs.sglang.io/…)"
            )
    return out


def names_model(text, model):
    """Does the text carry the model's name? Case, spaces and hyphens are ignored (GLM 5.3 = glm-5.3)."""

    def squash(t):
        return re.sub(r"[\s\-_]", "", t).lower()

    return squash(model) in squash(text)


class ProjectTiming(HTMLParser):
    """Read the declared runtime and voice mounts from an assembled HyperFrames index."""

    def __init__(self):
        super().__init__()
        self.picture = None
        self.voices = []

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if any(
            key in ("data-start", "data-duration", "id", "data-composition-id")
            and sum(other == key for other, _ in attrs) > 1
            for key in fields
        ):
            raise ValueError("duplicate timing or identity attribute")
        attrs = fields
        main = attrs.get("data-composition-id") == "main"
        voice = tag == "audio" and (attrs.get("id") or "").endswith("-voice")
        if not (main or voice):
            return
        start = float(attrs.get("data-start", "0"))
        duration = float(attrs["data-duration"])
        if not (0 <= start < start + duration and math.isfinite(start + duration)):
            raise ValueError("invalid timing in the project index")
        span = (start, start + duration)
        if main:
            if self.picture is not None or voice:
                raise ValueError("ambiguous main composition")
            self.picture = span
        else:
            self.voices.append(span)


def stream_covers(stream, span, origin):
    """MP4 track bounds can differ from the duration of the container."""
    try:
        start = float(stream["start_time"]) - origin
        end = start + float(stream["duration"])
    except (KeyError, TypeError, ValueError):
        return False
    # Allow one frame of timestamp rounding on a 24 fps export.
    return (
        math.isfinite(start)
        and math.isfinite(end)
        and end > start
        and start <= span[0] + 1 / 24
        and end >= span[1] - 1 / 24
    )


def check_project(project, metadata, check):
    plan = ProjectTiming()
    try:
        plan.feed((Path(project) / "index.html").read_text(encoding="utf-8"))
        plan.close()
        origin = float(metadata["format"].get("start_time", 0))
        if not plan.picture:
            raise ValueError("missing timed main composition")
        if not math.isfinite(origin):
            raise ValueError("invalid export start time")
        for start, end in plan.voices:
            if start < plan.picture[0] - 1 / 24 or end > plan.picture[1] + 1 / 24:
                raise ValueError(
                    f"narration outside the main composition at {start:.3f}–{end:.3f} s"
                )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        check(False, f"cannot check rendered project timing: {exc}")
        return
    required = {"video": plan.picture}
    if plan.voices:
        required["audio"] = (
            min(a for a, _ in plan.voices),
            max(b for _, b in plan.voices),
        )
    for kind, span in required.items():
        candidates = [
            stream
            for stream in metadata.get("streams", [])
            if stream.get("codec_type") == kind
            and not stream.get("disposition", {}).get("attached_pic")
        ]
        if not candidates:
            check(False, f"missing playable {kind} track")
            continue
        playback = next(
            (s for s in candidates if s.get("disposition", {}).get("default")),
            candidates[0],
        )
        check(
            stream_covers(playback, span, origin),
            f"default {kind} track covers the project interval {span[0]:.3f}–{span[1]:.3f} s",
        )


def probe(path):
    """Read container duration and the streams actually muxed into this file."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,start_time:stream=codec_type,width,height,start_time,duration:stream_disposition=attached_pic,default",
            "-of",
            "json",
            "-i",
            path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise SystemExit(f"✗ ffprobe could not read {path}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--video", required=True, help="the file you will pick in the dialog"
    )
    ap.add_argument(
        "--project",
        help="check picture and narration track coverage against this assembled index",
    )
    ap.add_argument("--render", help="the render you mean to publish")
    ap.add_argument("--cover", help="the 4:3 cover for both sites")
    ap.add_argument("--bili-title")
    ap.add_argument("--xhs-title")
    ap.add_argument("--bili-desc", help="file with the B站 简介")
    ap.add_argument("--xhs-body", help="file with the 小红书 body")
    ap.add_argument("--model", help="the model the PR involves, as the titles write it")
    a = ap.parse_args()
    bad = []

    def check(ok, msg):
        print(f"  {'✓' if ok else '✗'} {msg}")
        if not ok:
            bad.append(msg)

    video = probe(a.video)
    streams = video.get("streams", [])
    check(
        any(
            stream["codec_type"] == "video"
            and not stream.get("disposition", {}).get("attached_pic")
            for stream in streams
        ),
        "export contains a video stream apart from cover art",
    )
    check(
        any(s["codec_type"] == "audio" for s in streams),
        "export contains an audio stream",
    )
    try:
        dur = float(video.get("format", {}).get("duration", 0))
    except (TypeError, ValueError):
        dur = 0
    if math.isfinite(dur) and dur > 0:
        print(
            f"  · video {a.video}: {dur:.1f} s ({int(dur // 60)}:{int(dur % 60):02d})"
        )
    else:
        check(False, f"missing or invalid video duration in {a.video}")
    if a.project:
        check_project(a.project, video, check)
    if a.render:
        check(
            filecmp.cmp(a.video, a.render, shallow=False), f"same bytes as {a.render}"
        )
    if a.cover:
        cover = next(
            (
                s
                for s in probe(a.cover).get("streams", [])
                if s["codec_type"] == "video"
            ),
            {},
        )
        w, h = cover.get("width"), cover.get("height")
        check((w, h) == (1440, 1080), f"cover {w}×{h} (want 1440×1080)")
    named = []  # (where, text) pairs that must carry the model's name
    if a.bili_title is not None:
        named.append(("B站 title", a.bili_title))
        check(len(a.bili_title) <= 80, f"B站 title {len(a.bili_title)}/80")
        for p in text_problems(a.bili_title, xhs=False):
            check(False, f"B站 title: {p}")
    if a.xhs_title is not None:
        named.append(("小红书 title", a.xhs_title))
        n = xhs_len(a.xhs_title)
        check(n <= 20, f"小红书 title {n:g}/20")
    if a.bili_desc:
        d = open(a.bili_desc, encoding="utf-8").read().strip()
        named.append(("B站 简介", d))
        check(0 < len(d) <= 2000, f"B站 简介 {len(d)}/2000")
        check(bool(AI_VOICE.search(d)), "B站 简介 has the AI-voice line")
        for p in text_problems(d, xhs=False) + link_problems(d, xhs=False):
            check(False, f"B站 简介: {p}")
    if a.xhs_body:
        b = open(a.xhs_body, encoding="utf-8").read().strip()
        named.append(("小红书 body", b))
        check(0 < len(b) <= 1000, f"小红书 body {len(b)}/1000")
        for p in text_problems(b, xhs=True) + link_problems(b, xhs=True):
            check(False, f"小红书 body: {p}")
    if a.model:
        for where, text in named:
            check(names_model(text, a.model), f"{where} names the model ({a.model})")
    print(f"{'✓' if not bad else '✗'} publish_check: {len(bad)} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
