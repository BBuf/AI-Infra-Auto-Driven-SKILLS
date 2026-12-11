#!/usr/bin/env python3
"""Build and verify a searchable, source-linked PDF from a chronological WeChat archive."""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unicodedata
import zlib
from collections import Counter
from datetime import date
from functools import lru_cache
from pathlib import Path

from chat_links import collect_links, collect_remotes
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pypdf import PdfReader
from pypdf.generic import ContentStream
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfdoc, pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

W, H = A4
L, R, TOP, BOTTOM = 48, W - 48, H - 78, 53
INK, NOTE, TEAL, RULE = "#16282D", "#506269", "#196A65", "#C8D7D8"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def path_hash(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
        return sha.hexdigest()


def normalize(text):
    # Differences in physical line breaks and glyph spacing are expected in extracted PDF.
    return "".join(unicodedata.normalize("NFC", text).split())


PNG_HEADER = b"\x89PNG\r\n\x1a\n"


def rgb_png_header(size):
    return struct.pack(">IIBBBBB", *size, 8, 2, 0, 0, 0)


def png_idat(image, source):
    """Return an 8-bit, noninterlaced RGB PNG scan stream, without ancillary metadata."""
    header = rgb_png_header(image.size)
    if not source.startswith(PNG_HEADER) or source[12:29] != b"IHDR" + header:
        encoded = io.BytesIO()
        image.save(encoded, "PNG")
        source = encoded.getvalue()
    start, parts = len(PNG_HEADER), []
    while start + 12 <= len(source):
        n = int.from_bytes(source[start : start + 4], "big")
        tag = source[start + 4 : start + 8]
        if start + n + 12 > len(source):
            raise ValueError("Incomplete PNG chunk")
        if tag == b"IDAT":
            parts.append(source[start + 8 : start + 8 + n])
        if tag == b"IEND":
            break
        start += n + 12
    if not parts:
        raise ValueError("PNG image data is missing")
    return b"".join(parts)


def png_chunk(tag, data):
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data))
    )


def decoded_rgb(obj):
    """Decode the exact embedded JPEG or PDF PNG predictor stream using Pillow."""
    size = (obj["/Width"], obj["/Height"])
    if obj["/Filter"] == "/DCTDecode":
        content = obj.get_data()
    elif obj["/Filter"] == "/FlateDecode":
        expected = {
            "/Predictor": 15,
            "/Colors": 3,
            "/BitsPerComponent": 8,
            "/Columns": size[0],
        }
        if obj.get("/DecodeParms") != expected:
            raise ValueError("Unexpected PNG predictor in PDF")
        # Ordinary PNG uses identical predictor semantics. Reconstruct its container
        # so decoding happens in libpng/Pillow instead of a Python loop per pixel.
        content = (
            PNG_HEADER
            + png_chunk(b"IHDR", rgb_png_header(size))
            + png_chunk(b"IDAT", obj._data)
            + png_chunk(b"IEND", b"")
        )
    else:
        raise ValueError("Unsupported image compression in PDF")
    with Image.open(io.BytesIO(content)) as im:
        if im.mode != "RGB" or im.size != size:
            raise ValueError("Unexpected embedded image dimensions or color model")
        return im.tobytes()


def load_source(path):
    raw = path.read_bytes()
    source = json.loads(raw)
    bounds = [source.get(k) for k in ("start", "end")]
    if bool(bounds[0]) != bool(bounds[1]):
        raise ValueError("Supply both date bounds or omit both.")
    start, end = [date.fromisoformat(x) if x else None for x in bounds]
    if (
        not source["group"].strip()
        or (start and start > end)
        or not source.get("coverage")
    ):
        raise ValueError(
            "Provide a group, observed coverage and valid dates when known."
        )
    rows = source["rows"]
    if not isinstance(rows, list):
        raise ValueError("rows must be a chronological array")
    seen, previous = set(), None
    for i, row in enumerate(rows, 1):
        row.setdefault("id", f"R{i:06}")
        rid = row["id"]
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            raise ValueError(f"Missing or duplicate record ID at record {i}")
        seen.add(rid)
        day = row.get("date") or ""
        if day:
            d = date.fromisoformat(day)
            if (start and not start <= d <= end) or (previous and d < previous):
                raise ValueError(f"Date outside range or reversed at {rid}")
            previous = d
        media = row.get("images", [])
        if row.get("image"):
            media = [*media, row["image"]]
        row["images"] = [dict(path=x) if isinstance(x, str) else x for x in media]
        if not isinstance(row.get("text", ""), str) or not (row.get("text") or media):
            raise ValueError(f"Empty or invalid record {rid}")
    for topic in source.get("topics", []):
        if (
            not topic["title"].strip()
            or not topic["body"].strip()
            or not topic.get("refs")
        ):
            raise ValueError(
                "Each technical topic needs a title, explanation and source reference(s)."
            )
        if any(rid not in seen for rid in topic["refs"]):
            raise ValueError(f"Unknown source reference for topic {topic['title']}")
    return source, digest(raw)


def register_fonts():
    fonts = Path("/System/Library/Fonts")
    for name, path, index in [
        ("Body", fonts / "STHeiti Light.ttc", 1),
        ("Strong", fonts / "STHeiti Medium.ttc", 1),
        ("Fallback", fonts / "Supplemental/Arial Unicode.ttf", 0),
        ("Symbols", fonts / "Apple Symbols.ttf", 0),
        ("Extended", fonts / "LucidaGrande.ttc", 0),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=index))


@lru_cache(maxsize=1)
def emoji_font():
    return ImageFont.truetype("/System/Library/Fonts/Apple Color Emoji.ttc", 64)


@lru_cache(maxsize=1024)
def emoji_bitmap(ch):
    font = emoji_font()
    left, top, right, bottom = font.getbbox(ch)
    if bottom <= top or right <= left:
        return None
    image = Image.new("RGB", (right - left, bottom - top), "white")
    ImageDraw.Draw(image).text((-left, -top), ch, font=font, embedded_color=True)
    return image


@lru_cache(maxsize=1)
def script_fonts():
    supplemental = Path("/System/Library/Fonts/Supplemental")
    candidates = [("CANADIANSYLLABICS", supplemental / "EuphemiaCAS.ttc")]
    for path in supplemental.glob("Noto*Regular.ttf"):
        script = re.sub(r"^Noto(?:Sans|Serif)|-Regular$", "", path.stem).upper()
        if script:
            candidates.append((script, path))
    return sorted(candidates, key=lambda kv: -len(kv[0]))


@lru_cache(maxsize=512)
def script_font(ch):
    formal_name = unicodedata.name(ch, "").replace(" ", "")
    for script, path in script_fonts():
        if formal_name.startswith(script):
            name = path.stem
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(path)))
            if pdfmetrics.getFont(name).face.charToGlyph.get(ord(ch)):
                return name
    return None


@lru_cache(maxsize=65536)
def glyph(ch, bold):
    face = "Strong" if bold else "Body"
    if unicodedata.category(ch) == "Cc" and not ch.isspace():
        label = f"[U+{ord(ch):04X}]"
        return face, label, pdfmetrics.stringWidth(label, face, 1)
    for f in (face, "Fallback", "Symbols", "Extended"):
        if pdfmetrics.getFont(f).face.charToGlyph.get(ord(ch)):
            return f, ch, pdfmetrics.stringWidth(ch, f, 1)
    if ord(ch) in (0xFE0E, 0xFE0F, 0x200D, 0x200B):
        return face, "", 0.0
    if ord(ch) >= 0x2000 and emoji_bitmap(ch) is not None:
        return "ColorEmoji", ch, 1.0
    extra = script_font(ch)
    if extra:
        return extra, ch, pdfmetrics.stringWidth(ch, extra, 1)
    # Preserve the exact original character in ActualText as well as a visible description.
    label = f"[U+{ord(ch):04X}]"
    return face, label, pdfmetrics.stringWidth(label, face, 1)


def width(text, size, bold=False):
    return sum(glyph(ch, bold)[2] for ch in text) * size


def wrap(text, limit, size, bold=False):
    """Wrap by measured glyphs; long tokens and arbitrary CJK run lengths are supported."""
    text = text.expandtabs(4)
    for paragraph in re.split(r"\r\n|[\n\r\u2028\u2029]", text):
        if not paragraph:
            yield ""
            continue
        start = 0
        while start < len(paragraph):
            used, cut, last_break = 0.0, start, None
            while cut < len(paragraph):
                ch = paragraph[cut]
                add = glyph(ch, bold)[2] * size
                if used + add > limit and cut > start:
                    break
                used += add
                cut += 1
                # Prefer spaces and CJK boundaries over breaks inside Latin words.
                if ch.isspace() or (ord(ch) >= 0x2E80 and ch not in "（「《【『“"):
                    if (
                        cut == len(paragraph)
                        or paragraph[cut] not in "。！？、，；：）”』】》」"
                    ):
                        last_break = cut
            if cut < len(paragraph) and last_break and (cut - last_break) < 18:
                cut = last_break
            yield paragraph[start:cut]
            start = cut


class Writer:
    def __init__(self, dest, source, root):
        # PDF streams support binary directly; ASCII85 would expand image payloads.
        rl_config.useA85 = 0
        self.c = Canvas(str(dest), pagesize=A4, pageCompression=1)
        self.s, self.root = source, root
        self.c.setTitle(source["group"] + " · 聊天记录与技术整理")
        self.period = (
            f"{source['start']} 至 {source['end']}"
            if source.get("start")
            else "画面中可见的聊天片段"
        )
        self.c.setSubject(self.period)
        self.pages, self.images, self.unavailable = [], [], Counter()
        self.image_resources = set()
        self.color_profiles = {}
        self.page_rasters = {}
        self.transcribed, self.section = [], ""
        self.continued_record = None
        self.by_id = {row["id"]: row for row in source["rows"]}
        self.links, self.destinations, self.outline = {}, {}, []
        self.url_lines = {}
        self.ref_map = {row["id"]: f"row_{i}" for i, row in enumerate(source["rows"])}
        self.referenced = {
            rid for topic in source.get("topics", []) for rid in topic["refs"]
        }
        self.newpage("导出范围与技术整理")

    def draw(self, text, x, y, size, color=INK, bold=False):
        if not text or not text.strip():
            return
        c = self.c
        if x < L - 0.5 or x + width(text, size, bold) > R + 0.6 or not 29 <= y < H - 20:
            raise ValueError("Text would extend outside the printable area")
        # ActualText also represents supplementary Unicode and multi-font runs correctly.
        semantic = (b"\xfe\xff" + text.encode("utf-16-be")).hex()
        c._code.append(f"/Span << /ActualText <{semantic}> >> BDC")
        c.setFillColor(HexColor(color))
        run, run_font = [], None

        def flush():
            nonlocal x
            if run:
                letters = "".join(run)
                c.setFont(run_font, size)
                c.drawString(x, y, letters)
                x += pdfmetrics.stringWidth(letters, run_font, size)
                run.clear()

        for ch in text:
            face, visible, _ = glyph(ch, bold)
            if face == "ColorEmoji":
                flush()
                # Text with a corresponding glyph image also remains searchable when alone.
                c.setFont("Body", size)
                c.drawString(x, y, ".", mode=3)
                # Dedicated, reusable XObjects avoid ambiguous inline-image terminators.
                bitmap = emoji_bitmap(ch)
                self.place_image(
                    bitmap,
                    b"",
                    False,
                    False,
                    (x, y - 0.15 * size, size, size),
                    digest(bitmap.tobytes()),
                )
                x += size
                continue
            if ch != visible and visible:
                self.unavailable[f"U+{ord(ch):04X}"] += 1
            if face != run_font:
                flush()
                run_font = face
            run.append(visible)
        flush()
        c._code.append("EMC")
        self.pages[-1].append(text)

    def rule(self, y):
        self.c.setLineWidth(0.5)
        self.c.setStrokeColor(HexColor(RULE))
        self.c.line(L, y, R, y)

    def finish_page(self):
        self.rule(45)
        self.draw(self.section, L, 31, 8, NOTE)
        num = str(len(self.pages))
        self.draw(num, R - width(num, 8), 31, 8, NOTE)
        self.c.showPage()

    def newpage(self, section=None):
        if self.pages:
            self.finish_page()
        if section:
            self.section = section
        self.pages.append([])
        group = next(wrap(self.s["group"], R - L - 145, 8.5))
        self.draw(group, L, H - 34, 8.5, TEAL, True)
        period = self.period.replace(" 至 ", "  /  ")
        self.draw(period, R - width(period, 8), H - 34, 8, NOTE)
        self.rule(H - 43)
        self.y = TOP
        if self.continued_record and self.section == "聊天原文":
            line = next(wrap("接上页　" + self.continued_record, R - L, 9))
            self.draw(line, L, self.y, 9, NOTE)
            self.y -= 17

    def need(self, height):
        if self.y - height < BOTTOM:
            self.newpage()

    def para(self, text, size=10.7, leading=16.2, color=INK, bold=False, indent=0):
        lines = list(wrap(text, R - L - indent, size, bold))
        for line in lines:
            self.need(leading)
            self.draw(line, L + indent, self.y, size, color, bold)
            self.y -= leading
        return lines

    def mark(self, name, label, level):
        self.c.bookmarkHorizontalAbsolute(name, min(H - 8, self.y + 24))
        self.c.addOutlineEntry(label, name, level, closed=level > 0)
        self.outline.append((level, label, len(self.pages)))

    def place_image(
        self, image, original, jpeg, native_png, rect, pixels, profile=None
    ):
        profile_hash = digest(profile) if profile else None
        resource_key = f"{image.width}:{image.height}:{pixels}:{profile_hash or 'rgb'}"
        name = "chatimg_" + digest(resource_key.encode("ascii"))
        if name not in self.image_resources:
            rgb = pdfdoc.PDFName("DeviceRGB")
            colorspace = rgb
            if profile:
                if profile_hash not in self.color_profiles:
                    stream = pdfdoc.PDFStream(
                        pdfdoc.PDFDictionary(
                            dict(
                                N=3, Alternate=rgb, Filter=pdfdoc.PDFName("FlateDecode")
                            )
                        ),
                        zlib.compress(profile),
                    )
                    self.color_profiles[profile_hash] = self.c._doc.Reference(
                        stream, "icc_" + profile_hash
                    )
                colorspace = pdfdoc.PDFArray(
                    [pdfdoc.PDFName("ICCBased"), self.color_profiles[profile_hash]]
                )
            properties = dict(
                Type=pdfdoc.PDFName("XObject"),
                Subtype=pdfdoc.PDFName("Image"),
                Width=image.width,
                Height=image.height,
                ColorSpace=colorspace,
                BitsPerComponent=8,
            )
            if jpeg:
                payload = original
                properties["Filter"] = pdfdoc.PDFName("DCTDecode")
            else:
                payload = png_idat(image, original if native_png else b"")
                properties["Filter"] = pdfdoc.PDFName("FlateDecode")
                properties["DecodeParms"] = pdfdoc.PDFDictionary(
                    dict(
                        Predictor=15, Colors=3, BitsPerComponent=8, Columns=image.width
                    )
                )
            stream = pdfdoc.PDFStream(pdfdoc.PDFDictionary(properties), payload)
            self.c._doc.addForm(name, stream)
            self.image_resources.add(name)
        x, y, dw, dh = rect
        c = self.c
        c.saveState()
        c.translate(x, y)
        c.scale(dw, dh)
        c.doForm(name)
        c.restoreState()
        self.page_rasters.setdefault(len(self.pages), []).append(
            (image.width, image.height, pixels, profile_hash)
        )

    def media(self, row, entry):
        path = (self.root / entry["path"]).resolve()
        data = path.read_bytes()
        original = digest(data)
        if entry.get("sha256") and entry["sha256"].lower() != original:
            raise ValueError(f"Source image changed for {row['id']}")
        with Image.open(io.BytesIO(data)) as im:
            profile = im.info.get("icc_profile")
            if (
                not isinstance(profile, bytes)
                or profile[16:20] != b"RGB "
                or profile[36:40] != b"acsp"
            ):
                profile = None
            # Keep RGB JPEG compression (including a standard embedded color profile).
            # Flatten photos carrying EXIF, XMP or other descriptive application metadata.
            keep_jpeg = (
                im.format == "JPEG"
                and im.mode == "RGB"
                and not any(
                    k in im.info for k in ("exif", "xmp", "photoshop", "comment")
                )
            )
            keep_png = (
                im.format == "PNG"
                and im.mode == "RGB"
                and "transparency" not in im.info
                and im.getexif().get(274) in (None, 0, 1)
            )
            ImageOps.exif_transpose(im, in_place=True)
            if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                rgba = im.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            else:
                image = im.convert("RGB")
        try:
            w, h = image.size
            scale = min(1.0, (R - L - 10) / w, 315.0 / h)
            dw, dh = w * scale, h * scale
            self.need(dh + (28 if entry.get("caption") else 15))
            pixel_sha = digest(image.tobytes())
            self.place_image(
                image,
                data,
                keep_jpeg,
                keep_png,
                (L + 10, self.y - dh, dw, dh),
                pixel_sha,
                profile,
            )
            self.images.append(
                {
                    "row_id": row["id"],
                    "path": str(path),
                    "sha256": original,
                    "pixel_sha256": pixel_sha,
                    "pixels": [w, h],
                    "icc_sha256": digest(profile) if profile else None,
                    "page": len(self.pages),
                }
            )
            self.y -= dh + 10
        finally:
            image.close()
        if entry.get("caption"):
            self.para(entry["caption"], 9, 14, NOTE, indent=10)

    def references(self, ids):
        x = L + 7
        self.need(14)
        for rid in ids:
            row = self.by_id[rid]
            label = "  ·  ".join(filter(None, [row.get("date"), row.get("time"), rid]))
            for line in wrap(label, R - L - 7, 8.5):
                length = width(line, 8.5)
                if x + length > R and x > L + 7:
                    self.y -= 14
                    self.need(14)
                    x = L + 7
                self.draw(line, x, self.y, 8.5, TEAL)
                self.c.linkRect(
                    "",
                    self.ref_map[rid],
                    (x, self.y - 3, x + length, self.y + 9),
                    thickness=0,
                )
                self.links.setdefault(len(self.pages), []).append(rid)
                x += length + 18
        self.y -= 14

    def chat_link_index(self):
        urls = collect_links(self.s)
        remotes = collect_remotes(self.s)
        if not (urls or remotes):
            return
        self.newpage("群聊原始链接")
        self.mark("chat_resource_urls", "群聊原始链接", 0)
        self.para("群聊原始链接", 19, 31, bold=True)
        for url in urls:
            for line in wrap(url, R - L, 9.5):
                self.need(15)
                self.draw(line, L, self.y, 9.5, TEAL)
                rect = (L, self.y - 3, L + width(line, 9.5), self.y + 10)
                self.c.linkURL(url, rect, relative=0, thickness=0)
                self.url_lines.setdefault(len(self.pages), []).append(url)
                self.y -= 15
            self.y -= 5
        if remotes:
            self.need(45)
            self.para("Git 克隆地址", 12, 20, bold=True)
            for remote in remotes:
                self.para(remote, 9.5, 15)
                self.y -= 5

    def compose(self):
        s = self.s
        self.mark("overview", "导出范围与技术整理", 0)
        self.para("聊天记录与技术整理", 24, 34, bold=True)
        self.para(s["group"], 16, 24, TEAL, True)
        self.para(self.period, 11, 20, NOTE)
        self.y -= 9
        for p in [s["coverage"]] if isinstance(s["coverage"], str) else s["coverage"]:
            self.para(p)
            self.y -= 3
        if s.get("topics"):
            self.y -= 12
            self.need(72)
            self.para("技术讨论", 17, 24, bold=True)
            self.para(
                "点击各主题下的日期和记录编号，可跳到对应的聊天原文。", 9, 18, NOTE
            )
            last_section = None
            for i, topic in enumerate(s["topics"]):
                section = topic.get("section")
                if section and section != last_section:
                    self.need(96)
                    self.mark(f"theme_section_{i}", section, 1)
                    self.para(section, 15, 24, bold=True)
                last_section = section
                self.need(63)
                self.mark(f"topic_{i}", topic["title"], 2 if section else 1)
                self.para(topic["title"], 13, 21, TEAL, True)
                self.para(topic["body"])
                self.y -= 1
                self.references(topic["refs"])
                self.y -= 9
        self.newpage("聊天原文")
        self.mark("transcript", "聊天原文", 0)
        self.para("聊天原文", 19, 31, bold=True)
        last_day, last_month = None, None
        for i, row in enumerate(s["rows"]):
            self.continued_record = None
            day = row.get("date") or "日期未显示"
            if day != last_day:
                self.need(78)
                month = day[:7] if row.get("date") else "日期未显示"
                if month != last_month:
                    self.mark(f"month_{i}", month, 1)
                self.mark(f"date_{i}", day, 2)
                self.para(day, 13, 22, TEAL, True)
                last_day, last_month = day, month
            self.need(39)
            rid = row["id"]
            if rid in self.referenced:
                self.c.bookmarkHorizontalAbsolute(self.ref_map[rid], self.y + 12)
                self.destinations[rid] = (len(self.pages), self.y + 12)
            stamp = " ".join(filter(None, [row.get("date"), row.get("time")]))
            meta = "  ·  ".join(filter(None, [stamp, row.get("sender"), rid]))
            self.continued_record = "  ·  ".join(
                filter(None, [stamp, rid, row.get("sender")])
            )
            self.para(meta, 9.2, 14.0, NOTE, True)
            original = row.get("text", "")
            if original:
                parts = self.para(original, 10.5, 15.7, indent=7)
                if normalize(original) != normalize("".join(parts)):
                    raise ValueError("Source transcript did not survive line wrapping")
            self.transcribed.append(rid)
            for entry in row["images"]:
                self.media(row, entry)
            self.y -= 7
        self.continued_record = None
        if self.unavailable:
            self.need(36)
            self.para(
                "个别字形以方括号内的 Unicode 编码显示。复制该位置的文字可得到原字符。",
                9,
                14,
                NOTE,
            )
        self.chat_link_index()
        self.finish_page()
        self.c.save()
        if self.transcribed != [row["id"] for row in s["rows"]]:
            raise ValueError("Some records were omitted or reordered")


def verify_render(pdf, expected_pages):
    # Poppler streams concatenated PGM frames. Each frame is discarded immediately.
    cmd = ["pdftoppm", "-r", "48", "-gray", str(pdf)]
    count = 0
    # A diagnostics pipe can fill while a long render is still producing page data.
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=log
    ) as proc:
        while True:
            magic = proc.stdout.readline()
            if not magic:
                break
            if magic.strip() != b"P5":
                raise ValueError("Unexpected Poppler render format")
            dims = proc.stdout.readline()
            while dims.startswith(b"#"):
                dims = proc.stdout.readline()
            w, h = map(int, dims.split())
            if proc.stdout.readline().strip() != b"255":
                raise ValueError("Invalid rendering depth")
            frame = proc.stdout.read(w * h)
            if len(frame) != w * h:
                raise ValueError("Incomplete page rendering")
            image = Image.frombytes("L", (w, h), frame)
            content = image.crop(
                (
                    round(L * w / W) - 1,
                    round(48 * h / H),
                    round(R * w / W) + 1,
                    round((H - 47) * h / H),
                )
            )
            if sum(content.histogram()[:219]) < 12:
                raise ValueError(f"Blank body on rendered page {count+1}")
            for trim in [
                image.crop((0, 0, 15, h)),
                image.crop((w - 15, 0, w, h)),
                image.crop((0, 0, w, 10)),
                image.crop((0, h - 10, w, h)),
            ]:
                if trim.getextrema()[0] < 232:
                    raise ValueError(f"Content clipped near page edge on {count+1}")
            count += 1
        result = proc.wait()
        log.seek(0)
        error = log.read(4096).decode(errors="replace")
        if result or count != expected_pages or "Syntax Error" in error:
            raise ValueError(
                f"Failed to render all {expected_pages} pages: {error[:200]}"
            )


def verify_navigation(reader, writer):
    page_numbers = {
        page.indirect_reference.idnum: i for i, page in enumerate(reader.pages, 1)
    }
    outline = []

    def walk(nodes, level=0):
        for dest in nodes:
            if isinstance(dest, list):
                walk(dest, level + 1)
            else:
                outline.append(
                    (level, dest.title, reader.get_destination_page_number(dest) + 1)
                )

    walk(reader.outline)
    if outline != writer.outline:
        raise ValueError("PDF bookmark hierarchy differs from chronological source")
    linked_urls = set()
    for i, page in enumerate(reader.pages, 1):
        refs = writer.links.get(i, [])
        annotations = [a.get_object() for a in page.get("/Annots", [])]
        destinations = [a for a in annotations if "/Dest" in a]
        external = [a for a in annotations if a.get("/A", {}).get("/S") == "/URI"]
        if len(destinations) != len(refs) or len(destinations) + len(external) != len(
            annotations
        ):
            raise ValueError(f"Missing or additional reference link on page {i}")
        urls = [str(a["/A"]["/URI"]) for a in external]
        if urls != writer.url_lines.get(i, []) or any(
            a["/Subtype"] != "/Link" for a in external
        ):
            raise ValueError(f"Incorrect external link on page {i}")
        linked_urls.update(urls)
        for ref, annotation in zip(refs, destinations):
            dest = annotation["/Dest"]
            number, y = writer.destinations[ref]
            if (
                annotation["/Subtype"] != "/Link"
                or dest[1] != "/XYZ"
                or page_numbers.get(dest[0].idnum) != number
                or abs(float(dest[3]) - y) > 0.005
            ):
                raise ValueError(f"Incorrect original-chat destination for {ref}")
    if linked_urls != set(collect_links(writer.s)):
        raise ValueError("The PDF link index differs from the original chat URLs")


def verify(pdf, writer):
    # Supplying a file path would make pypdf copy the entire PDF into a BytesIO.
    with pdf.open("rb") as stream:
        verify_content(pdf, PdfReader(stream, strict=True), writer)
    verify_render(pdf, len(writer.pages))


def verify_content(pdf, reader, writer):
    if len(reader.pages) != len(writer.pages):
        raise ValueError("Unexpected PDF page count")
    extraction = subprocess.run(
        ["pdftotext", "-raw", "-enc", "UTF-8", str(pdf), "-"],
        capture_output=True,
        check=True,
    )
    if b"Syntax Error" in extraction.stderr:
        raise ValueError(
            f"Invalid PDF content: {extraction.stderr[:200].decode(errors='replace')}"
        )
    outputs = extraction.stdout.decode().split("\f")
    if outputs and not outputs[-1].strip():
        outputs.pop()
    if len(outputs) != len(writer.pages):
        raise ValueError("Poppler returned a different page count")
    appendix_start = next(
        (
            p
            for level, title, p in writer.outline
            if level == 0 and title == "群聊原始链接"
        ),
        None,
    )
    appendix_text = []
    for number, (actual, expected) in enumerate(zip(outputs, writer.pages), 1):
        a, b = normalize(actual), normalize("".join(expected))
        if a != b:
            mismatch = next(
                (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
            )
            raise ValueError(
                f"PDF text differs from composed source on page {number}, normalized offset {mismatch}"
            )
        if appendix_start is not None and number >= appendix_start:
            # The first and last two strings on each archive page are its running
            # header and footer. A long clone URL can wrap onto the following page.
            header = normalize("".join(expected[:2]))
            footer = normalize("".join(expected[-2:]))
            appendix_text.append(a[len(header) : -len(footer)])
    urls, remotes = collect_links(writer.s), collect_remotes(writer.s)
    if urls or remotes:
        expected_index = "群聊原始链接" + "".join(urls)
        if remotes:
            expected_index += "Git 克隆地址" + "".join(remotes)
        if "".join(appendix_text) != normalize(expected_index):
            raise ValueError(
                "Visible link index does not match the source URLs and Git remotes"
            )
    decoded = {}
    for i, page in enumerate(reader.pages, 1):
        actual = []
        for operands, op in ContentStream(page["/Contents"], reader).operations:
            if op != b"Do":
                continue
            ref = page["/Resources"]["/XObject"].raw_get(operands[0])
            if ref.idnum not in decoded:
                obj = ref.get_object()
                if obj["/Subtype"] != "/Image" or obj["/BitsPerComponent"] != 8:
                    raise ValueError("Unexpected image encoding")
                colorspace = obj["/ColorSpace"]
                profile_hash = None
                if colorspace != "/DeviceRGB":
                    if len(colorspace) != 2 or colorspace[0] != "/ICCBased":
                        raise ValueError("Unknown PDF image color space")
                    icc = colorspace[1].get_object()
                    if icc["/N"] != 3 or icc["/Alternate"] != "/DeviceRGB":
                        raise ValueError("Unexpected embedded RGB color profile")
                    profile_hash = digest(icc.get_data())
                pixels = decoded_rgb(obj)
                decoded[ref.idnum] = (
                    obj["/Width"],
                    obj["/Height"],
                    digest(pixels),
                    profile_hash,
                )
                # Preserve only geometry and digest after verifying the embedded RGB.
                # The PDF stream remains available on disk if needed on a later page.
                reader.resolved_objects.pop((ref.generation, ref.idnum), None)
            actual.append(decoded[ref.idnum])
        expected = writer.page_rasters.get(i, [])
        if actual != expected:
            raise ValueError(f"Embedded images differ from original crops on page {i}")
    verify_navigation(reader, writer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    for key in ("pdftotext", "pdftoppm"):
        if not shutil.which(key):
            parser.error(f"{key} (Poppler) is required for verification")
    if (
        args.out.exists()
        or args.audit.exists()
        or args.out.resolve() == args.audit.resolve()
    ):
        parser.error("Choose distinct, unused PDF and audit output paths")
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    src, src_hash = load_source(args.source)
    register_fonts()
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        pdf = Path(temp) / "archive.pdf"
        writer = Writer(pdf, src, args.source.parent)
        writer.compose()
        verify(pdf, writer)
        if any(path_hash(Path(e["path"])) != e["sha256"] for e in writer.images):
            raise ValueError("Source media changed during verification")
        if path_hash(args.source) != src_hash:
            raise ValueError("Archive JSON changed during PDF verification")
        result = {
            "schema": 1,
            "verified": True,
            "source_sha256": src_hash,
            "pdf_sha256": path_hash(pdf),
            "row_count": len(src["rows"]),
            "pages": len(writer.pages),
            "image_count": len(writer.images),
            "chat_link_count": len(collect_links(src)),
            "git_remote_count": len(collect_remotes(src)),
            "checks": {
                "text_fidelity": True,
                "all_pages_rendered": True,
                "layout": True,
                "images_embedded": True,
                "source_links": True,
            },
            "images": writer.images,
            "unicode_codepoint_fallbacks": dict(writer.unavailable),
        }
        # Publish the PDF before its verification receipt. A failed receipt cannot authorize cleanup.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.audit.parent, delete=False
        ) as fp:
            receipt = Path(fp.name)
            json.dump(result, fp, ensure_ascii=False, indent=2)
        try:
            os.link(pdf, args.out)
            try:
                os.link(receipt, args.audit)
            except OSError:
                if pdf.samefile(args.out):
                    args.out.unlink()
                raise
        finally:
            receipt.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("verified", "pages", "row_count", "image_count", "pdf_sha256")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
