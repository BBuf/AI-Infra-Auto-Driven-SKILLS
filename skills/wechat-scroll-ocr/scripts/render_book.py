#!/usr/bin/env python3
"""Typeset a Chinese source-grounded technical reader with embedded Mac fonts."""

import argparse
import json
import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from urllib.parse import urlparse

from chat_links import (
    is_reader_remote,
    reader_exclusions,
    reader_links,
    reader_remotes,
    reader_url,
)
from reader_guide import BACK, FRONT, LINK_TITLE, TITLES, guide_fields, prepare_reader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

W, H = 510, 704
LEFT, RIGHT = 43, 467
WIDTH = RIGHT - LEFT
INK, MUTED, RULE = "#192b31", "#526770", "#cbd7d6"
TEAL, DARK, PALE, PAPER = "#006965", "#133a40", "#eef5f2", "#ffffff"
ACCENT = "#aa542b"
FONT = "ReaderText"
BOLD = "ReaderBold"
METRIC = "Helvetica"
TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.%/@+:-]*| +|.", re.DOTALL)
CLOSING = set("，。；：、！？）》】」』”’.,:;!?%)］』")
OPENING = set("（《【「『“‘([")


def register_fonts():
    root = Path("/System/Library/Fonts")
    for name, path in (
        (FONT, root / "STHeiti Light.ttc"),
        (BOLD, root / "STHeiti Medium.ttc"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=1))
    pdfmetrics.registerFont(
        TTFont("ReaderCode", str(root / "Menlo.ttc"), subfontIndex=0)
    )
    pdfmetrics.registerFont(
        TTFont("ReaderSymbols", str(root / "LucidaGrande.ttc"), subfontIndex=0)
    )


@lru_cache(maxsize=8192)
def glyph_face(ch, face):
    if face == "ReaderCode" and not pdfmetrics.getFont(face).face.charToGlyph.get(
        ord(ch)
    ):
        face = FONT
    if face not in (FONT, BOLD) or pdfmetrics.getFont(face).face.charToGlyph.get(
        ord(ch)
    ):
        return face
    if pdfmetrics.getFont("ReaderSymbols").face.charToGlyph.get(ord(ch)):
        return "ReaderSymbols"
    raise ValueError(f"No printable glyph for {ch!r} U+{ord(ch):04X}")


def runs(text, face):
    for selected, characters in groupby(text, lambda ch: glyph_face(ch, face)):
        yield selected, "".join(characters)


def length(text, face, size):
    return sum(
        pdfmetrics.stringWidth(value, selected, size)
        for selected, value in runs(text, face)
    )


def wrap(text, width, size, face=FONT):
    lines = []
    for para in str(text).split("\n"):
        current = ""
        for token in TOKEN.findall(para):
            tokens = [token] if length(token, face, size) < width else list(token)
            for part in tokens:
                if current and length(current + part, face, size) > width:
                    if (
                        part in CLOSING
                        and len(current) > 1
                        and length(current + part, face, size) <= width + size * 0.55
                    ):
                        current += part
                        continue
                    carry = ""
                    if current[-1] in OPENING or (part in CLOSING and len(current) > 1):
                        tail = re.search(r"[A-Za-z0-9_./+%-]+$", current)
                        take = len(tail.group()) if tail else 1
                        if take < len(current):
                            carry, current = current[-take:], current[:-take]
                    lines.append(current.rstrip())
                    current = carry
                if current or part.strip():
                    current += part
        if current or not para:
            lines.append(current.rstrip())
    return lines


def txt(c, x, y, s, size=10.9, face=FONT, color=INK):
    c.setFillColor(HexColor(color))
    for selected, value in runs(s, face):
        c.setFont(selected, size)
        c.drawString(x, H - y - size, value)
        x += pdfmetrics.stringWidth(value, selected, size)


def rect(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def rule(c, x1, y1, x2, y2, color=RULE, stroke=0.6):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(stroke)
    c.line(x1, H - y1, x2, H - y2)


def lines_at(c, x, y, lines, size, leading, face=FONT, color=INK):
    for j, line in enumerate(lines):
        txt(c, x, y + j * leading, line, size, face, color)


@dataclass
class Element:
    height: float
    draw: object
    keep: bool = False


def para(
    text,
    *,
    size=10.9,
    leading=17.4,
    face=FONT,
    color=INK,
    before=0,
    after=9,
    keep=False,
):
    lines = wrap(text, WIDTH, size, face)
    return Element(
        before + len(lines) * leading + after,
        lambda c, y: lines_at(c, LEFT, y + before, lines, size, leading, face, color),
        keep,
    )


def callout(title, text):
    inner = WIDTH - 28
    names = wrap(title, inner, 11, BOLD)
    lines = wrap(text, inner, 10.45)
    th = len(names) * 15
    height = 21 + th + len(lines) * 16.1

    def draw(c, y):
        rect(c, LEFT, y, WIDTH, height, PALE)
        rect(c, LEFT, y, 2, height, TEAL)
        lines_at(c, LEFT + 13, y + 8, names, 11, 15, BOLD, TEAL)
        lines_at(c, LEFT + 13, y + 12 + th, lines, 10.45, 16.1)

    return Element(height + 10, draw)


def table(block):
    head = block["headers"]
    cols = len(head)
    if not cols or any(len(r) != cols for r in block["rows"]):
        raise ValueError("Inconsistent row length")
    weights = block.get("weights") or (
        {2: [0.32, 0.68], 3: [0.23, 0.375, 0.395]}.get(cols) or [1 / cols] * cols
    )
    widths = [WIDTH * w / sum(weights) for w in weights]
    content = []
    for i, row in enumerate([head] + block["rows"]):
        size, lead, face = (9.6, 14, BOLD) if i == 0 else (9.8, 14.7, FONT)
        cells = [wrap(s, w - 15, size, face) for s, w in zip(row, widths)]
        height = 9 + max(map(len, cells)) * lead
        content.append((cells, height, size, lead, face))
    total = sum(r[1] for r in content)

    def draw(c, y):
        cur = y
        for i, (cells, height, size, lead, face) in enumerate(content):
            if i == 0 or i % 2 == 0:
                rect(c, LEFT, cur, WIDTH, height, DARK if i == 0 else "#f4f7f6")
            x = LEFT
            for lines, w in zip(cells, widths):
                lines_at(
                    c,
                    x + 7,
                    cur + 4.2,
                    lines,
                    size,
                    lead,
                    face,
                    PAPER if i == 0 else INK,
                )
                x += w
            cur += height
            if i:
                rule(c, LEFT, cur, RIGHT, cur)

    return Element(total + 12, draw)


def flow(block):
    return table(
        {
            "headers": block["headers"],
            "rows": block["rows"],
            "weights": block.get("weights"),
        }
    )


def code_panel(text):
    # A line break silently changing a Python block is worse than a failed render.
    lines = text.expandtabs(4).splitlines()
    if not lines or not text.strip():
        raise ValueError("Empty code sample")
    widest = max(length(line, "ReaderCode", 1) for line in lines)
    size = min(10, (WIDTH - 28) / widest)
    if size < 8.5:
        raise ValueError("Break long code lines explicitly, preserving syntax")
    height = 36 + len(lines) * 14

    def draw(c, y):
        rect(c, LEFT, y, WIDTH, height, DARK)
        txt(c, LEFT + 14, y + 6, "演算", 9, BOLD, "#a5e0ce")
        lines_at(c, LEFT + 14, y + 23, lines, size, 14, "ReaderCode", PAPER)

    return Element(height + 11, draw)


def diagram(block):
    steps = block["steps"]
    gap = 18
    cell = (WIDTH - gap * (len(steps) - 1)) / len(steps)
    labels = [wrap(s, cell - 14, 10, BOLD) for s in steps]
    heading = wrap(block["title"], WIDTH, 11, BOLD)
    caption = wrap(block["caption"], WIDTH, 10)
    node_h = max(map(len, labels)) * 15 + 18
    top = len(heading) * 16 + 8

    def draw(c, y):
        lines_at(c, LEFT, y, heading, 11, 16, BOLD, DARK)
        y += top
        for j, lines in enumerate(labels):
            x = LEFT + j * (cell + gap)
            rect(c, x, y, cell, node_h, PALE if j else DARK)
            if j:
                mid = y + node_h / 2
                rule(c, x - 15, mid, x - 4, mid, TEAL, 1)
                for delta in (-3, 3):
                    rule(c, x - 7, mid + delta, x - 4, mid, TEAL, 1)
            for k, line in enumerate(lines):
                txt(
                    c,
                    x + (cell - length(line, BOLD, 10)) / 2,
                    y + (node_h - len(lines) * 15) / 2 + k * 15,
                    line,
                    10,
                    BOLD,
                    TEAL if j else PAPER,
                )
        lines_at(c, LEFT, y + node_h + 7, caption, 10, 15, FONT, MUTED)

    return Element(top + node_h + 18 + len(caption) * 15, draw)


def timeline(data):
    labels = data["lanes"]
    scale = (WIDTH - 76) / data["end"]
    height = 54 + len(labels) * 26

    def draw(c, y):
        txt(c, LEFT, y, data["title"], 11, BOLD, TEAL)
        origin = LEFT + 73
        for i, lane in enumerate(labels):
            sy = y + 23 + i * 26
            txt(c, LEFT, sy + 3, lane["name"], 9.7, FONT, MUTED)
            for seg in lane["segments"]:
                a, b = seg["start"], seg["end"]
                if not 0 <= a < b <= data["end"]:
                    raise ValueError("Timeline segment out of bounds")
                w = (b - a) * scale
                rect(
                    c,
                    origin + a * scale,
                    sy,
                    w - 0.7,
                    19,
                    DARK if seg.get("accent") else "#d9eae2",
                )
                label = seg["label"]
                if length(label, FONT, 9.1) > w - 3:
                    raise ValueError("Timeline label is too wide")
                txt(
                    c,
                    origin + (a + b) * scale / 2 - length(label, FONT, 9.1) / 2,
                    sy + 3,
                    label,
                    9.1,
                    FONT,
                    PAPER if seg.get("accent") else INK,
                )
        axis = y + 24 + len(labels) * 26
        rule(c, origin, axis, RIGHT, axis)
        for n in data["ticks"]:
            x = origin + n * scale
            rule(c, x, axis, x, axis + 3)
            st = str(n)
            txt(
                c,
                min(x - length(st, METRIC, 8) / 2, RIGHT - length(st, METRIC, 8)),
                axis + 4,
                st,
                8,
                METRIC,
                MUTED,
            )
        txt(c, LEFT, axis + 2, data["unit"], 8.3, FONT, MUTED)

    return Element(height + 6, draw)


def refs(sources):
    def item(s):
        label = s["title"]
        url = s["url"]
        if urlparse(url).scheme not in ("https", "http"):
            raise ValueError(url)
        ls = wrap(label, WIDTH - 22, 9.5)

        def draw(c, y):
            txt(c, LEFT + 2, y, "↗", 9.5, FONT, TEAL)
            lines_at(c, LEFT + 18, y, ls, 9.5, 13, FONT, TEAL)
            c.linkURL(
                url,
                (LEFT, H - y - len(ls) * 13, RIGHT, H - y + 1),
                relative=0,
                thickness=0,
            )

        return Element(len(ls) * 13 + 2, draw)

    return [
        para(
            "延伸阅读",
            size=10.2,
            leading=14,
            face=BOLD,
            color=MUTED,
            before=6,
            after=3,
            keep=True,
        )
    ] + [item(s) for s in sources]


def elements(chapter, index):
    elems = [
        para(
            "第 %02d 章" % index,
            size=10.4,
            leading=14,
            face=BOLD,
            color=ACCENT,
            after=6,
            keep=True,
        ),
        para(chapter["title"], size=23.5, leading=30, face=BOLD, after=7, keep=True),
        para(
            chapter["lead"], size=12.25, leading=19.3, color=TEAL, after=17, keep=True
        ),
    ]
    for b in chapter["blocks"]:
        kind = b["type"]
        if kind == "h2":
            elems.append(
                para(
                    b["text"],
                    size=14.3,
                    leading=20,
                    face=BOLD,
                    before=7,
                    after=5,
                    keep=True,
                )
            )
        elif kind == "p":
            elems.append(para(b["text"]))
        elif kind == "box":
            elems.append(callout(b["title"], b["text"]))
        elif kind in ("table", "flow"):
            elems.append(flow(b))
        elif kind == "code":
            elems.append(code_panel(b["text"]))
        elif kind == "steps":
            elems.append(diagram(b))
        else:
            raise ValueError(kind)
        illustration = b.get("timeline")
        if illustration:
            chart = timeline(illustration)
            if kind == "table":
                # Include the preceding heading or chapter lead in the fit check.
                height = elems[-1].height + chart.height
                for preceding in reversed(elems[:-1]):
                    if not preceding.keep:
                        break
                    height += preceding.height
                elems[-1].keep = height <= H - 104
            elems.append(chart)
    if chapter.get("sources"):
        elems.extend(refs(chapter["sources"]))
    return elems


def paginate(elems):
    """Choose page endings together so short last pages and dangling labels are avoided."""
    n = len(elems)
    limit = H - 104
    scores = {n: (0, [])}
    for i in reversed(range(n)):
        used = 0
        for j in range(i, n):
            used += elems[j].height
            if used > limit:
                break
            if elems[j].keep or j + 1 not in scores:
                continue
            spare = limit - used
            penalty = 240000 + spare**2
            # Splitting a further-reading list strands references on the next page.
            if j + 1 < n and (elems[j + 1].height <= 17 and not elems[j + 1].keep):
                penalty += 26000
            total = penalty + scores[j + 1][0]
            if i not in scores or total < scores[i][0]:
                scores[i] = (total, [j + 1] + scores[j + 1][1])
    if 0 not in scores:
        raise ValueError("A block or a sequence kept together exceeds one page")
    pages = []
    start = 0
    for stop in scores[0][1]:
        pages.append(elems[start:stop])
        start = stop
    return pages


def decorate(c, book, page, section, subtitle):
    txt(c, LEFT, 19, book.get("running_title", book["title"]), 8.4, FONT, MUTED)
    if len(section) > 22:
        section = section[:21] + "…"
    if (
        length(book.get("running_title", book["title"]), FONT, 8.4)
        + length(section, FONT, 8.4)
        > WIDTH - 14
    ):
        raise ValueError("Use a shorter running_title to keep the header readable")
    txt(c, RIGHT - length(section, FONT, 8.4), 19, section, 8.4, FONT, MUTED)
    rule(c, LEFT, 36, RIGHT, 36)
    rule(c, LEFT, H - 38, RIGHT, H - 38)
    if length(subtitle, FONT, 8.3) > WIDTH - 68:
        raise ValueError("Shorten the chapter title for the running footer")
    txt(c, LEFT, H - 30, subtitle, 8.3, FONT, MUTED)
    if not (section == "目录" and subtitle == "点击章节标题可跳转"):
        txt(c, RIGHT - 56, H - 30, "目录", 8.3, BOLD, TEAL)
        c.linkRect("", "contents0", (RIGHT - 60, 14, RIGHT - 30, 34), thickness=0)
    num = str(page)
    txt(
        c,
        RIGHT - length(num, "Helvetica-Bold", 10),
        H - 31,
        num,
        10,
        "Helvetica-Bold",
        TEAL,
    )


def cover_pattern(c, top, bottom):
    """Fit a vector illustration in the remaining space without moving cover text."""
    if bottom - top < 96:
        return
    scale = min(WIDTH / 20, (bottom - top) / 10)
    x0, y0 = W / 2, (top + bottom) / 2 - 4.1 * scale
    tones = ("#a1c6bb", "#79aba5", "#4a8984", "#23625e")
    for i in range(10):
        for j in range(10):
            raised = 3 <= i < 7 and 3 <= j < 7
            x = x0 + (i - j) * scale
            y = y0 + (i + j) * scale * 0.44
            if raised:
                rule(c, x, y, x, y - 1.1 * scale, "#91aaa5")
                y -= 1.1 * scale
            tile = c.beginPath()
            tile.moveTo(x, H - y)
            for dx, dy in ((0.95, 0.42), (0, 0.84), (-0.95, 0.42)):
                tile.lineTo(x + dx * scale, H - y - dy * scale)
            tile.close()
            tone = (
                ("#e07e44" if i % 2 else ACCENT)
                if raised
                else tones[(i // 2 + j // 3) % 4]
            )
            c.setFillColor(HexColor(tone))
            c.drawPath(tile, fill=1, stroke=0)


def cover(c, book):
    rect(c, 0, 0, W, H, "#f3f5ee")
    rect(c, 0, 0, 12, H, TEAL)
    txt(c, LEFT, 49, book.get("collection", "技术读本"), 12, BOLD, TEAL)
    rule(c, LEFT, 82, RIGHT, 82, TEAL)
    title_lines = book.get("cover_lines") or wrap(book["title"], WIDTH, 34, BOLD)
    lines_at(c, LEFT, 120, title_lines, 34, 48, BOLD, DARK)
    y = 139 + len(title_lines) * 48
    lines = wrap(book["subtitle"], WIDTH - 4, 15.5)
    lines_at(c, LEFT, y, lines, 15.5, 24, FONT, MUTED)
    y += len(lines) * 24 + 26
    if book.get("cover_note"):
        ls = wrap(book["cover_note"], WIDTH - 8, 11.6)
        lines_at(c, LEFT, y, ls, 11.6, 19, FONT, INK)
        y += len(ls) * 19 + 32
    if book.get("provenance"):
        txt(c, LEFT, y, "关于材料", 10.1, BOLD, TEAL)
        ls = wrap(book["provenance"], WIDTH - 10, 10.5)
        lines_at(c, LEFT, y + 20, ls, 10.5, 16.5, FONT, MUTED)
        y += 20 + len(ls) * 16.5 + 10
    stages = book.get("cover_stages", [])
    if y > H - 145 or (stages and y > H - 185):
        raise ValueError("Shorten the cover notes or subtitle")
    cover_pattern(c, y, H - (196 if stages else 100))
    if stages:
        y = H - 180
        bw = WIDTH / len(stages)
        for i, s in enumerate(stages):
            if len(wrap(s, bw - 6, 10.5, BOLD)) > 5:
                raise ValueError("Shorten the cover stage labels")
            rect(
                c,
                LEFT + i * bw,
                y,
                bw - 2,
                4,
                [TEAL, "#3e8580", "#87a99a", ACCENT][i % 4],
            )
            lines_at(
                c,
                LEFT + i * bw,
                y + 10,
                wrap(s, bw - 6, 10.5, BOLD),
                10.5,
                15,
                BOLD,
                DARK,
            )
    rule(c, LEFT, H - 84, RIGHT, H - 84)
    txt(c, LEFT, H - 67, book["group"], 10.7, BOLD, DARK)
    txt(c, LEFT, H - 46, book["period"], 10.3, FONT, MUTED)
    c.linkRect("", "contents0", (LEFT, H - 360, RIGHT, H - 90), thickness=0)
    c.showPage()


def wrap_url(url, size):
    """Keep every URL character when splitting a long address across lines."""
    line = []
    width = 0
    for ch in url:
        advance = length(ch, FONT, size)
        if line and width + advance > WIDTH:
            yield "".join(line)
            line, width = [], 0
        line.append(ch)
        width += advance
    if line:
        yield "".join(line)


def draw_chat_links(c, book, urls, remotes, first_page):
    """Print exact addresses and add a browser action only for a web URL."""
    title = LINK_TITLE
    size, leading = 10, 15
    page = first_page
    anchor = "guide-links"
    c.bookmarkPage(anchor)
    c.addOutlineEntry(title, anchor)
    decorate(c, book, page, "附录", title)
    txt(c, LEFT, 52, title, 23, BOLD, DARK)
    y = 98
    clickable = set(urls)
    for url in [*urls, *remotes]:
        top = y
        for line in wrap_url(url, size):
            if y + leading > H - 50:
                if y > top and url in clickable:
                    c.linkURL(url, (LEFT, H - y, RIGHT, H - top), thickness=0)
                c.showPage()
                page += 1
                decorate(c, book, page, "附录", title)
                top = y = 52
            txt(c, LEFT, y, line, size, FONT, TEAL if url in clickable else INK)
            y += leading
        if url in clickable:
            c.linkURL(url, (LEFT, H - y, RIGHT, H - top), thickness=0)
        rule(c, LEFT, y + 2, RIGHT, y + 2)
        y += 12
    c.showPage()
    return page - first_page + 1


def contents_groups(chapters, byid):
    """Measure wrapped titles, questions and part headings, including page restarts."""
    groups, group = [], []
    used = 0
    for ch in chapters:
        part = byid.get(ch["id"])
        base = 10 + len(wrap(ch["title"], WIDTH - 73, 12.7, BOLD)) * 16
        if ch.get("question"):
            base += 3 + len(wrap(ch["question"], WIDTH - 53, 9.45)) * 13
        if base + (21 if part else 0) > H - 175:
            raise ValueError("Shorten the contents entry")
        heading = 21 if part and (not group or byid.get(group[-1]["id"]) != part) else 0
        if group and used + base + heading > H - 175:
            groups.append(group)
            group, used = [], 0
            heading = 21 if part else 0
        group.append(ch)
        used += base + heading
    if group:
        groups.append(group)
    return groups


def guide_pages(book, key):
    pages = []
    y = 98
    for entry in book.get(key, []):
        title, detail = guide_fields(entry, key)
        heading = wrap(title, WIDTH - 22, 12, BOLD)
        lines = wrap(detail, WIDTH, 10.45) if detail else []
        h = 16 * len(heading) + 16 * len(lines) + 40
        if h > H - 151 or len(entry["chapters"]) > int(WIDTH // 51):
            raise ValueError(f"Split long {key} entries")
        if not pages or y + h > H - 52:
            pages.append([])
            y = 98
        pages[-1].append((entry, heading, lines, y))
        y += h
    return pages


def draw_guide(c, book, key, pages, first, starts):
    title = TITLES[key]
    for n, page in enumerate(pages, first):
        if n == first:
            c.bookmarkPage("guide-" + key)
            c.addOutlineEntry(title, "guide-" + key)
        decorate(c, book, n, "导读", title)
        txt(c, LEFT, 50, title, 22, BOLD, DARK)
        for entry, head, desc, y in page:
            rule(c, LEFT, y - 6, RIGHT, y - 6)
            lines_at(c, LEFT, y, head, 12, 16, BOLD, TEAL if entry.get("url") else DARK)
            if entry.get("url"):
                txt(c, RIGHT - 13, y, "↗", 11, FONT, TEAL)
                c.linkURL(
                    entry["url"],
                    (LEFT, H - y - 16 * len(head), RIGHT, H - y + 3),
                    thickness=0,
                )
            y += len(head) * 16 + 4
            lines_at(c, LEFT, y, desc, 10.45, 16, FONT, INK)
            y += len(desc) * 16 + 5
            for j, cid in enumerate(entry["chapters"]):
                x = LEFT + 51 * j
                txt(c, x, y, f"第 {starts[cid]} 页", 9.35, BOLD, TEAL)
                c.linkRect("", cid, (x, H - y - 14, x + 48, H - y + 4), thickness=0)
        c.showPage()


def build(book, path, source=None):
    excluded = reader_exclusions(source if source is not None else book)
    book = prepare_reader(book, source)
    chapters = book["chapters"]
    if not chapters or len({ch["id"] for ch in chapters}) != len(chapters):
        raise ValueError("Expected chapters with unique IDs")
    if any(
        ch["id"].startswith(("contents", "guide-")) or ch["id"] == "cover"
        for ch in chapters
    ):
        raise ValueError("Reserved chapter ID")
    sections = book.get("parts", [])
    byid = {id_: part["title"] for part in sections for id_ in part["chapters"]}
    chpages = [paginate(elements(ch, i)) for i, ch in enumerate(chapters, 1)]
    groups = contents_groups(chapters, byid)
    guides = {key: guide_pages(book, key) for key in FRONT + BACK if book.get(key)}
    if source is not None:
        urls = reader_links(source)
        remotes = reader_remotes(source)
    else:
        urls = book.get("chat_links", [])
        if not isinstance(urls, list) or any(
            not isinstance(url, str) or urlparse(url).scheme not in ("http", "https")
            for url in urls
        ):
            raise ValueError("chat_links must contain HTTP(S) addresses")
        urls = list(
            dict.fromkeys(
                safe for url in urls if (safe := reader_url(url, excluded)) is not None
            )
        )
        remotes = book.get("chat_remotes", [])
        if not isinstance(remotes, list) or any(
            not isinstance(remote, str) for remote in remotes
        ):
            raise ValueError("chat_remotes must be a list of Git clone addresses")
        remotes = list(
            dict.fromkeys(
                remote for remote in remotes if is_reader_remote(remote, excluded)
            )
        )
    shortcuts = {key: TITLES[key] for key in guides}
    if urls or remotes:
        shortcuts["links"] = LINK_TITLE
    # Keep the original spacing when possible. In a full row the labels
    # have different widths, so distribute just the space between them.
    shortcut_widths = [84] * len(shortcuts)
    if sum(shortcut_widths) > WIDTH:
        widths = [length(label, BOLD, 9.5) for label in shortcuts.values()]
        gap = (WIDTH - sum(widths)) / len(widths)
        if gap < 4:
            raise ValueError("Contents shortcuts do not fit")
        shortcut_widths = [width + gap for width in widths]
    front_pages = sum(len(guides.get(key, [])) for key in FRONT)
    starts = {}
    cur = 2 + len(groups) + front_pages
    for ch, pages in zip(chapters, chpages):
        starts[ch["id"]] = cur
        cur += len(pages)
    c = Canvas(str(path), pagesize=(W, H), pageCompression=1)
    c.setCreator("Codex · 技术读本")
    c.setTitle(book["title"])
    c.setSubject(book["subtitle"])
    c.setAuthor(book.get("author", "技术读本"))
    c.bookmarkPage("cover")
    cover(c, book)
    for gi, group in enumerate(groups):
        c.bookmarkPage("contents" + str(gi))
        c.addOutlineEntry("目录" if not gi else "目录（续）", "contents" + str(gi))
        decorate(c, book, gi + 2, "目录", "点击章节标题可跳转")
        txt(c, LEFT, 50, "目录", 23, BOLD, DARK)
        cur = 91
        last = None
        for ch in group:
            part = byid.get(ch["id"], "")
            if part and part != last:
                txt(c, LEFT, cur, part, 10.1, BOLD, TEAL)
                cur += 21
            last = part
            index = chapters.index(ch) + 1
            txt(c, LEFT, cur + 1, f"{index:02d}", 10, "Helvetica", ACCENT)
            ls = wrap(ch["title"], WIDTH - 73, 12.7, BOLD)
            lines_at(c, LEFT + 29, cur - 2, ls, 12.7, 16, BOLD, DARK)
            pg = str(starts[ch["id"]])
            txt(c, RIGHT - length(pg, METRIC, 10.4), cur + 1, pg, 10.4, METRIC, MUTED)
            end = cur + len(ls) * 16 + 7
            if ch.get("question"):
                qlines = wrap(ch["question"], WIDTH - 53, 9.45)
                lines_at(c, LEFT + 29, end - 4, qlines, 9.45, 13, FONT, MUTED)
                end += len(qlines) * 13 + 3
            c.linkRect(
                "",
                ch["id"],
                (LEFT, H - end, RIGHT, H - cur + 3),
                relative=0,
                thickness=0,
            )
            rule(c, LEFT + 29, end - 4, RIGHT, end - 4)
            cur = end + 3
        if cur > H - 80:
            raise ValueError("Contents page overflow")
        x = LEFT
        for (key, label), width in zip(shortcuts.items(), shortcut_widths):
            txt(c, x, H - 67, label, 9.5, BOLD, TEAL)
            c.linkRect("", "guide-" + key, (x, 51, x + width - 4, 73), thickness=0)
            x += width
        c.showPage()
    first = 2 + len(groups)
    for key in FRONT:
        items = guides.get(key, [])
        draw_guide(c, book, key, items, first, starts)
        first += len(items)
    for idx, (ch, pages) in enumerate(zip(chapters, chpages), 1):
        for offset, blocks in enumerate(pages):
            if not offset:
                c.bookmarkPage(ch["id"])
                c.addOutlineEntry(f'{idx:02d}  {ch["title"]}', ch["id"])
            decorate(
                c,
                book,
                starts[ch["id"]] + offset,
                byid.get(ch["id"], "技术读本"),
                ch["title"],
            )
            y = 52
            for b in blocks:
                b.draw(c, y)
                y += b.height
            c.showPage()
    pages = front_pages + sum(map(len, chpages)) + len(groups) + 1
    for key in BACK:
        items = guides.get(key, [])
        draw_guide(c, book, key, items, pages + 1, starts)
        pages += len(items)
    if urls or remotes:
        pages += draw_chat_links(c, book, urls, remotes, pages + 1)
    c.save()
    return {
        "pages": pages,
        "starts": starts,
        "chapters": {c["id"]: len(p) for c, p in zip(chapters, chpages)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--book", required=True, type=Path)
    p.add_argument("--pdf", required=True, type=Path)
    p.add_argument(
        "--source", type=Path, help="WeChat source JSON for the original resource links"
    )
    p.add_argument("--pages", type=Path)
    args = p.parse_args()
    register_fonts()
    book = json.loads(args.book.read_text(encoding="utf8"))
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.pdf.parent) as d:
        temp = Path(d) / "reader.pdf"
        source = (
            json.loads(args.source.read_text(encoding="utf8")) if args.source else None
        )
        pages = build(book, temp, source)
        temp.replace(args.pdf)
    if args.pages:
        args.pages.write_text(
            json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    main()
