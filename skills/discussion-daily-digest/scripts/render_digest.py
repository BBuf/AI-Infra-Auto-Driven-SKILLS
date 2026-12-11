#!/usr/bin/env python3
"""Typeset an editorial JSON digest as a local, searchable Chinese PDF."""

import argparse
import ipaddress
import json
import os
import re
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qsl, unquote, urlsplit
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
)

INK = "#183032"
TEAL = "#17665F"
MUTED = "#536667"
RULE = "#BDCEC4"
LEFT = 21 * mm
WIDTH, HEIGHT = A4
WEB = re.compile(r"(?:https?://|www\.)", re.I)
PRIVATE_SUFFIXES = (
    ".localhost",
    ".localdomain",
    ".local",
    ".internal",
    ".lan",
    ".corp",
    ".home",
    ".home.arpa",
    ".intranet",
)
SECRET_KEYS = {
    "key",
    "api_key",
    "apikey",
    "auth",
    "authorization",
    "password",
    "passwd",
    "pwd",
    "passcode",
    "sig",
    "signature",
    "token",
    "code",
    "credential",
    "secret",
    "access_key",
    "access_key_id",
    "x-amz-credential",
    "x-goog-credential",
    "sharer_shareid",
    "sharer_shareinfo",
    "sharer_shareinfo_first",
    "share_id",
    "shareredid",
    "openid",
    "pass_ticket",
    "exportkey",
}
JOIN_LINKS = {
    "meet.google.com": "/",
    "teams.microsoft.com": "/l/meetup-join/",
    "meeting.tencent.com": "/dm/",
    "zoom.us": "/j/",
    "discord.gg": "/",
    "chat.whatsapp.com": "/",
    "t.me": "/+",
    "join.slack.com": "/",
}


def public_url(value):
    """Validate only the URL syntax; an editor must also verify public visibility."""
    if (
        not isinstance(value, str)
        or not value
        or any(c.isspace() or ord(c) < 32 for c in value)
    ):
        raise ValueError("Resource URL must be a complete, space-free HTTP(S) URL")
    if any(c in value for c in '\\<>"'):
        raise ValueError("Invalid characters in resource URL")
    p = urlsplit(value)
    host = (p.hostname or "").lower().rstrip(".")
    _ = p.port
    if (
        p.scheme not in {"https", "http"}
        or p.username is not None
        or p.password is not None
    ):
        raise ValueError("Only reviewed public HTTP(S) resource URLs are supported")
    if (
        not host
        or host.endswith(PRIVATE_SUFFIXES)
        or "." not in host
        or host == "home.arpa"
    ):
        raise ValueError("Private or local resource URL")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        labels = host.encode("idna").decode("ascii").split(".")
        if any(
            not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", s) for s in labels
        ) or not re.search(r"[a-z]", labels[-1]):
            raise ValueError("Expected an ordinary public DNS name")
    else:
        if not address.is_global or address.is_multicast:
            raise ValueError("Private or reserved resource address")
    for key, _ in parse_qsl(p.query, keep_blank_values=True) + parse_qsl(
        p.fragment.rsplit("?", 1)[-1], keep_blank_values=True
    ):
        k = key.lower().replace("-", "_")
        if host == "mp.weixin.qq.com" and k == "srcid":
            raise ValueError("Resource URL contains access parameters")
        if k in SECRET_KEYS or any(
            x in k for x in ("token", "signature", "credential", "secret")
        ):
            raise ValueError("Resource URL contains access parameters")
    for domain, path in JOIN_LINKS.items():
        if (host == domain or host.endswith("." + domain)) and unquote(
            p.path
        ).startswith(path):
            raise ValueError("Invitation links are not editorial resources")
    return value


def text(record, key, *, default=None):
    val = record.get(key, default)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Expected nonempty text in {key}")
    val = val.strip()
    if any(ord(c) < 32 and c not in "\n\r\t" for c in val):
        raise ValueError(f"Unexpected control character in {key}")
    if WEB.search(val):
        raise ValueError(f"Put resource URLs in resources, not {key}")
    return val


def items(record, key, required=False):
    obj = record.get(key, None if required else [])
    if not isinstance(obj, list):
        raise ValueError(f"Expected an array in {key}")
    return obj


def font_names(given):
    if given:
        paths = [(Path(given), 0)]
    else:
        paths = [
            (Path("/System/Library/Fonts/STHeiti Light.ttc"), 1),
            (Path("/Library/Fonts/Arial Unicode.ttf"), 0),
            (Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), 0),
            (Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"), 0),
        ]
    for path, index in paths:
        if not path.is_file():
            continue
        try:
            regular = TTFont("DigestBody", str(path), subfontIndex=index)
        except TTFError:
            continue
        if not all(regular.face.charToGlyph.get(ord(ch)) for ch in "技术讨论日报"):
            continue
        pdfmetrics.registerFont(regular)
        medium = path.with_name("STHeiti Medium.ttc")
        if not given and path.name == "STHeiti Light.ttc" and medium.is_file():
            pdfmetrics.registerFont(
                TTFont("DigestHeading", str(medium), subfontIndex=index)
            )
            return "DigestBody", "DigestHeading"
        return "DigestBody", "DigestBody"
    raise ValueError(
        "Supply an embeddable Chinese TrueType font with --font (e.g. WenQuanYi Zen Hei)"
    )


def render(data, out, font_path=None):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    stamp = text(data, "date")
    if date.fromisoformat(stamp).isoformat() != stamp:
        raise ValueError("Use YYYY-MM-DD for date")
    title = text(data, "title", default="技术讨论日报")
    regular, bold = font_names(font_path)

    def style(name, size, leading, *, heading=False, color=INK, **kwargs):
        return ParagraphStyle(
            name,
            fontName=bold if heading else regular,
            fontSize=size,
            leading=leading,
            textColor=colors.HexColor(color),
            wordWrap="CJK",
            splitLongWords=True,
            alignment=TA_LEFT,
            allowWidows=False,
            allowOrphans=False,
            **kwargs,
        )

    styles = {
        "date": style(
            "date", 10, 14, heading=True, color=TEAL, spaceAfter=5, keepWithNext=True
        ),
        "title": style("title", 25, 33, heading=True, spaceAfter=15, keepWithNext=True),
        "summary": style(
            "summary", 12, 20, leftIndent=10, rightIndent=10, spaceAfter=12
        ),
        "topic": style(
            "topic",
            17,
            23,
            heading=True,
            spaceBefore=10,
            spaceAfter=7,
            keepWithNext=True,
        ),
        "body": style("body", 11, 17.7, spaceAfter=5),
        "point": style(
            "point", 10.8, 17.3, leftIndent=13, firstLineIndent=-13, spaceAfter=4
        ),
        "sub": style(
            "sub",
            10,
            15,
            heading=True,
            color=TEAL,
            spaceBefore=6,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "resource": style(
            "resource", 10, 15, color=TEAL, spaceAfter=1, keepWithNext=True
        ),
        "url": style("url", 8.7, 12, color=MUTED, spaceAfter=5),
    }
    story = []

    def para(s, key):
        rendered = (
            escape(s).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br/>")
        )
        story.append(Paragraph(rendered, styles[key]))

    para(stamp, "date")
    para(title, "title")
    if data.get("summary") is not None:
        para(text(data, "summary"), "summary")
    seen_urls = set()

    def linked_line(label, url, style_key):
        story.append(
            Paragraph(
                f"<link href={quoteattr(url)}>{escape(label)}</link>", styles[style_key]
            )
        )

    grouped = {k: [] for k in ("project", "paper", "other")}
    seen_titles = set()
    for resource in items(data, "reading"):
        if not isinstance(resource, dict) or resource.get("kind") not in grouped:
            raise ValueError("Each reading entry needs kind project, paper, or other")
        kind = resource["kind"]
        label, note = text(resource, "title"), text(resource, "note")
        url = public_url(resource["url"]) if resource.get("url") is not None else None
        # A single item can be shared several times; retain its first appearance.
        if (url and url in seen_urls) or (not url and (kind, label) in seen_titles):
            continue
        if url:
            seen_urls.add(url)
        seen_titles.add((kind, label))
        grouped[kind].append((label, note, url))
    if any(grouped.values()):
        para("资料导读", "topic")
    for kind, heading in (
        ("project", "开源项目"),
        ("paper", "论文"),
        ("other", "其他资料"),
    ):
        if grouped[kind]:
            para(heading, "sub")
        for label, note, url in grouped[kind]:
            if url:
                linked_line(label, url, "resource")
            else:
                para(label, "resource")
            para(note, "body")
            if url:
                linked_line(url, url, "url")

    topics = items(data, "topics", required=True)
    if not topics and not data.get("summary") and not any(grouped.values()):
        para("当前材料未提供可整理的技术讨论。", "body")
    for topic in topics:
        if not isinstance(topic, dict):
            raise ValueError("Expected a topic object")
        para(text(topic, "title"), "topic")
        para(text(topic, "overview"), "body")
        for body in items(topic, "paragraphs"):
            para(text({"paragraph": body}, "paragraph"), "body")
        for point in items(topic, "points", required=True):
            para("•  " + text({"point": point}, "point"), "point")
        perspectives = items(topic, "perspectives")
        if perspectives:
            para("讨论中的观点", "sub")
            for perspective in perspectives:
                para("•  " + text({"perspective": perspective}, "perspective"), "point")
        if topic.get("takeaway") is not None:
            para("话题小结", "sub")
            para(text(topic, "takeaway"), "body")
        questions = items(topic, "open_questions")
        if questions:
            para("待验证的问题", "sub")
            for question in questions:
                para("•  " + text({"question": question}, "question"), "point")
        first = True
        for resource in items(topic, "resources"):
            if not isinstance(resource, dict):
                raise ValueError("Expected a resource object with title and url")
            label, url = text(resource, "title"), public_url(resource.get("url"))
            if url in seen_urls:
                continue
            if first:
                para("延伸资料", "sub")
                first = False
            linked_line(label, url, "resource")
            linked_line(url, url, "url")
            seen_urls.add(url)
    # A final non-heading flowable also handles a report with only a title and a summary.
    story.append(Spacer(1, 1))

    def furniture(c, doc):
        c.saveState()
        c.setStrokeColor(colors.HexColor(RULE))
        c.line(LEFT, HEIGHT - 18 * mm, WIDTH - LEFT, HEIGHT - 18 * mm)
        c.line(LEFT, 17 * mm, WIDTH - LEFT, 17 * mm)
        c.setFillColor(colors.HexColor(MUTED))
        c.setFont(regular, 9)
        c.drawString(LEFT, 11 * mm, stamp)
        c.drawRightString(WIDTH - LEFT, 11 * mm, str(doc.page))
        c.restoreState()

    doc = BaseDocTemplate(
        out, pagesize=A4, title=title, author="", subject="", creator="Daily digest"
    )
    frame = Frame(
        LEFT,
        23 * mm,
        WIDTH - 2 * LEFT,
        HEIGHT - 46 * mm,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates(PageTemplate("main", [frame], onPage=furniture))
    doc.build(story)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="Editorial JSON, UTF-8")
    p.add_argument("--out", required=True, type=Path, help="New output PDF")
    p.add_argument("--font", help="Embeddable TrueType font containing Chinese")
    args = p.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.out.parent) as tmp:
            render(data, tmp, args.font)
            tmp.flush()
            os.link(tmp.name, args.out)
    except (OSError, ValueError, TypeError, TTFError) as exc:
        p.exit(1, f"{p.prog}: {exc}\n")


if __name__ == "__main__":
    main()
