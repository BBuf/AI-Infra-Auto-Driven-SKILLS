#!/usr/bin/env python3
"""Verify a technical reader against its manuscript, corpus and private evidence map."""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from chat_links import (
    reader_links,
    reader_remotes,
)
from reader_guide import BACK, FRONT, LINK_TITLE, TITLES, guide_fields, prepare_reader
from report_workflow import atomic_json, hash_file, json_file, json_hash, json_lines


def norm(value):
    if not isinstance(value, str):
        raise ValueError("Expected text")
    return "".join(unicodedata.normalize("NFC", value).split())


def array_file(path, key):
    if path.suffix.lower() == ".jsonl":
        return json_lines(path)
    data = json_file(path)
    return data[key] if isinstance(data, dict) else data


def unique_ids(items, key="id"):
    result = {}
    for entry in items:
        value = entry.get(key)
        if not isinstance(value, str) or not value.strip() or value in result:
            raise ValueError(f"Missing or repeated {key}: {value}")
        result[value] = entry
    return result


def references(entry, key, eligible, required=True):
    refs = entry.get(key, [])
    if (
        not isinstance(refs, list)
        or (required and not refs)
        or len(refs) != len(set(refs))
        or any(ref not in eligible for ref in refs)
    ):
        raise ValueError(
            f"Unknown, duplicated or missing {key} in {entry.get('id', entry.get('title','entry'))}"
        )
    return refs


def chapter_fields(ch):
    yield ch["title"]
    yield ch["lead"]
    for block in ch["blocks"]:
        kind = block["type"]
        if kind in ("h2", "p", "code"):
            yield block["text"]
        elif kind == "steps":
            yield block["title"]
            yield from block["steps"]
            yield block["caption"]
        elif kind == "box":
            yield block["title"]
            yield block["text"]
        elif kind in ("table", "flow"):
            head = block["headers"]
            if not head or any(len(row) != len(head) for row in block["rows"]):
                raise ValueError("Invalid table in " + ch["id"])
            for row in [head, *block["rows"]]:
                yield from row
        else:
            raise ValueError(f"Unrecognized reader block: {kind}")
        if block.get("timeline"):
            yield from timeline_labels(block["timeline"])
    for item in ch.get("sources", []):
        yield item["title"]


def timeline_labels(diagram):
    yield diagram["title"]
    for lane in diagram["lanes"]:
        yield lane["name"]
        for segment in lane["segments"]:
            yield segment["label"]
    yield from (str(tick) for tick in diagram["ticks"])
    yield diagram["unit"]


def structure(source, book, concept_list, mapping, inventory):
    rows = unique_ids(source["rows"])
    if not rows:
        raise ValueError("No source messages")
    if source.get("capture", {}).get("rowsDigest") not in (
        None,
        json_hash(source["rows"]),
    ):
        raise ValueError("Source records differ from the saved capture")
    chapters = unique_ids(book["chapters"])
    if not chapters:
        raise ValueError("No chapters")
    headings = defaultdict(set)
    for cid, ch in chapters.items():
        references(ch, "evidence", rows)
        if not ch["blocks"] or not all(norm(x) for x in (ch["title"], ch["lead"])):
            raise ValueError("Chapter has no substantive manuscript: " + cid)
        headings[ch["title"]].add(cid)
        headings[cid].add(cid)
        for block in ch["blocks"]:
            if block["type"] == "h2":
                headings[block["text"]].add(cid)
            if block["type"] == "box":
                headings[block["title"]].add(cid)
    concepts = unique_ids(concept_list)
    if not concepts:
        raise ValueError("No knowledge points in the evidence map")
    concept_counts = Counter()
    for ident, c in concepts.items():
        if not norm(c["title"]):
            raise ValueError("Missing concept title: " + ident)
        references(c, "refs", rows)
        owners = headings[c["heading"]]
        if c.get("chapter"):
            owners = owners.intersection([c["chapter"]])
        if len(owners) != 1:
            raise ValueError("Missing or ambiguous book section for " + ident)
        concept_counts[next(iter(owners))] += 1
    missing = set(chapters) - set(concept_counts)
    if missing:
        raise ValueError(
            "Chapters without knowledge-point evidence: " + ", ".join(sorted(missing))
        )
    dispositions = Counter()
    if mapping is not None:
        labels = unique_ids(mapping)
        if set(labels) != set(rows):
            raise ValueError(
                f"Row ledger differs from the corpus ({len(set(rows)-set(labels))} missing, {len(set(labels)-set(rows))} extra)"
            )
        for r in labels.values():
            status = r["disposition"]
            if status not in (
                "covered",
                "supporting",
                "nontechnical",
                "unreadable",
                "unclassified",
            ):
                raise ValueError("Unknown row disposition: " + str(status))
            references(
                r, "concepts", concepts, required=status in ("covered", "supporting")
            )
            if status not in ("covered", "supporting") and not norm(
                r.get("reason", "")
            ):
                raise ValueError("Missing reason for " + r["id"])
            dispositions[status] += 1
    topic_total = len(source.get("topics", []))
    if inventory is not None:
        # Repeated titles from separate months remain separate catalog entries.
        source_titles = Counter(t["title"] for t in source.get("topics", []))
        if Counter(t["title"] for t in inventory) != source_titles:
            raise ValueError(
                "Topic inventory does not exactly match the source catalog"
            )
        for item in inventory:
            references(item, "concepts", concepts)
    return dict(
        records=len(rows),
        chapters=len(chapters),
        concepts=len(concepts),
        cited_records=len({r for c in concepts.values() for r in c["refs"]}),
        concepts_by_chapter=dict(concept_counts),
        corpus_sha256=json_hash(source["rows"]),
        source_topics=topic_total,
        inventory_reviewed=len(inventory) if inventory is not None else None,
        row_dispositions=dict(dispositions) if mapping is not None else None,
    )


def command(*args):
    p = subprocess.run(list(map(str, args)), capture_output=True)
    if p.returncode:
        raise ValueError(
            p.stderr.decode("utf-8", "replace")[:300] or "Failed: " + str(args[0])
        )
    return p.stdout


def render_pages(pdf, total):
    # Stream the actual grayscale pixels; no second set of page PNGs is saved.
    with subprocess.Popen(
        ["pdftoppm", "-gray", "-r", "32", str(pdf)], stdout=subprocess.PIPE
    ) as p:
        count = 0
        while header := p.stdout.readline():
            dims = p.stdout.readline()
            while dims.startswith(b"#"):
                dims = p.stdout.readline()
            width, height = map(int, dims.split())
            if header.strip() != b"P5" or p.stdout.readline().strip() != b"255":
                raise ValueError("Unexpected Poppler image stream")
            data = p.stdout.read(width * height)
            if len(data) != width * height or max(data) - min(data) < 12:
                raise ValueError(f"Blank or incomplete rendered page {count+1}")
            count += 1
        if p.wait() or count != total:
            raise ValueError("Incomplete PDF render")


def independent_geometry(pdf):
    xml = ET.fromstring(command("pdftotext", "-bbox", "-enc", "UTF-8", pdf, "-"))
    pages = xml.findall(".//{*}page")
    for n, page in enumerate(pages, 1):
        w, h = float(page.attrib["width"]), float(page.attrib["height"])
        words = page.findall(".//{*}word")
        if not words:
            raise ValueError(f"No searchable text on page {n}")
        for word in words:
            a = word.attrib
            if (
                float(a["xMin"]) < -1
                or float(a["yMin"]) < -1
                or float(a["xMax"]) > w + 1
                or float(a["yMax"]) > h + 1
            ):
                raise ValueError(f"Text outside the page boundary on page {n}")
    return len(pages)


def navigation(reader):
    """Resolve page objects, rejecting invalid destinations and unexpected actions."""
    page_for = {p.indirect_reference.idnum: i for i, p in enumerate(reader.pages)}
    internal, external = defaultdict(list), defaultdict(list)
    for i, page in enumerate(reader.pages):
        for ref in page.get("/Annots", []):
            obj = ref.get_object()
            x, y, xx, yy = map(float, obj["/Rect"])
            if obj.get("/Subtype") != "/Link" or not (
                0 <= x < xx <= page.mediabox.width
                and 0 <= y < yy <= page.mediabox.height
            ):
                raise ValueError(f"Invalid reader annotation on page {i+1}")
            if "/Dest" in obj and "/A" not in obj:
                target = page_for.get(getattr(obj["/Dest"][0], "idnum", None))
                if target is None:
                    raise ValueError(f"Invalid internal link on page {i+1}")
                internal[i].append(target)
            elif obj.get("/A", {}).get("/S") == "/URI":
                external[i].append(str(obj["/A"]["/URI"]))
            else:
                raise ValueError(f"Unsupported reader action on page {i+1}")
    return internal, external


def check_manuscript(book, pages, starts, bookmarks, internal, external, has_links):
    """Independently reconstruct the reader's visible manuscript and page furniture."""
    chapters = book["chapters"]
    cover = [
        book.get("collection", "技术读本"),
        *book.get("cover_lines", [book["title"]]),
        book["subtitle"],
        book.get("cover_note", ""),
        *(["关于材料", book["provenance"]] if book.get("provenance") else []),
        *book.get("cover_stages", []),
        book["group"],
        book["period"],
    ]

    def equal(expected, actual, where):
        wanted = norm("".join(expected))
        if wanted != actual:
            at = next(
                (n for n, (x, y) in enumerate(zip(wanted, actual)) if x != y),
                min(len(wanted), len(actual)),
            )
            raise ValueError(
                f"PDF text differs from {where} at {at}: {wanted[at:at+20]!r} / {actual[at:at+20]!r}"
            )

    equal(cover, pages[0], "cover")
    running = book.get("running_title", book["title"])
    parts = {
        key: part["title"] for part in book.get("parts", []) for key in part["chapters"]
    }
    if (
        len(starts) != len(chapters)
        or not starts
        or starts != sorted(set(starts))
        or starts[-1] >= len(pages)
    ):
        raise ValueError("Chapter bookmarks do not match the table of contents")

    def location(title):
        matches = [i for i, label in bookmarks if label == norm(title)]
        if len(matches) != 1:
            raise ValueError("Missing or duplicated guide bookmark")
        return matches[0]

    guides = {key: location(TITLES[key]) for key in FRONT + BACK if book.get(key)}
    front = [guides[k] for k in FRONT if k in guides] + [starts[0]]
    back = [guides[k] for k in BACK if k in guides] + [len(pages)]
    if (
        front[0] < 2
        or back[0] <= starts[-1]
        or front + back != sorted(set(front + back))
    ):
        raise ValueError("Unexpected guide order")
    shortcuts = [TITLES[key] for key in guides] + ([LINK_TITLE] if has_links else [])
    jump = [location(label) for label in shortcuts]
    if internal[0] != [1] or external[0]:
        raise ValueError("Invalid cover links")
    cursor = 0
    for i in range(1, front[0]):
        expected = [running, "目录", "点击章节标题可跳转", str(i + 1), "目录"]
        n = len(internal[i]) - len(jump)
        if n <= 0 or internal[i] != starts[cursor : cursor + n] + jump or external[i]:
            raise ValueError("Wrong table of contents destination")
        previous = None
        for idx in range(cursor, cursor + n):
            ch = chapters[idx]
            part = parts.get(ch["id"], "")
            if part and part != previous:
                expected.append(part)
            previous = part
            expected.extend(
                [
                    f"{idx+1:02d}",
                    ch["title"],
                    str(starts[idx] + 1),
                    ch.get("question", ""),
                ]
            )
        equal(expected + shortcuts, pages[i], f"contents page {i+1}")
        cursor += n
    if cursor != len(chapters):
        raise ValueError("Incomplete table of contents")
    page_by_id = {ch["id"]: n for ch, n in zip(chapters, starts)}
    for key, start in guides.items():
        bounds = front if key in FRONT else back
        stop = bounds[bounds.index(start) + 1]
        entries = iter(book[key])
        title = TITLES[key]
        for i in range(start, stop):
            expected = [running, "导读", title, "目录", str(i + 1), title]
            targets = [1]
            links = []
            while len(targets) < len(internal[i]):
                entry = next(entries, None)
                if not entry:
                    raise ValueError("Unexpected guide entry")
                label, detail = guide_fields(entry, key)
                expected.append(label)
                if entry.get("url"):
                    expected.append("↗")
                    links.append(entry["url"])
                expected.append(detail)
                for cid in entry["chapters"]:
                    targets.append(page_by_id[cid])
                    expected.append(f"第{targets[-1]+1}页")
            if len(targets) == 1 or internal[i] != targets or external[i] != links:
                raise ValueError(f"Wrong guide links on page {i+1}")
            equal(expected, pages[i], f"guide page {i+1}")
        if next(entries, None) is not None:
            raise ValueError("Missing guide entries")
    count = 0
    for idx, ch in enumerate(chapters):
        start = starts[idx]
        end = starts[idx + 1] if idx + 1 < len(starts) else back[0]
        part = parts.get(ch["id"], "技术读本")
        part = part if len(part) <= 22 else part[:21] + "…"
        content = []
        for j in range(start, end):
            if internal[j] != [1]:
                raise ValueError("Wrong chapter return link")
            prefix = norm(running + part + ch["title"] + "目录" + str(j + 1))
            if not pages[j].startswith(prefix):
                raise ValueError(f"Unexpected page header on {j+1}")
            content.append(pages[j][len(prefix) :])
        expected = [f"第 {idx+1:02d} 章", ch["title"], ch["lead"]]
        for block in ch["blocks"]:
            kind = block["type"]
            if kind in ("p", "h2"):
                expected.append(block["text"])
            elif kind == "steps":
                expected.extend([block["title"], *block["steps"], block["caption"]])
            elif kind == "code":
                expected.extend(["演算", block["text"]])
            elif kind == "box":
                expected.extend([block["title"], block["text"]])
            elif kind in ("table", "flow"):
                for row in [block["headers"], *block["rows"]]:
                    expected.extend(row)
            else:
                raise ValueError("Unknown manuscript block: " + kind)
            if block.get("timeline"):
                expected.extend(timeline_labels(block["timeline"]))
        sources = ch.get("sources", [])
        if sources:
            expected.append("延伸阅读")
        for source in sources:
            expected.extend(["↗", source["title"]])
        if [item["url"] for item in sources] != [
            url for i in range(start, end) for url in external[i]
        ]:
            raise ValueError("Chapter source targets differ from manuscript order")
        equal(expected, "".join(content), ch["id"])
        count += sum(1 for s in chapter_fields(ch) if norm(s))
    return count


def uri_annotations(page):
    for ref in page.get("/Annots", []):
        obj = ref.get_object()
        action = obj.get("/A", {})
        if action.get("/S") == "/URI" and obj.get("/Subtype") == "/Link":
            yield str(action["/URI"]), obj["/Rect"]


def verify_link_appendix(reader, pages, bookmarks, running, urls, remotes):
    """Check visible URL text and every clickable target, including continued entries."""
    title = LINK_TITLE
    expected = urls + remotes
    starts = [n for n, label in bookmarks if label == title]
    if not expected:
        if starts:
            raise ValueError("A chat-link appendix has no corresponding source URLs")
        return len(pages)
    if len(starts) != 1:
        raise ValueError("Missing or duplicate chat-link appendix for the source URLs")
    start = starts[0]
    if not 0 < start < len(pages):
        raise ValueError("Chat-link appendix bookmark points outside the reader")
    entry, offset = 0, 0
    for i in range(start, len(pages)):
        prefix = "".join(
            (
                running
                + "附录"
                + title
                + "目录"
                + str(i + 1)
                + (title if i == start else "")
            ).split()
        )
        compact = "".join(pages[i].split())
        if not compact.startswith(prefix):
            raise ValueError(f"Unexpected chat-link appendix header on page {i+1}")
        body = compact[len(prefix) :]
        if not body:
            raise ValueError(f"Empty chat-link appendix page {i+1}")
        targets = []
        while body:
            if entry >= len(expected):
                raise ValueError("Unexpected text after the last chat URL")
            url = expected[entry]
            suffix = url[offset:]
            size = min(len(suffix), len(body))
            if suffix[:size] != body[:size]:
                raise ValueError(
                    f"Displayed chat URL differs from the source on page {i+1}"
                )
            if entry < len(urls):
                targets.append(url)
            body = body[size:]
            offset += size
            if size == len(suffix):
                entry, offset = entry + 1, 0
        page = reader.pages[i]
        actual = []
        for url, rect in uri_annotations(page):
            x0, y0, x1, y1 = map(float, rect)
            if not (
                0 <= x0 < x1 <= page.mediabox.width
                and 0 <= y0 < y1 <= page.mediabox.height
            ):
                raise ValueError(f"Unusable clickable chat URL on page {i+1}")
            actual.append((-y1, url))
        if targets != [url for _, url in sorted(actual)]:
            raise ValueError(
                f"Chat-link targets differ from printed addresses on page {i+1}"
            )
    if entry != len(expected) or offset:
        raise ValueError("The PDF omitted chat URL text from the source")
    return start


def raster_keys(image):
    from PIL import ImageOps

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return (rgb.size, hashlib.sha256(rgb.tobytes()).hexdigest())


def verify_media(reader, source, source_audit, illustrations, evidence_hashes):
    from PIL import Image

    registered = set()
    for row in source["rows"]:
        for asset in row.get("images", []):
            if isinstance(asset, dict) and asset.get("sha256"):
                registered.add(asset["sha256"])
    raw_keys = set()
    if source_audit:
        for item in json_file(source_audit).get("images", []):
            if (
                item.get("sha256") in registered
                and item.get("pixels")
                and item.get("pixel_sha256")
            ):
                raw_keys.add((tuple(item["pixels"]), item["pixel_sha256"]))
    observed = {}
    for page in reader.pages:
        for im in page.images:
            key = getattr(im, "indirect_reference", None)
            key = (
                (key.idnum, key.generation)
                if key is not None
                else (im.name, hashlib.sha256(im.data).hexdigest())
            )
            if key not in observed:
                observed[key] = raster_keys(im.image)
    if not observed:
        return 0
    authorized = set()
    if illustrations:
        for item in array_file(illustrations, "illustrations"):
            if not norm(item.get("purpose", "")):
                raise ValueError("Illustration has no declared purpose")
            path = Path(item["path"])
            if not path.is_absolute():
                path = illustrations.parent / path
            sha = hash_file(path)
            if sha != item["sha256"] or sha in registered or sha in evidence_hashes:
                raise ValueError(
                    "Undeclared illustration or a source image: " + str(path)
                )
            with Image.open(path) as im:
                authorized.add(raster_keys(im))
    for key in observed.values():
        if key in raw_keys or key not in authorized:
            raise ValueError(
                "PDF contains a corpus image or an unverified raster illustration"
            )
    return len(observed)


def privacy(source, book, page_texts, *, extra=()):
    text = "\n".join([*page_texts, *extra])
    terms = source.get("private_terms", [])
    if not isinstance(terms, list) or not all(
        isinstance(t, str) and t.strip() for t in terms
    ):
        raise ValueError("Expected a list of nonempty private terms")
    if source.get("group") and book.get("show_group") is not True:
        terms = [*terms, source["group"]]
    normalized = norm(text).casefold()
    if any(norm(term).casefold() in normalized for term in terms):
        raise ValueError("A private term appears in the reader")
    known = {row["id"] for row in source["rows"]}
    if any(
        x in known
        for x in re.findall(
            r"(?<![A-Za-z0-9_])(?:b[0-9]+-[A-Za-z0-9_-]+|[A-Za-z][0-9]{5,})(?![A-Za-z0-9_])",
            text,
        )
    ):
        raise ValueError("A private message ID appears in the reader")
    for row in source["rows"]:
        sender = row.get("sender", "")
        time = row.get("time", "")
        if (
            sender
            and time
            and (sender + " · " + time in text or time + " · " + sender in text)
        ):
            raise ValueError("A sender/time transcript header appears in the reader")
    # Whole natural-language messages, not isolated shared API names or formulas.
    body = norm(
        text
        + "\n"
        + "\n".join(t for ch in book["chapters"] for t in chapter_fields(ch))
    )
    for row in source["rows"]:
        raw = row.get("text", "")
        if len(raw) < 40:
            continue
        natural = (
            len(re.findall(r"[\u3400-\u9fff]", raw)) >= 16 or len(raw.split()) >= 12
        )
        if natural and norm(raw) in body:
            raise ValueError(
                "A full source message appears verbatim in the reader: " + row["id"]
            )


def verify(args, *, source_images=()):
    from pypdf import PdfReader

    source, book = json_file(args.source), json_file(args.book)
    book = prepare_reader(book, source)
    concepts = array_file(args.concepts, "concepts")
    mapping = array_file(args.mapping, "mapping") if args.mapping else None
    inventory = array_file(args.inventory, "topics") if args.inventory else None
    coverage = structure(source, book, concepts, mapping, inventory)
    reader = PdfReader(str(args.pdf))
    if reader.attachments:
        raise ValueError("Reader contains embedded files")
    total = len(reader.pages)
    geom = independent_geometry(args.pdf)
    if geom != total:
        raise ValueError("PDF page counts differ between readers")
    text = [p.extract_text(extraction_mode="plain") or "" for p in reader.pages]
    pages = [norm(x) for x in text]
    bookmarks = []
    for item in reader.outline:
        if not isinstance(item, list):
            bookmarks.append(
                (reader.get_destination_page_number(item), norm(item.title))
            )
    starts = []
    for index, chapter in enumerate(book["chapters"], 1):
        matches = [
            n
            for n, title in bookmarks
            if title == norm(f"{index:02d} {chapter['title']}")
        ]
        if len(matches) == 1:
            starts.append(matches[0])
    chat_urls = reader_links(source)
    chat_remotes = reader_remotes(source)
    manuscript_end = verify_link_appendix(
        reader,
        text,
        bookmarks,
        book.get("running_title", book["title"]),
        chat_urls,
        chat_remotes,
    )
    internal, external = navigation(reader)
    if any(internal[i] != [1] for i in range(manuscript_end, total)):
        raise ValueError("Wrong resource index return link")
    fields = check_manuscript(
        book,
        pages[:manuscript_end],
        starts,
        bookmarks,
        internal,
        external,
        manuscript_end < total,
    )
    urls = {url for i in range(manuscript_end) for url in external[i]}
    visuals = verify_media(
        reader, source, args.source_audit, args.illustrations, set(source_images)
    )
    extra = [title for _, title in bookmarks]
    extra.extend(str(v) for v in (reader.metadata or {}).values())
    for links in external.values():
        for target in links:
            extra.extend([target, unquote(target)])
    privacy(source, book, text, extra=extra)
    render_pages(args.pdf, total)
    files = {
        k: hash_file(getattr(args, k))
        for k in (
            "source",
            "book",
            "concepts",
            "mapping",
            "inventory",
            "illustrations",
            "source_audit",
            "pdf",
        )
        if getattr(args, k, None)
    }
    return dict(
        schema="wechat-technical-reader-v1",
        verified=True,
        sha256=files,
        coverage=coverage,
        pages=total,
        manuscript_fields=fields,
        source_links=len(urls),
        # Cleanup compares saved audits exactly. Keep old books' counts unchanged.
        guide_entries={
            k: len(book.get(k, []))
            for k in FRONT + BACK
            if k != "revisions" or k in book
        },
        internal_links=sum(map(len, internal.values())),
        chat_links=len(chat_urls),
        git_clone_addresses=len(chat_remotes),
        approved_raster_assets=visuals,
        checks=dict(
            manuscript_text=True,
            all_pages_rendered=True,
            page_bounds=True,
            navigation=True,
            concepts_and_sources=True,
            original_chat_links=True,
            source_media_excluded=True,
            transcript_headers_excluded=True,
        ),
    )


def common(parser):
    for name in ("source", "book", "concepts", "pdf"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("mapping", "inventory", "illustrations", "source-audit"):
        parser.add_argument("--" + name, type=Path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    v = sub.add_parser(
        "verify", help="check the source map, visible reader and all pages"
    )
    common(v)
    v.add_argument("--out", type=Path, required=True)
    review = sub.add_parser(
        "review", help="create the source-media review for a new capture"
    )
    for k in ("run", "source", "out"):
        review.add_argument("--" + k, required=True, type=Path)
    clean = sub.add_parser(
        "clean", help="release run-owned images after reader and capture reviews"
    )
    common(clean)
    for k in ("run", "audit", "review"):
        clean.add_argument("--" + k, required=True, type=Path)
    clean.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "verify":
        result = verify(args)
        atomic_json(args.out, result, create=True)
        print(
            f"Verified {result['pages']} reader pages, {result['coverage']['concepts']} knowledge points, {result['coverage']['records']} source rows"
        )
    else:
        import reader_cleanup

        if args.action == "review":
            reader_cleanup.review(args)
        else:
            reader_cleanup.clean(args, verify)


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(str(exc))
