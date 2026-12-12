#!/usr/bin/env python3
"""Check that a revised reader keeps the previous edition's public PDF links."""

import argparse
import json
import sys
from contextlib import redirect_stderr
from pathlib import Path

from chat_links import reader_exclusions, reader_url


def pdf_links(path):
    """Yield one-based page numbers and URI actions, including links behind titles."""
    from pypdf import PdfReader

    with path.open("rb") as stream:
        reader = PdfReader(stream)
        for number, page in enumerate(reader.pages, 1):
            for ref in page.annotations or ():
                annotation = ref.get_object()
                if annotation.get("/Subtype") != "/Link" or "/A" not in annotation:
                    continue
                # Dictionary indexing also resolves indirect action objects.
                action = annotation["/A"]
                if action.get("/S") == "/URI":
                    yield number, action["/URI"]


def link_pages(links, excluded):
    pages = {}
    for number, url in links:
        safe = reader_url(url, excluded)
        if safe is not None:
            pages.setdefault(safe, set()).add(number)
    return pages


def compare(previous, current, source):
    """Return a printable summary and a private map of missing targets to old pages."""
    excluded = reader_exclusions(source)
    old = link_pages(previous, excluded)
    new = link_pages(current, excluded)
    missing = {url: pages for url, pages in old.items() if url not in new}
    summary = {
        "previous_count": len(old),
        "current_count": len(new),
        "missing_count": len(missing),
        "previous_pages": sorted({n for pages in missing.values() for n in pages}),
    }
    return summary, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, required=True, help="Private source JSON"
    )
    args, extra = parser.parse_known_args()
    if extra:  # Do not echo stray parts of an unquoted path.
        parser.error("Unexpected arguments")
    try:
        # PDF parser diagnostics and exception text can contain private input.
        with redirect_stderr(None):
            summary, missing = compare(
                pdf_links(args.previous),
                pdf_links(args.current),
                json.loads(args.source.read_bytes()),
            )
    except ImportError:
        parser.exit(2, "PDF comparison requires pypdf.\n")
    except Exception:
        parser.exit(
            2, "Could not compare PDF links. Check both PDFs and source JSON.\n"
        )
    print(json.dumps(summary))
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(main())
