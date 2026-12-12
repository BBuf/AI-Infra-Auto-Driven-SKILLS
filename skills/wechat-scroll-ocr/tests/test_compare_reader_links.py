"""Offline checks against synthetic links and optional, temporary PDF fixtures."""

import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from compare_reader_links import compare

PULL = "https://github.com/example/kernel/pull/3?diff=split#discussion_r8"
SHARE = PULL.replace("diff=split", "utm_source=a&diff=split&fbclid=b")
PRIVATE = "https://docs.example.org/draft"
SOURCE = {
    "reader_excluded_links": [PRIVATE],
    "rows": [{"text": "synthetic private message"}],
}


class LinkComparison(unittest.TestCase):
    def test_deduplicate_and_filter_both_editions(self):
        hidden = [
            PRIVATE,
            "https://docs.example.org/object?X-Amz-Signature=synthetic",
            "https://repo.internal/a",
            "https://meet.google.com/abc-defg-hij",
            "mailto:example@example.org",
        ]
        old = [(1, SHARE), (2, PULL)] + [(3, url) for url in hidden]
        new = [(5, PULL), (6, PRIVATE)]
        summary, missing = compare(old, new, SOURCE)
        self.assertEqual(missing, {})
        self.assertEqual(summary["previous_count"], 1)
        self.assertEqual(summary["current_count"], 1)

    def test_different_query_and_fragment_do_not_replace_a_missing_link(self):
        old = [(4, PULL), (1, SHARE), (1, SHARE)]
        new = [(1, PULL.replace("split", "unified")), (2, PULL.split("#")[0])]
        summary, missing = compare(old, new, SOURCE)
        self.assertEqual(missing, {PULL: {1, 4}})
        self.assertEqual(summary["missing_count"], 1)
        self.assertEqual(summary["previous_pages"], [1, 4])


def write_pdf(path, pages):
    from pypdf import PdfWriter
    from pypdf.annotations import Link

    writer = PdfWriter()
    for i, urls in enumerate(pages):
        writer.add_blank_page(width=200, height=200)
        for j, url in enumerate(urls):
            rect = (10, 10 + 20 * j, 100, 25 + 20 * j)
            writer.add_annotation(i, Link(rect=rect, url=url))
    writer.add_annotation(0, Link(rect=(10, 150, 100, 170), target_page_index=0))
    writer.write(path)


@unittest.skipUnless(find_spec("pypdf"), "PDF annotation checks require pypdf")
class PdfComparison(unittest.TestCase):
    def test_cli_reports_only_counts_and_previous_page_numbers(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.json"
            source.write_text(json.dumps(SOURCE), encoding="utf-8")
            old, new = Path(tmp) / "old.pdf", Path(tmp) / "new.pdf"
            write_pdf(old, [[PRIVATE], [SHARE, PULL], [PULL]])
            command = [
                sys.executable,
                SCRIPTS / "compare_reader_links.py",
                "--previous",
                old,
                "--current",
                new,
                "--source",
                source,
            ]
            for pages, status in (([[PULL]], 0), ([[]], 1)):
                with self.subTest(status=status):
                    write_pdf(new, pages)
                    result = subprocess.run(command, capture_output=True, text=True)
                    self.assertEqual(result.returncode, status)
                    self.assertEqual(result.stderr, "")
                    self.assertEqual(
                        json.loads(result.stdout),
                        {
                            "previous_count": 1,
                            "current_count": 1 - status,
                            "missing_count": status,
                            "previous_pages": [2, 3] if status else [],
                        },
                    )
            new.write_bytes(b"private malformed PDF")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("private", result.stderr)
            self.assertNotIn(tmp, result.stderr)


if __name__ == "__main__":
    unittest.main()
