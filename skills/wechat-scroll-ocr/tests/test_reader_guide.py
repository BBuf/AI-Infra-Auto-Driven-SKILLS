"""Exercise a synthetic reader, without a client, network or recorded messages."""

import json
import shutil
import sys
import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))

from reader_guide import prepare_reader

ARTICLE = "https://example.org/guide?rev=2#address"
PROJECT = "https://example.org/sample/arrays/tree/demo/tests"
PRIVATE = "https://example.org/restricted"
GROUP = "SYNTHETIC_GROUP_ONLY"


def replay_example():
    return {
        "type": "replay",
        "title": "顺序处理示意图",
        "unit": "分钟",
        "durations": [6, 4, 5],
        "scenarios": [
            {"name": "立即", "ready": [3, 11, 17]},
            {"name": "延后", "ready": [3, 11, 17], "not_before": 7},
        ],
    }


def fixture():
    source = {
        "group": GROUP,
        "rows": [
            {
                "id": "M000001",
                "text": ARTICLE + " " + PRIVATE,
                "sender": "SYNTHETIC_WRITER",
            }
        ],
        "reader_excluded_links": [PRIVATE],
    }
    case = {
        "type": "case",
        "title": "验证最后一次访问",
        "problem": "有五个元素，每次取两个，第三次应当读几个？",
        "example": [
            {
                "type": "steps",
                "title": "沿着下标前进",
                "steps": ["下标 0 和 1", "下标 2 和 3", "下标 4"],
                "caption": "最后只余一个有效元素。",
            },
            {
                "type": "code",
                "text": "for i in range(0, 5, 2):\n    print(min(2, 5 - i))",
            },
        ],
        "reasoning": "第三次从下标四开始，剩余长度为一。",
        "check": "把长度改为六，三次都应读到两个元素。",
    }
    book = {
        "title": "从下标理解边界",
        "subtitle": "教学演算",
        "period": "示例",
        "group": GROUP,
        "chapters": [
            {
                "id": "bounds",
                "title": "边界检查",
                "lead": "为什么最后一块短一些？",
                "blocks": [case],
                "evidence": ["M000001"],
                "sources": [{"title": "数组文档", "url": ARTICLE}],
            },
            {
                "id": "test",
                "title": "边界测试",
                "lead": "同时测试奇偶长度。",
                "blocks": [{"type": "p", "text": "先查每个块实际读取的元素数。"}],
                "evidence": ["M000001"],
            },
        ],
        "routes": [
            {
                "title": "检查少读的元素",
                "text": "从边界开始，再用不同长度复测。",
                "chapters": ["bounds", "test"],
            }
        ],
        "glossary": [
            {"title": "下标", "text": "从零开始的位置编号。", "chapters": ["bounds"]}
        ],
        "projects": [
            {
                "title": "演示项目",
                "text": "运行数组测试，对照最后一次访问。",
                "chapters": ["test"],
                "url": PROJECT + "?utm_medium=sample",
            }
        ],
        "index": [{"terms": "末尾少一个元素", "chapters": ["test", "bounds"]}],
    }
    return book, source


class GuideFields(unittest.TestCase):
    def test_revision_privacy_covers_batch_ids_and_hidden_fields(self):
        from reader_audit import privacy

        book, source = fixture()
        book = prepare_reader(book, source)
        source["private_terms"] = ["restricted note"]
        source["rows"][0]["id"] = "b3-7"
        for marker in ("b3-7", GROUP, "Restricted\nnote"):
            with self.subTest(marker=marker), self.assertRaisesRegex(
                ValueError, "private"
            ):
                privacy(source, book, ["edition"], extra=[marker])
        privacy(source, {**book, "show_group": True}, [GROUP])

    def test_ordered_replay_distinguishes_startup_and_two_stalls(self):
        book, source = fixture()
        example = replay_example()
        example["scenarios"].append({"name": "乱序", "ready": [8, 16, 2]})
        book["chapters"][0]["blocks"][0]["example"].append(example)
        blocks = prepare_reader(book, source)["chapters"][0]["blocks"]
        result = next(b for b in blocks if b["type"] == "table")
        self.assertEqual(
            result["rows"],
            [
                ["立即", "3", "2", "4", "2", "22"],
                ["延后", "7", "0", "0", "0", "22"],
                ["乱序", "8", "1", "2", "2", "25"],
            ],
        )
        self.assertEqual(result["timeline"]["end"], 25)
        self.assertEqual(
            [
                [(s["start"], s["end"]) for s in lane["segments"]]
                for lane in result["timeline"]["lanes"]
            ],
            [
                [(3, 9), (11, 15), (17, 22)],
                [(7, 13), (13, 17), (17, 22)],
                [(8, 14), (16, 20), (20, 25)],
            ],
        )
        self.assertEqual(example["type"], "replay")

    def test_invalid_replay_and_restricted_labels(self):
        for change in [
            {"durations": [6, 0, 5]},
            {"scenarios": [{"name": "缺失", "ready": [2]}]},
            {"scenarios": [{"name": "负值", "ready": [2, -1, 3]}]},
            {"scenarios": [{"name": "错误", "ready": [2, 4, 6], "not_before": True}]},
            {"ticks": [0, 23]},
            {"ticks": [0, 8, 8]},
            {"title": PRIVATE},
        ]:
            book, source = fixture()
            book["chapters"][0]["blocks"].append({**replay_example(), **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare_reader(book, source)

    def test_case_expansion_does_not_rewrite_inputs(self):
        book, source = fixture()
        public = prepare_reader(book, source)
        self.assertNotIn(GROUP, json.dumps(public))
        self.assertEqual(public["projects"][0]["url"], PROJECT)
        self.assertEqual(book["group"], GROUP)
        self.assertEqual(book["chapters"][0]["blocks"][0]["type"], "case")
        self.assertEqual(public["chapters"][0]["blocks"][-1]["type"], "box")
        book["show_group"] = True
        self.assertEqual(prepare_reader(book, source)["group"], GROUP)

    def test_revision_fields_and_chapter_targets(self):
        book, source = fixture()
        revision = {
            "title": "新增奇数长度测试",
            "text": "最后一块只有一个元素。",
            "chapters": ["test"],
        }
        for invalid in (
            None,
            {},
            ["test"],
            [{**revision, "title": " "}],
            [{**revision, "text": ""}],
            [{**revision, "chapters": []}],
            [{**revision, "chapters": ["missing"]}],
            [{**revision, "chapters": ["test", "test"]}],
            [{**revision, "title": PRIVATE}],
            [{**revision, "url": ARTICLE}],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prepare_reader({**book, "revisions": invalid}, source)

    def test_invalid_routes_and_private_resources_fail_closed(self):
        for key, field, value in (
            ("routes", "chapters", ["unknown"]),
            ("projects", "url", PRIVATE + "?utm_source=test"),
            ("glossary", "text", "临时地址 " + PRIVATE),
        ):
            book, source = fixture()
            book[key][0][field] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare_reader(book, source)


@unittest.skipUnless(
    sys.platform == "darwin"
    and all(find_spec(p) for p in ("PIL", "reportlab", "pypdf"))
    and all(shutil.which(t) for t in ("pdftotext", "pdftoppm")),
    "macOS reader prerequisites",
)
class GuidePDF(unittest.TestCase):
    @contextmanager
    def render(self, book, source):
        from types import SimpleNamespace

        from render_book import build, register_fonts

        register_fonts()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(
                source=folder / "source.json",
                book=folder / "book.json",
                pdf=folder / "demo.pdf",
                concepts=folder / "concepts.json",
                mapping=None,
                inventory=None,
                illustrations=None,
                source_audit=None,
            )
            args.source.write_text(json.dumps(source))
            args.book.write_text(json.dumps(book))
            args.concepts.write_text(
                json.dumps(
                    [
                        {
                            "id": ch["id"],
                            "refs": ch["evidence"],
                            "title": ch["title"],
                            "heading": ch["id"],
                        }
                        for ch in book["chapters"]
                    ]
                )
            )
            yield args, build(book, args.pdf, source)

    def test_revisions_cannot_quote_message_ids(self):
        from reader_audit import verify

        book, source = fixture()
        book["revisions"] = [
            {"title": "新增边界检查", "text": "见 M000001", "chapters": ["bounds"]}
        ]
        with self.render(book, source) as (args, _):
            with self.assertRaisesRegex(ValueError, "private message ID"):
                verify(args)

    def test_revision_pages_and_all_contents_shortcuts(self):
        from pypdf import PdfReader, PdfWriter
        from reader_audit import verify
        from render_book import LEFT, RIGHT

        book, source = fixture()
        book["revisions"] = [
            {
                "title": f"新增长度为 {n} 的测试",
                "text": "逐块检查下标，验证最后一块的元素数。",
                "chapters": ["test", "bounds"],
            }
            for n in range(1, 13)
        ]
        with self.render(book, source) as (args, result):
            audit = verify(args)
            self.assertEqual(audit["guide_entries"]["revisions"], 12)
            reader = PdfReader(args.pdf)
            bookmarks = {
                item.title: reader.get_destination_page_number(item)
                for item in reader.outline
            }
            start = bookmarks["本版新增与修订"]
            self.assertEqual(start, 2)
            self.assertGreater(bookmarks["阅读路线"] - start, 1)
            shortcuts = reader.pages[1]["/Annots"][len(book["chapters"]) :]
            self.assertEqual(len(shortcuts), 6)
            end = LEFT
            for item in shortcuts:
                x, _, right, _ = item.get_object()["/Rect"]
                self.assertGreaterEqual(x, end)
                end = right
            self.assertLessEqual(end, RIGHT)

            writer = PdfWriter(clone_from=reader)
            first = writer.pages[start]["/Annots"][1].get_object()
            wrong = result["starts"]["bounds"] - 1
            first["/Dest"][0] = writer.pages[wrong].indirect_reference
            args.pdf = args.pdf.with_name("wrong-chapter.pdf")
            writer.write(args.pdf)
            with self.assertRaisesRegex(ValueError, "Wrong guide links"):
                verify(args)

    def test_paginated_guide_and_link_tampering(self):
        from pypdf import PdfReader, PdfWriter
        from reader_audit import verify

        book, source = fixture()
        book["chapters"][1]["blocks"].append(replay_example())
        for i in range(12):
            book["projects"].append(
                {
                    "title": f"附加示例 {i}",
                    "text": "先读边界测试，再检查各输入的有效范围。",
                    "chapters": ["bounds"],
                }
            )
        with self.render(book, source) as (args, result):
            audit = verify(args)
            self.assertTrue(audit["verified"])
            self.assertNotIn("revisions", audit["guide_entries"])
            self.assertEqual(audit["guide_entries"]["projects"], 13)
            self.assertEqual(audit["pages"], result["pages"])
            reader = PdfReader(args.pdf)
            text = "".join(p.extract_text() for p in reader.pages)
            for marker in [GROUP, PRIVATE, "SYNTHETIC_WRITER", "M000001", "utm_medium"]:
                self.assertNotIn(marker, text + str(reader.metadata))
            self.assertIn("    print(min(2, 5 - i))", text)
            chart_page = next(
                page.extract_text()
                for page in reader.pages
                if "顺序处理示意图" in page.extract_text()
            )
            self.assertIn("最长空档", chart_page)
            writer = PdfWriter(clone_from=reader)
            # The PDF still opens and the printed numbers are unchanged.
            first = writer.pages[1]["/Annots"][0].get_object()
            first["/Dest"][0] = writer.pages[-1].indirect_reference
            args.pdf = args.pdf.with_name("changed.pdf")
            writer.write(args.pdf)
            with self.assertRaisesRegex(ValueError, "contents destination"):
                verify(args)
