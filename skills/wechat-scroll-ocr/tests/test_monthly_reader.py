"""Offline macOS smoke test for calendar scoping and a searchable Chinese reader."""

import argparse
import json
import shutil
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

GROUP = "合成存储格式研究组"
REPO = "https://example.org/synthetic/array/tree/main/layout#strides"
DOC = "https://example.org/synthetic/layout-guide"
SECRET = "https://example.org/synthetic/layout?access_token=fixture-only"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def run(skill, script, *args):
    subprocess.run([sys.executable, skill / "scripts" / script, *args], check=True)


def synthetic_archive():
    dates = [
        ("2024-12-31", "23:59", "上年专属记录"),
        ("2025-01-31", "23:59", "上月专属记录"),
        ("2025-02-01", "00:00", f"内部编号甲。讨论连续排列时的元素偏移。资料见 {REPO}"),
        (
            "2025-02-28",
            "23:59",
            f"内部编号乙。步长大于一的读取可以对照参考算例。临时页面 {SECRET}",
        ),
        ("2025-03-01", "00:00", "下月专属记录"),
        ("2026-01-01", "00:00", "下一年专属记录"),
    ]
    return {
        "group": GROUP,
        "start": dates[0][0],
        "end": dates[-1][0],
        "rows": [
            {
                "id": f"M{i:06d}",
                "date": day,
                "time": time,
                "sender": "合成发言人",
                "text": text,
            }
            for i, (day, time, text) in enumerate(dates, 1)
        ],
    }


def exercise(skill, work):
    from pypdf import PdfReader

    source = work / "archive.json"
    write_json(source, synthetic_archive())
    month = work / "month.json"
    year = work / "year.json"
    for flag, value, output, expected in (
        ("--month", "2025-02", month, ["M000003", "M000004"]),
        ("--year", "2025", year, ["M000002", "M000003", "M000004", "M000005"]),
    ):
        run(
            skill,
            "scope_report.py",
            "--source",
            source,
            "--group",
            GROUP,
            flag,
            value,
            "--out",
            output,
        )
        assert [r["id"] for r in json.loads(output.read_bytes())["rows"]] == expected

    heading = "用一行数据理解步长"
    evidence = ["M000003", "M000004"]
    chapter = {
        "id": "strides",
        "title": "认识数组步长",
        "lead": "地址的差值决定相邻逻辑元素在内存中的间距。",
        "evidence": evidence,
        "blocks": [
            {"type": "h2", "text": heading},
            {
                "type": "p",
                "text": "四字节元素的步长取二时，相邻索引的起始地址相差八个字节。",
            },
        ],
        "sources": [{"title": "示例格式说明", "url": DOC}],
    }
    book = work / "book.json"
    write_json(
        book,
        {
            "title": "存储格式月报",
            "subtitle": "二月专题",
            "group": GROUP,
            "period": "2025 年 2 月",
            "chapters": [chapter],
        },
    )
    concepts = work / "concepts.json"
    write_json(
        concepts,
        [
            {
                "id": "K1",
                "title": "元素地址",
                "refs": evidence,
                "heading": heading,
                "chapter": "strides",
            }
        ],
    )
    pdf, audit = work / "month.pdf", work / "audit.json"
    run(skill, "render_book.py", "--book", book, "--source", month, "--pdf", pdf)
    run(
        skill,
        "reader_audit.py",
        "verify",
        "--source",
        month,
        "--book",
        book,
        "--concepts",
        concepts,
        "--pdf",
        pdf,
        "--out",
        audit,
    )
    assert json.loads(audit.read_bytes())["verified"]
    reader = PdfReader(pdf)
    pages = reader.pages
    text = "".join("".join((p.extract_text() or "").split()) for p in pages)
    assert heading in text and REPO in text
    assert all(
        marker not in text
        for marker in ("内部编号", "合成发言人", "专属记录", "M000003", "fixture-only")
    )
    links = [item.get_object() for page in pages for item in page.get("/Annots", [])]
    assert {
        str(item["/A"]["/URI"]) for item in links if "/URI" in item.get("/A", {})
    } == {REPO, DOC}
    assert any("/Dest" in item for item in links)
    print(
        f"Verified calendar year and month boundaries and a {len(pages)}-page technical reader."
    )


@unittest.skipUnless(
    sys.platform == "darwin"
    and all(find_spec(name) for name in ("PIL", "reportlab", "pypdf"))
    and all(shutil.which(tool) for tool in ("pdftotext", "pdftoppm")),
    "PDF rendering uses macOS fonts, the PDF Python packages and Poppler",
)
class MonthlyReaderTest(unittest.TestCase):
    def test_searchable_reader_from_archive(self):
        with TemporaryDirectory() as tmp:
            exercise(Path(__file__).resolve().parents[1], Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skill", type=Path, default=Path(__file__).resolve().parents[1]
    )
    with TemporaryDirectory() as tmp:
        exercise(parser.parse_args().skill.resolve(), Path(tmp))
