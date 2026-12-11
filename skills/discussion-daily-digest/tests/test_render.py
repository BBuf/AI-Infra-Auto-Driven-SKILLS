"""Offline PDF smoke tests with fictional records and temporary outputs."""

import json
import os
import shutil
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_digest.py"
HAS_READER = find_spec("pypdf") is not None
PUBLIC_URL = "https://example.org/geometry?edition=2#corners"
PRIVATE = "synthetic-evidence-only-073"


@unittest.skipUnless(find_spec("reportlab"), "Requires ReportLab")
class ResourcePrivacy(unittest.TestCase):
    def test_embedded_sharing_parameters(self):
        sys.path.insert(0, str(SCRIPT.parent))
        try:
            from render_digest import public_url
        finally:
            sys.path.pop(0)
        with self.assertRaisesRegex(ValueError, "access parameters"):
            public_url("https://mp.weixin.qq.com/s/article?srcid=example")
        for key in (
            "sharer_shareid",
            "sharer_shareinfo",
            "sharer_shareinfo_first",
            "share_id",
            "shareRedId",
            "openid",
            "pass_ticket",
            "exportkey",
            "s%68arer_shareid",
        ):
            for separator in ("?", "#"):
                with self.subTest(key=key, separator=separator):
                    with self.assertRaisesRegex(ValueError, "access parameters"):
                        public_url(
                            f"https://example.org/article{separator}{key}=example"
                        )
        self.assertEqual(public_url(PUBLIC_URL), PUBLIC_URL)


@unittest.skipUnless(find_spec("reportlab"), "Requires ReportLab")
@unittest.skipUnless(
    HAS_READER or shutil.which("pdftotext"), "Install pypdf or Poppler"
)
class DigestPDF(unittest.TestCase):
    def render_and_read(self, draft):
        with TemporaryDirectory() as temp:
            source, output = Path(temp) / "draft.json", Path(temp) / "report.pdf"
            source.write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")
            cmd = [
                sys.executable,
                str(SCRIPT),
                "--input",
                str(source),
                "--out",
                str(output),
            ]
            if font := os.environ.get("DIGEST_TEST_FONT"):
                cmd += ["--font", font]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if (
                result.returncode
                and "Supply an embeddable Chinese TrueType font" in result.stderr
            ):
                self.skipTest("Set DIGEST_TEST_FONT to a Chinese TrueType font")
            self.assertEqual(result.returncode, 0, result.stderr)
            if HAS_READER:
                from pypdf import PdfReader

                pdf = PdfReader(output)
                text = "".join(page.extract_text() for page in pdf.pages)
                urls = set()
                for page in pdf.pages:
                    for ref in page.get("/Annots", []):
                        action = ref.get_object().get("/A", {})
                        if action.get("/S") == "/URI":
                            urls.add(str(action["/URI"]))
                self.assertNotIn(PRIVATE, str(pdf.metadata))
                self.assertNotIn(PRIVATE, str(pdf.outline))
                self.assertEqual(list(pdf.attachments), [])
                self.assertEqual(urls, {PUBLIC_URL} if draft["topics"] else set())
            else:
                text = subprocess.check_output(
                    ["pdftotext", "-enc", "UTF-8", str(output), "-"], text=True
                )
            self.assertNotIn(PRIVATE, text)
            return "".join(text.split())

    def test_topic_and_resource(self):
        draft = {
            "date": "2032-05-04",
            "title": "测量日报",
            "group": PRIVATE,
            "reading": [
                {
                    "kind": "other",
                    "title": "角点说明",
                    "note": "列出测量的起点。",
                    "url": PUBLIC_URL,
                    "evidence": [PRIVATE],
                }
            ],
            "topics": [
                {
                    "title": "如何选取角点？",
                    "overview": "角点位置影响测量结果。",
                    "points": [],
                    "perspectives": ["先固定起点。"],
                    "takeaway": "两次测量都应沿用同一标记。",
                    "evidence": [PRIVATE],
                }
            ],
        }
        text = self.render_and_read(draft)
        self.assertIn(PUBLIC_URL, text)
        self.assertLess(text.index("角点说明"), text.index("如何选取角点？"))
        self.assertLess(
            text.index("先固定起点。"), text.index("两次测量都应沿用同一标记。")
        )

    def test_empty_day(self):
        summary = "本期资料中没有可整理的技术问题。"
        text = self.render_and_read(
            {"date": "2032-05-05", "summary": summary, "topics": []}
        )
        self.assertIn("2032-05-05", text)
        self.assertIn(summary, text)
        self.assertNotIn("讨论中的观点", text)


if __name__ == "__main__":
    unittest.main()
