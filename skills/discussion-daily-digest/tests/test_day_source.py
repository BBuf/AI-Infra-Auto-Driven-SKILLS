import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from day_source import check, select


class DailySourceTests(unittest.TestCase):
    def setUp(self):
        self.archive = {
            "group": "合成样本组",
            "private_terms": ["内部代号甲"],
            "reader_excluded_links": ["https://example.org/restricted"],
            "rows": [
                {"id": "a", "date": "2031-02-07", "text": "前一天的问题"},
                {
                    "id": "b",
                    "date": "2031-02-08",
                    "sender": "合成用户乙",
                    "reply_to": "a",
                    "text": "当天复测",
                },
                {"id": "c", "date": "2031-02-09", "text": "次日结果"},
                {"id": "d", "date": "2031-02-07", "text": "无关的历史"},
            ],
        }
        self.day = select(self.archive, "2031-02-08", "合成样本组")
        self.draft = {
            "date": self.day["date"],
            "topics": [
                {
                    "title": "重新比较格式",
                    "overview": "复测说明了先前比较的限制。",
                    "points": ["仍需核对不同输入的结果。"],
                    "evidence": ["r0001", "r0002"],
                }
            ],
        }

    def test_date_and_parent(self):
        self.assertEqual(
            [r["text"] for r in self.day["items"]], ["前一天的问题", "当天复测"]
        )
        self.assertEqual(check(self.day, self.draft), 1)
        self.draft["topics"][0]["evidence"] = ["r0001"]
        with self.assertRaises(ValueError):
            check(self.day, self.draft)

    def test_privacy(self):
        for bad in (
            "合成样本组",
            "合成用户乙",
            "内部代号甲",
            "example@example.org",
            "邀请码 X12345",
            "https://example.org/restricted",
            "请查 r0002。",
            "p001 的发言",
            "帐号是wxid_" + "fictional123。",
        ):
            with self.subTest(bad=bad):
                self.draft["topics"][0]["overview"] = bad
                with self.assertRaises(ValueError):
                    check(self.day, self.draft)

    def test_resource_bound_to_same_day_message(self):
        exact = "https://example.org/field?v=2#width"
        self.day["items"][1]["screen_items_after"] = [{"url": exact}]
        item = {
            "kind": "other",
            "title": "规范",
            "note": "说明字段含义。",
            "url": exact,
            "evidence": ["r0002"],
        }
        self.draft["reading"] = [item]
        check(self.day, self.draft)
        item["url"] = "https://example.org/field"
        with self.assertRaises(ValueError):
            check(self.day, self.draft)

    def test_empty_or_missing(self):
        day = select(self.archive, "2031-02-10", None)
        self.assertEqual(day["day_rows"], 0)
        self.assertEqual(
            check(
                day, {"date": day["date"], "summary": "未提供该日记录。", "topics": []}
            ),
            0,
        )
        with self.assertRaises(ValueError):
            select(self.archive, day["date"], "其他群")


if __name__ == "__main__":
    unittest.main()
