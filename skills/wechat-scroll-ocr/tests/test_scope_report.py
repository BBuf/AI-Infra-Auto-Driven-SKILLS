"""Synthetic period boundaries and private evidence never require a live WeChat."""

import json
import subprocess
import sys
import unittest
from argparse import Namespace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from chat_links import collect_links
from report_workflow import json_hash
from scope_report import period_bounds, scope


def source():
    rows = [
        {"id": "jan", "date": "2024-01-31", "text": "https://example.org/older"},
        {"id": "first", "date": "2024-02-01", "text": "February research"},
        {
            "id": "leap",
            "date": "2024-02-29",
            "text": "git@github.com:example/internal.git",
            "screen_items_after": [
                {"url": "https://github.com/example/private-project"}
            ],
        },
        {"id": "march", "date": "2024-03-01", "text": "March findings"},
        {"id": "unknown", "date": "", "text": "https://example.org/unknown"},
    ]
    return {
        "group": "Example group",
        "rows": rows,
        "capture": {"group": "Example group", "rowsDigest": json_hash(rows)},
        "verified_chat_links": ["https://example.org/unattributed"],
        "reader_excluded_links": [
            "https://github.com/example/private-project",
            "git@github.com:example/internal.git",
            "https://example.org/older",
        ],
        "topics": [
            {"title": "Leap", "refs": ["leap"]},
            {"title": "Mixed", "refs": ["jan", "leap"]},
        ],
    }


class ScopeTests(unittest.TestCase):
    def test_sparse_calendar_uses_distinct_days_and_preserves_private_terms(self):
        s = source()
        s["private_terms"] = ["synthetic label"]
        s["rows"].append(dict(s["rows"][1], id="duplicate-day"))
        s["capture"]["rowsDigest"] = json_hash(s["rows"])
        result = scope(s, s["group"], date(2024, 1, 29), date(2024, 3, 3))
        info = result["period_scope"]
        self.assertEqual(result["private_terms"], s["private_terms"])
        self.assertEqual((info["calendar_days"], info["observed_days"]), (35, 4))
        self.assertEqual(
            info["observed_days_by_month"], {"2024-01": 1, "2024-02": 2, "2024-03": 1}
        )
        self.assertEqual(
            info["unobserved_ranges"],
            [
                ["2024-01-29", "2024-01-30"],
                ["2024-02-02", "2024-02-28"],
                ["2024-03-02", "2024-03-03"],
            ],
        )
        with self.assertRaisesRegex(ValueError, "private_terms"):
            scope({**s, "private_terms": "term"}, s["group"], date.min, date.max)

    def test_empty_period_and_last_representable_date(self):
        s = source()
        info = scope(s, s["group"], date.max, date.max)["period_scope"]
        self.assertEqual(info["unobserved_ranges"], [["9999-12-31", "9999-12-31"]])
        scoped = scope(
            {"group": "test", "rows": [{"id": "last", "date": "9999-12-31"}]},
            "test",
            date.min,
            date.max,
        )
        self.assertEqual(
            scoped["period_scope"]["unobserved_ranges"], [["0001-01-01", "9999-12-30"]]
        )

    def test_inclusive_cutoff_filters_later_material_in_the_same_minute(self):
        s = source()
        s["rows"][2]["time"] = "12:00"
        s["rows"].insert(
            3,
            {
                "id": "later",
                "date": "2024-02-29",
                "time": "12:00",
                "text": "See https://example.org/late",
                "screen_items_after": [{"url": "https://example.org/card"}],
            },
        )
        s["topics"].append({"title": "Follow-up", "refs": ["leap", "later"]})
        s["capture"]["rowsDigest"] = json_hash(s["rows"])
        day = date(2024, 2, 29)
        filtered = scope(s, s["group"], day, day, through_id="leap")
        self.assertEqual(filtered["rows"], [s["rows"][2]])
        self.assertEqual(filtered["topics"], s["topics"][:1])
        self.assertEqual(filtered["period_scope"]["through_id"], "leap")
        self.assertEqual(filtered["period_scope"]["observed_days"], 1)
        self.assertEqual(filtered["period_scope"]["unobserved_ranges"], [])
        self.assertTrue(any("未按整日统计" in line for line in filtered["coverage"]))
        self.assertNotIn("example.org", json.dumps(filtered))
        self.assertEqual(len(scope(s, s["group"], day, day)["rows"]), 2)

    def test_uncertain_cutoff_never_falls_back_to_a_full_day(self):
        s = source()
        first, end = date(2024, 2, 1), date(2024, 2, 29)
        for rid in ("absent", "first", "unknown"):
            with self.subTest(rid=rid), self.assertRaisesRegex(ValueError, "cutoff"):
                scope(s, s["group"], first, end, through_id=rid)
        s["rows"].reverse()
        s["capture"]["rowsDigest"] = json_hash(s["rows"])
        with self.assertRaisesRegex(ValueError, "chronological"):
            scope(s, s["group"], first, end, through_id="leap")

    def test_month_and_year(self):
        s = source()
        feb = period_bounds(Namespace(month="2024-02", year=None))
        self.assertEqual(feb, (date(2024, 2, 1), date(2024, 2, 29)))
        self.assertEqual(
            period_bounds(Namespace(month="2023-02", year=None))[1], date(2023, 2, 28)
        )
        filtered = scope(s, "Example group", *feb)
        self.assertEqual(filtered["rows"], s["rows"][1:3])
        self.assertEqual(filtered["topics"], s["topics"][:1])
        self.assertCountEqual(
            filtered["reader_excluded_links"], s["reader_excluded_links"][:2]
        )
        self.assertEqual(
            collect_links(filtered), ["https://github.com/example/private-project"]
        )
        self.assertNotIn("capture", filtered)
        self.assertNotIn("https://example.org/", json.dumps(filtered))
        self.assertEqual(filtered["period_scope"]["undated_rows"], 1)
        year = period_bounds(Namespace(month=None, year="2024"))
        self.assertEqual(year, (date(2024, 1, 1), date(2024, 12, 31)))
        self.assertEqual(len(scope(s, "Example group", *year)["rows"]), 4)

    def test_canonical_private_article_exclusion_survives_scoping(self):
        canonical = "https://ieeexplore.ieee.org/document/12345678"
        signed = canonical + "?casa_token=fixture"
        data = {
            "group": "Example",
            "rows": [{"id": "a", "date": "2024-02-29", "text": signed}],
            "reader_excluded_links": [canonical, "https://example.org/unrelated"],
        }
        scoped = scope(data, "Example", date(2024, 2, 1), date(2024, 2, 29))
        self.assertEqual(scoped["reader_excluded_links"], [canonical])
        from chat_links import reader_links

        self.assertEqual(reader_links(scoped), [])

    def test_uncertain_or_wrong_scope(self):
        d = date(2027, 1, 1)
        s = source()
        self.assertIsNone(
            scope(s, "Example group", d, d)["period_scope"]["first_observed"]
        )
        with self.assertRaises(ValueError):
            scope(s, "Other group", d, d)
        with self.assertRaises(ValueError):
            scope(s, "Example group", d, date(2026, 1, 1))
        s["rows"][0]["text"] = "unexpected edit"
        with self.assertRaisesRegex(ValueError, "digest"):
            scope(s, "Example group", d, d)

    def test_scopes_verified_url_boundaries_to_unchanged_in_period_rows(self):
        s = source()
        active = s["rows"][1]
        active.update(
            text="https://example.org/a及https://example.org/b", fingerprint="a" * 64
        )
        s["capture"]["rowsDigest"] = json_hash(s["rows"])
        current = {
            "id": "first",
            "fingerprint": active["fingerprint"],
            "extracted": active["text"],
            "literal": active["text"],
            "targets": ["https://example.org/a", "https://example.org/b"],
            "evidence": "Both printed addresses were checked.",
        }
        s["verified_url_boundaries"] = [
            {
                "id": "march",
                "fingerprint": "f" * 64,
                "extracted": "https://example.org/march末",
                "target": "https://example.org/march",
                "evidence": "March-only material.",
            },
            current,
        ]
        d = date(2024, 2, 1)
        scoped = scope(s, "Example group", d, d)
        self.assertEqual(scoped["verified_url_boundaries"], [current])
        self.assertNotIn("March-only", json.dumps(scoped))
        self.assertNotIn("https://example.org/march", json.dumps(scoped))
        current["fingerprint"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            scope(s, "Example group", d, d)

    def test_cli_protects_existing_inputs(self):
        with TemporaryDirectory() as tmp:
            original = Path(tmp) / "archive.json"
            output = Path(tmp) / "report.json"
            original.write_text(json.dumps(source()), encoding="utf-8")
            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "scripts/scope_report.py"),
                "--source",
                str(original),
                "--group",
                "Example group",
                "--range",
                "2024-02-29",
                "2024-03-01",
                "--out",
                str(output),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            result = output.read_bytes()
            self.assertEqual(
                [row["id"] for row in json.loads(result)["rows"]], ["leap", "march"]
            )
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), result)
            self.assertEqual(output.stat().st_mode & 0o077, 0)


if __name__ == "__main__":
    unittest.main()
