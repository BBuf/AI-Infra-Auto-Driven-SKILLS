"""A fictional notebook accumulates revisions. No live data or network needed."""

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from archive_resume import NeedsReview, compare
from chat_links import reader_links
from report_workflow import NATIVE, hash_file, json_hash
from revision_source import assemble

GROUP = "SYNTHETIC_NOTEBOOK"
LINK = "https://example.org/pages/one#chart"


def window(*texts, **metadata):
    rows = [
        dict(
            id=str(i),
            text=text,
            sender="Demo",
            date="2001-02-03",
            time="04:05",
            fingerprint=hashlib.sha256(text.encode()).hexdigest(),
        )
        for i, text in enumerate(texts)
    ]
    return dict(
        group=GROUP,
        rows=rows,
        capture=dict(origin=NATIVE, rowsDigest=json_hash(rows)),
        **metadata
    )


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def archive(folder, native, full=None, previous=None):
    folder.mkdir()
    files = {}
    for key, data in (("source", native), ("pdf_source", full)):
        if data:
            path = write(folder / (key + ".json"), data)
            files[key] = dict(path=path.name, sha256=hash_file(path))
    manifest = dict(
        schema="wechat-export-archive-v1",
        group=GROUP,
        files=files,
        message_count=len((full or native)["rows"]),
        resume=dict(
            timezone="UTC",
            last_message_at="2001-02-03 04:05",
            ordered_fingerprints=[r["fingerprint"] for r in native["rows"][-2:]],
        ),
    )
    if previous:
        manifest.update(
            previous=dict(manifest_sha256=hash_file(previous)),
            overlap_count=2,
            first_new_index=2,
            message_count=len(native["rows"]) - 2,
        )
    return write(folder / "manifest.json", manifest)


class RevisionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = archive(
            self.root / "a",
            window("a", "b"),
            window(
                LINK,
                "a",
                "b",
                private_terms=["demo-label"],
                reader_excluded_links=["https://example.org/internal"],
            ),
        )
        self.batch = archive(self.root / "b", window("a", "b", "c"), previous=self.base)

    def test_same_minute_repeats_remap_topics_and_preserve_privacy(self):
        draft = window(
            "b",
            "c",
            "c",
            "https://example.org/internal",
            topics=[dict(title="Crossing", refs=["0", "2"])],
            verified_chat_links=["https://example.org/notes"],
            private_terms=["extra"],
        )
        candidate = write(self.root / "draft", draft)
        result = assemble([self.base, self.batch], candidate)
        self.assertEqual(
            [x["id"] for x in result["rows"]], ["0", "1", "2", "b2-2", "b3-2", "b3-3"]
        )
        self.assertEqual(result["rows"][3]["text"], result["rows"][4]["text"])
        self.assertEqual(result["topics"][0]["refs"], ["2", "b3-2"])
        self.assertEqual(result["private_terms"], ["demo-label", "extra"])
        self.assertEqual(reader_links(result), [LINK, "https://example.org/notes"])
        self.assertEqual([b["total"] for b in result["batches"]], [3, 4, 6])
        self.assertEqual(result["capture"]["rowsDigest"], json_hash(result["rows"]))
        self.assertNotEqual(result["capture"]["origin"], NATIVE)
        self.assertEqual(compare(self.batch, candidate)["new_count"], 2)

    def test_repeat_checkpoint_and_protect_existing_output(self):
        candidate = self.batch.parent / "source.json"
        self.assertEqual(compare(self.batch, candidate)["new_count"], 0)
        result = self.root / "assembled.json"
        args = [
            sys.executable,
            SCRIPTS / "revision_source.py",
            "--archive",
            self.base,
            "--archive",
            self.batch,
            "--candidate",
            candidate,
            "--out",
            result,
        ]
        first = subprocess.run(args, capture_output=True, text=True, check=True)
        self.assertEqual(
            json.loads(first.stdout), dict(overlap_count=3, new_count=0, total=4)
        )
        self.assertFalse(result.stat().st_mode & 0o077)
        write(result, ["keep"])
        later = subprocess.run(args, capture_output=True, text=True)
        self.assertNotEqual(later.returncode, 0)
        self.assertEqual(json.loads(result.read_bytes()), ["keep"])
        for value in (GROUP, LINK, str(self.root)):
            self.assertNotIn(
                value, first.stdout + first.stderr + later.stdout + later.stderr
            )

    def test_changed_visible_content_and_ambiguous_tail(self):
        for bad in (window("a", "b", "a", "b"), window("x", "b"), window("a", "b")):
            if bad["rows"][0]["text"] == "a" and len(bad["rows"]) == 2:
                bad["rows"][0]["sender"] = "Other"
                bad["capture"]["rowsDigest"] = json_hash(bad["rows"])
            with self.assertRaises(NeedsReview):
                assemble([self.base], write(self.root / "draft", bad))

    def test_inherit_exclusions_and_verify_every_companion(self):
        second = "https://example.org/restricted"
        first = archive(
            self.root / "one",
            window(LINK, "b", reader_excluded_links=[LINK]),
            window("a", LINK, "b"),
        )
        batch = archive(
            self.root / "two",
            window(LINK, "b", second),
            full=window(
                second,
                reader_excluded_links=[second],
                private_terms=["marker"],
                topics=[dict(title="Delta", refs=["0"])],
            ),
            previous=first,
        )
        latest = assemble([first, batch])
        self.assertEqual(reader_links(latest), [])
        self.assertEqual(latest["private_terms"], ["marker"])
        self.assertEqual(latest["topics"][0]["refs"], ["b2-2"])
        write(batch.parent / "pdf_source.json", window(second))
        with self.assertRaises(NeedsReview):
            assemble([first, batch])

    def test_longer_overlap_checks_history_beyond_the_checkpoint(self):
        draft = self.root / "candidate"
        result = assemble(
            [self.base, self.batch], write(draft, window(LINK, "a", "b", "c", "d"))
        )
        self.assertEqual(result["batches"][-1]["overlap_count"], 4)
        self.assertEqual(len(result["rows"]), 5)
        with self.assertRaises(NeedsReview):
            assemble(
                [self.base, self.batch],
                write(draft, window("other", "a", "b", "c", "d")),
            )

    def test_invalid_end_and_timezone(self):
        for change in [dict(end="2001-02-02"), dict(timezone="Europe/Paris")]:
            with self.subTest(change=change), self.assertRaises(NeedsReview):
                assemble(
                    [self.base],
                    write(self.root / "window", window("a", "b", "c", **change)),
                )

    def test_visible_alignment_preserves_old_ids_after_header_change(self):
        draft = window("a", "b", "c")
        draft["rows"][0]["fingerprint"] = "f" * 64
        draft["capture"]["rowsDigest"] = json_hash(draft["rows"])
        latest = assemble([self.base], write(self.root / "draft", draft))
        self.assertEqual(latest["batches"][-1]["match_method"], "exact_visible_fields")
        self.assertEqual(latest["rows"][1]["id"], "1")
        self.assertEqual(len(latest["rows"]), 4)

    def test_reject_wrong_group_on_individual_row(self):
        draft = window("a", "b", "c")
        draft["rows"][-1]["group"] = "OTHER_FIXTURE"
        draft["capture"]["rowsDigest"] = json_hash(draft["rows"])
        with self.assertRaises(NeedsReview):
            assemble([self.base], write(self.root / "draft", draft))

    def test_never_count_a_resume_window_as_a_full_source(self):
        header = json.loads(self.base.read_bytes())
        del header["files"]["pdf_source"]
        with self.assertRaises(NeedsReview):
            assemble([write(self.base, header)])

    def test_reject_stale_batch_or_broken_history(self):
        header = json.loads(self.batch.read_bytes())
        for change in [
            dict(previous={"manifest_sha256": "0" * 64}),
            dict(overlap_count=1),
            dict(cumulative_message_count=5),
            dict(message_count=0),
        ]:
            with self.subTest(change=change), self.assertRaises(NeedsReview):
                assemble([self.base, write(self.batch, dict(header, **change))])
        with self.assertRaises(NeedsReview):
            assemble([self.batch])
        write(self.base.parent / "pdf_source.json", window("a", "b"))
        with self.assertRaises(NeedsReview):
            assemble([self.base])


if __name__ == "__main__":
    unittest.main()
