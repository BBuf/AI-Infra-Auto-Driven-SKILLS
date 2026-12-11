"""Synthetic tests for the links retained by transcripts and public readers."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from chat_links import (
    collect_links,
    collect_remotes,
    is_reader_link,
    reader_exclusions,
    reader_links,
    reader_remotes,
    validate_reader_manuscript,
)


class ReaderResources(unittest.TestCase):
    def test_transcript_and_reader_from_the_same_source(self):
        pull = "https://github.com/example/kernel/pull/17?diff=split#discussion_r13"
        clone = "git@github.com:example/kernel.git"
        community = "https://gitlab.com/team/private-project"
        hidden_clone = "git@gitlab.com:team/private-project.git"
        remote = "ssh://git@code.internal/team/kernel.git"
        meeting = "https://meeting.tencent.com/dm/demo"
        signed = "https://docs.example.org/object?X-Amz-Signature=synthetic"
        article = "https://www.xiaohongshu.com/discovery/item/" + "a" * 24
        signed_article = article + "?xsec_token=synthetic&share_id=1"
        paper = "https://ieeexplore.ieee.org/abstract/document/12345"
        signed_paper = paper + "?casa_token=synthetic"
        src = {
            "rows": [
                {
                    "text": " ".join(
                        [pull, clone, community, hidden_clone, remote, signed]
                    ),
                    "screen_items_after": [{"url": meeting}, {"text": signed_article}],
                }
            ],
            "verified_chat_links": [signed_paper, article],
            "reader_excluded_links": [community, hidden_clone],
        }
        self.assertEqual(
            collect_links(src),
            [pull, community, signed, meeting, signed_article, signed_paper, article],
        )
        self.assertEqual(collect_remotes(src), [clone, hidden_clone, remote])
        self.assertEqual(reader_links(src), [pull, article, paper])
        self.assertEqual(reader_remotes(src), [clone])
        src["reader_excluded_links"].append(paper)
        self.assertNotIn(paper, reader_links(src))

    def test_reviewed_boundaries_are_local_to_one_row(self):
        base = "https://github.com/example/tile"
        joined = base + "资料"
        fp = "a" * 64
        ocr = "https://example.org/uncertain"
        confirmed = "https://example.org/figure"
        src = {
            "rows": [
                {
                    "id": "M1",
                    "fingerprint": fp,
                    "text": joined,
                    "screen_items_after": [
                        {"kind": "forward-ocr", "text": ocr, "url": confirmed}
                    ],
                },
                {"id": "M2", "text": joined},
            ],
            "verified_url_boundaries": [
                {
                    "id": "M1",
                    "fingerprint": fp,
                    "evidence": "Compared with card",
                    "extracted": joined,
                    "target": base,
                }
            ],
        }
        self.assertEqual(collect_links(src), [base, confirmed, joined])
        self.assertNotIn(ocr, reader_links(src))
        src["verified_chat_links"] = [ocr]
        self.assertIn(ocr, reader_links(src))
        for patch in [
            {"id": "M3"},
            {"fingerprint": "c" * 64},
            {"target": "https://example.org/unseen"},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                collect_links(
                    {
                        **src,
                        "verified_url_boundaries": [
                            {**src["verified_url_boundaries"][0], **patch}
                        ],
                    }
                )

    def test_host_visibility(self):
        for address in [
            "http://localhost:9000/a",
            "http://nas/a",
            "http://10.0.0.2/a",
            "https://[::1]/a",
            "https://repo.team.local/a",
            "http://dev.home.arpa/a",
            "https://code.internal/a",
            "http://127.0.0.1/a",
            "http://127.1/a",
        ]:
            with self.subTest(address=address):
                self.assertFalse(is_reader_link(address))
        self.assertTrue(
            is_reader_link("https://docs.example.org/reference?version=2#types")
        )

    def test_unsafe_written_citations_and_visible_text(self):
        public = "https://github.com/example/kernel/blob/main/examples/gemm.py#L24-L36"
        private = "https://example.org/draft"
        excluded = reader_exclusions({"reader_excluded_links": [private]})
        for data in [
            {"sources": [{"title": "Reference", "url": private}]},
            {
                "sources": [
                    {
                        "title": "Reference",
                        "url": "https://example.org/a?access_token=synthetic",
                    }
                ]
            },
            {"blocks": [{"type": "p", "text": "See " + private}]},
            {
                "blocks": [
                    {
                        "type": "table",
                        "rows": [["remote", "git@repo.lan:team/kernel.git"]],
                    }
                ]
            },
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_reader_manuscript({"chapters": [data]}, excluded)
        validate_reader_manuscript(
            {
                "chapters": [
                    {
                        "sources": [{"title": "Reference", "url": public}],
                        "blocks": [{"type": "p", "text": public}],
                    }
                ]
            },
            excluded,
        )


if __name__ == "__main__":
    unittest.main()
