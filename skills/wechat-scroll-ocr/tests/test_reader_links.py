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
    reader_public_url,
    reader_remotes,
    validate_reader_manuscript,
)


class ReaderResources(unittest.TestCase):
    def test_tracking_variants_merge_only_in_the_reader(self):
        root = "https://github.com/example/kernel/pull/3"
        query = "diff=split&arg=a%2fb%20c&arg=a+b&flag&empty="
        clean = f"{root}?{query}#discussion_r8"
        first = f"{root}?utm_source=a&{query}&FBCLID=b#discussion_r8"
        second = f"{root}?{query}&%75tm_medium=c&UTM_source=d#discussion_r8"
        unified = clean.replace("split", "unified")
        later = clean.replace("r8", "r9")
        clone = "ssh://git@github.com/example/kernel.git"
        src = {
            "rows": [
                {"text": f"{first} {unified} {clone}"},
                {"text": later, "screen_items_after": [{"url": second}]},
            ],
            "verified_chat_links": [clean],
        }
        self.assertEqual(reader_links(src), [clean, unified, later])
        self.assertEqual(reader_remotes(src), [clone])
        self.assertEqual(collect_links(src), [first, unified, later, second, clean])
        self.assertEqual(reader_public_url(first), clean)
        self.assertEqual(reader_public_url(clean), clean)

    def test_site_specific_keys_and_anchors(self):
        for target, expected in [
            (
                "https://mp.weixin.qq.com/s?__biz=a&mid=2&idx=1&sn=b&scene=2"
                "&sharer_shareinfo=example&srcid=fixture&mpshare=1&uin=fixture#rd",
                "https://mp.weixin.qq.com/s?__biz=a&mid=2&idx=1&sn=b#rd",
            ),
            (
                "https://www.xiaohongshu.com/explore/"
                + "a" * 24
                + "?share_id=fixture&xsec_source=app&share_from_user_id=fixture",
                "https://www.xiaohongshu.com/explore/" + "a" * 24,
            ),
            (
                "https://www.bilibili.com/video/ABC?p=3&vd_source=a&t=55&spm_id_from=b",
                "https://www.bilibili.com/video/ABC?p=3&t=55",
            ),
            (
                "https://youtu.be/demo?si=a&t=55",
                "https://youtu.be/demo?t=55",
            ),
            (
                "https://docs.example.org/?utm_campaign=a&gclid=b#install?mode=source",
                "https://docs.example.org/#install?mode=source",
            ),
            (
                "https://docs.example.org/?si=a&scene=b&from=3&source=docs&ref=x#y",
                "https://docs.example.org/?si=a&scene=b&from=3&source=docs&ref=x#y",
            ),
        ]:
            with self.subTest(target=target):
                self.assertEqual(reader_public_url(target), expected)
                self.assertTrue(is_reader_link(expected))

    def test_exclusions_apply_to_raw_and_cleaned_targets(self):
        base = "https://docs.example.org/private?v=2"
        first = base + "&utm_source=a"
        second = base + "&utm_medium=b"
        other = base.replace("v=2", "v=3")
        for excluded in (base, first):
            with self.subTest(excluded=excluded):
                source = {
                    "rows": [{"text": f"{first} {second} {base} {other}"}],
                    "reader_excluded_links": [excluded],
                }
                self.assertEqual(reader_links(source), [other])
                self.assertIsNone(reader_public_url(first, {excluded}))
                self.assertEqual(collect_links(source), [first, second, base, other])

    def test_tracking_does_not_turn_private_addresses_into_public_links(self):
        private = [
            "https://localhost/demo?utm_medium=x",
            "https://user@example.org/demo?utm_source=x",
            "https://zoom.us/j/123?utm_source=x",
            "https://mp.weixin.qq.com/s?scene=2&uin=fixture&pass_ticket=fixture",
            "https://docs.example.org/demo?utm_source=x&X-Amz-Signature=fixture",
            "https://docs.example.org/demo?access%5Ftoken=fixture&fbclid=x",
            "https://docs.example.org/demo?utm_source=x#route?share_token=fixture",
            "https://docs.example.org/demo?utm_source=x#token=fixture?mode=1",
            "https://docs.example.org/demo?utm_source=x&session_id=fixture",
        ]
        src = {"rows": [{"text": " ".join(private)}]}
        self.assertEqual(reader_links(src), [])
        self.assertEqual(collect_links(src), private)
        for target in private:
            with self.subTest(target=target):
                self.assertIsNone(reader_public_url(target))

    def test_unfiltered_links_in_reader_guides_are_rejected(self):
        for field in ("revisions", "routes", "glossary", "projects"):
            for url in (
                "https://docs.example.org/guide?utm_source=fixture",
                "https://docs.example.org/guide?password=fixture",
                "git@repo.internal:team/kernel.git",
            ):
                with self.subTest(field=field, url=url), self.assertRaises(ValueError):
                    validate_reader_manuscript(
                        {"chapters": [], field: [{"text": "See " + url}]}, set()
                    )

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
