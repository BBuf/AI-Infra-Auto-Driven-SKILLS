"""Bind private capture/media review to a verified knowledge reader before release."""

from collections import defaultdict

import report_workflow as wf


def draft(run, source_path):
    meta, assets, _, rows, binding = wf.verified_run_source(run, source_path)
    by_sha = defaultdict(set)
    for row in rows:
        for item in row.get("images", []):
            if isinstance(item, dict) and item.get("sha256"):
                by_sha[item["sha256"]].add(row["id"])
    source_media = wf.child_file(run, "media.jsonl")
    details = (
        {it["image"]: it for it in wf.json_lines(source_media)}
        if source_media.exists()
        else {}
    )
    media = []
    for name, digest in sorted(assets.items()):
        if not wf.MEDIA.fullmatch(name):
            continue
        info = details.get(name, {})
        refs = by_sha[digest] | {v["id"] for v in info.get("supersededBy", [])}
        item = dict(
            path=name,
            sha256=digest,
            source_records=sorted(refs),
            disposition="pending",
            concepts=[],
            note="",
        )
        # The native source verifier has already checked every underlying candidate ID/date.
        if info.get("status") == "outside-range":
            item.update(
                disposition="outside-scope", note="原生消息的时间均在请求区间之外。"
            )
        media.append(item)
    return (
        dict(
            schema="reader-capture-review-v1",
            runId=meta["runId"],
            source_sha256=wf.hash_file(source_path),
            source_rows_sha256=binding["rowsDigest"],
            asset_sha256=binding["ownedImagesDigest"],
            registered_images=len(assets),
            frames_reviewed=False,
            source_review_note="",
            media=media,
        ),
        assets,
    )


def review(args):
    run = wf.checked_root(args.run)
    with wf.capture_lock(run):
        proposed, _ = draft(run, args.source)
        wf.atomic_json(args.out, proposed, create=True)
    print(
        f"Capture review includes {proposed['registered_images']} images and {len(proposed['media'])} media entries"
    )


def clean(args, verify):
    from reader_audit import array_file, unique_ids

    run = wf.checked_root(args.run)
    with wf.capture_lock(run):
        expected, assets = draft(run, args.source)
        reviewed = wf.json_file(args.review)
        for key in (
            "schema",
            "runId",
            "source_sha256",
            "source_rows_sha256",
            "asset_sha256",
            "registered_images",
        ):
            if reviewed.get(key) != expected[key]:
                raise ValueError(
                    "Capture review refers to another source or run revision"
                )
        if (
            reviewed.get("frames_reviewed") is not True
            or not reviewed.get("source_review_note", "").strip()
        ):
            raise ValueError("Original capture/frame review is pending")
        by_name = unique_ids(reviewed["media"], "path")
        if set(by_name) != {it["path"] for it in expected["media"]}:
            raise ValueError("Unreviewed or unknown media entries")
        concepts = unique_ids(array_file(args.concepts, "concepts"))
        for item in expected["media"]:
            field = by_name[item["path"]]
            if any(item[k] != field.get(k) for k in ("sha256", "source_records")):
                raise ValueError("Media review provenance differs from the run")
            status = field["disposition"]
            refs = field.get("concepts", [])
            if (
                status
                not in ("explained", "duplicates-text", "nontechnical", "outside-scope")
                or not field.get("note", "").strip()
                or any(k not in concepts for k in refs)
            ):
                raise ValueError("Unresolved image meaning: " + item["path"])
            if status == "outside-scope" and item["disposition"] != "outside-scope":
                raise ValueError("Date exclusion lacks verified native source evidence")
            if status in ("explained", "duplicates-text") and (
                not refs
                or not set(item["source_records"]).intersection(
                    ref for key in refs for ref in concepts[key]["refs"]
                )
            ):
                raise ValueError(
                    "The image has no matching reader concept and source record"
                )
        audit = wf.json_file(args.audit)
        recomputed = verify(args, source_images=set(assets.values()))
        if audit != recomputed:
            raise ValueError(
                "The published PDF or its manuscript/evidence changed after reader verification"
            )
        proof = dict(
            runId=expected["runId"],
            ownedImagesDigest=expected["asset_sha256"],
            sourceSha256=expected["source_sha256"],
            pdfSha256=audit["sha256"]["pdf"],
            imageCount=len(assets),
            readerAuditSha256=wf.hash_file(args.audit),
            reviewSha256=wf.hash_file(args.review),
        )
        wf.release_images(run, assets, proof, check_only=args.check_only)
