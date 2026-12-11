"""Reconcile a separate, run-owned history capture against an exact native transcript."""

import re
from collections import defaultdict

import report_workflow as workflow


def normalized(value):
    return "".join(ch for ch in value.casefold() if ch.isalnum())


def page_headers(cache):
    """Keep native sender/time pairs only when both share the same visual baseline."""
    from history import timestamp

    if not cache.get("width"):
        return []
    lines = cache["lines"]
    stamps = [
        (i, item, parsed)
        for i, item in enumerate(lines)
        if (parsed := timestamp(item, cache["width"]))
    ]
    result = []
    for pos, (index, line, (when, prefix)) in enumerate(stamps):
        y = line["y"] + line["height"] / 2
        senders = {
            normalized(other["text"])
            for other in lines
            if other["x"] + other["width"] < cache["width"] * 0.63
            and abs(other["y"] + other["height"] / 2 - y)
            < max(6, line["height"] * 0.65)
        }
        if prefix:
            senders.add(normalized(prefix))
        stop = stamps[pos + 1][0] if pos + 1 < len(stamps) else len(lines)
        texts = [
            normalized(ln["text"]) for ln in lines[index + 1 : stop] if ln["y"] > y
        ]
        for sender in senders:
            if sender:
                result.append((when.strftime("%Y-%m-%d %H:%M"), sender, texts))
    return result


def header_matches(pages, rows):
    by_header = defaultdict(list)
    by_clock = defaultdict(list)
    for row in rows:
        when = row.get("date", "") + " " + row.get("time", "")
        by_header[(when, normalized(row.get("sender", "")))].append(row)
        by_clock[when].append(row)
    result = {}
    for name, page in pages.items():
        refs = {}
        for when, sender, lines in page["headers"]:
            candidates = by_header.get((when, sender), [])
            # Display aliases and the native-copy nick can differ. A complete short
            # body plus an exact clock uniquely identifies a row without an alias guess.
            for literal in lines:
                if len(literal) < 2:
                    continue
                same = [
                    r
                    for r in by_clock.get(when, [])
                    if normalized(r["text"]) == literal
                ]
                if len(same) == 1:
                    key = same[0]["id"]
                    refs[key] = {"id": key, "header": [when, sender], "text": literal}
            for row in candidates:
                body = normalized(row.get("text", ""))
                literal = next(
                    (
                        line
                        for line in sorted(lines, key=len, reverse=True)
                        if line
                        and line in body
                        and sum(line in normalized(r["text"]) for r in candidates) == 1
                    ),
                    "",
                )
                if not literal and len(candidates) != 1:
                    continue
                refs[row["id"]] = {
                    "id": row["id"],
                    "header": [when, sender],
                    "text": literal,
                }
        # Metadata alone can confirm a sparse page only when two independent
        # records match. A unique short body plus its sender and clock suffices.
        if len({tuple(ref["header"]) for ref in refs.values()}) < 2:
            refs = {key: ref for key, ref in refs.items() if ref["text"]}
        result[name] = refs
    return result


def page_catalog(run, archive):
    meta = workflow.json_file(workflow.child_file(run, "run.json"))
    capture = archive["capture"]
    if (
        meta.get("origin") != workflow.HISTORY
        or capture.get("origin") != workflow.NATIVE
        or not re.fullmatch(r"[a-f0-9]{32}", meta.get("runId", ""))
        or meta["runId"] == capture["runId"]
        or meta["stop"] == "running"
        or any(meta.get(k) != archive.get(k) for k in ("group", "start", "end"))
    ):
        raise ValueError(
            "Supplementary capture must belong to this same group and requested period"
        )
    manifest = workflow.child_file(run, "pages.jsonl")
    inventory = workflow.image_inventory(run, meta)
    page_rows = workflow.json_lines(manifest)
    if meta.get("auxiliaryImages"):
        for x in meta["auxiliaryImages"]:
            page_rows.append(dict(x, ocr="candidate/ocr.json"))
    pages = {}
    for row in page_rows:
        name = row["image"]
        cache = workflow.json_file(workflow.child_file(run, row["ocr"]))
        recorded = cache.get("sha256")
        if name == "candidate/body.png" and not recorded:
            # A weak-seam candidate precedes normal page admission and has no
            # embedded cache hash. Its image digest is in the run's auxiliary list.
            recorded = inventory[name]
        if row["sha256"] != recorded or inventory[name] != row["sha256"]:
            raise ValueError(f"Image/OCR hash mismatch on {name}")
        pages[name] = {
            "lines": [normalized(line["text"]) for line in cache["lines"]],
            "headers": page_headers(cache),
        }
    header = dict(
        evidenceRunId=meta["runId"],
        nativeRunId=capture["runId"],
        pagesSha256=workflow.hash_file(manifest),
    )
    return header, inventory, pages


def page_matches(pages, rows):
    """Search source records once for anchor strings observed in supplementary OCR."""
    wanted = defaultdict(set)
    prefix_length = 6
    for name, page in pages.items():
        for line in page["lines"]:
            if len(line) < prefix_length or not any(ch.isalpha() for ch in line):
                continue
            # Long OCR lines frequently contain a single misread code identifier.
            pieces = {line}
            if len(line) >= 16:
                pieces.update(
                    line[start : start + 12] for start in range(0, len(line) - 11, 8)
                )
            for piece in pieces:
                wanted[piece[:prefix_length]].add((piece, name))
    candidates = defaultdict(dict)
    for row in rows:
        value = normalized(row.get("text", ""))
        keys = {
            value[i : i + prefix_length] for i in range(len(value) - prefix_length + 1)
        }
        for key in keys:
            for piece, name in wanted.get(key, ()):
                if piece in value:
                    seen = candidates[name].setdefault(piece, set())
                    # A non-unique anchor cannot supply a useful unique message ID.
                    if len(seen) < 2:
                        seen.add(row["id"])
    matched = {}
    headers = header_matches(pages, rows)
    for name in pages:
        refs = {}
        for piece, ids in sorted(
            candidates[name].items(), key=lambda x: (-len(x[0]), x[0])
        ):
            if len(ids) == 1:
                ident = next(iter(ids))
                refs.setdefault(ident, {"id": ident, "text": piece})
        matched[name] = list(refs.values())[:5] or list(headers[name].values())[:5]
    return matched


def review_evidence(args):
    source = workflow.json_file(args.source)
    run = workflow.checked_root(args.evidence_run)
    header, assets, pages = page_catalog(run, source)
    matches = page_matches(pages, source["rows"])
    gaps = [name for name, refs in matches.items() if not refs]
    workflow.atomic_json(
        args.out,
        dict(
            header,
            source_messages_verified=False,
            media_verified=False,
            gaps=gaps,
            pages=[
                {"image": name, "sha256": assets[name], "refs": matches[name]}
                for name in pages
            ],
        ),
        create=True,
    )
    print(
        f"Matched {len(pages)-len(gaps)}/{len(pages)} pages. Review text continuity and media before cleanup."
    )


def clean_evidence(args):
    native = workflow.checked_root(args.run)
    evidence = workflow.checked_root(args.evidence_run)
    if native == evidence:
        raise ValueError("The PDF and supplementary capture must use distinct run IDs")
    with workflow.capture_lock(native), workflow.capture_lock(evidence):
        _, proof = workflow.verified_capture(native, args)
        source = workflow.json_file(args.source)
        header, assets, pages = page_catalog(evidence, source)
        review = workflow.json_file(args.review)
        if (
            any(review.get(k) != v for k, v in header.items())
            or review.get("source_messages_verified") is not True
            or review.get("media_verified") is not True
            or review.get("gaps") != []
        ):
            raise ValueError(
                "Supplementary screenshot review is incomplete or refers to another export"
            )
        checked = review["pages"]
        if len(checked) != len(pages) or {item["image"] for item in checked} != set(
            pages
        ):
            raise ValueError("Screenshot review must cover every captured page")
        texts = {row["id"]: normalized(row.get("text", "")) for row in source["rows"]}
        validated_headers = header_matches(pages, source["rows"])
        for item in checked:
            name = item["image"]
            if assets[name] != item.get("sha256") or not item.get("refs"):
                raise ValueError(f"Incomplete source references on {name}")
            for ref in item["refs"]:
                if "header" in ref:
                    if ref != validated_headers[name].get(ref["id"]):
                        raise ValueError(f"Unconfirmed source headers on {name}")
                    continue
                piece = normalized(ref["text"])
                if (
                    len(piece) < 4
                    or piece not in texts[ref["id"]]
                    or not any(piece in ln for ln in pages[name]["lines"])
                ):
                    raise ValueError(f"Unconfirmed message anchor on {name}")
        audit = workflow.json_file(args.audit)
        embedded = {img["sha256"] for img in audit.get("images", [])} | set(
            proof["supersededPreviews"]
        )
        if audit["checks"].get("images_embedded") is not True or any(
            digest not in embedded
            for name, digest in assets.items()
            if workflow.MEDIA.fullmatch(name)
        ):
            raise ValueError(
                "Supplementary media crops have not all been verified in this PDF"
            )
        evidence_proof = dict(
            proof,
            runId=header["evidenceRunId"],
            nativeRunId=proof["runId"],
            ownedImagesDigest=workflow.json_hash(assets),
            imageCount=len(assets),
            reviewSha256=workflow.hash_file(args.review),
        )
        workflow.release_images(
            evidence,
            assets,
            evidence_proof,
            check_only=getattr(args, "check_only", False),
        )
