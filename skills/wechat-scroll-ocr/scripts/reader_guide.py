"""Public-facing teaching material for the renderer and its independent audit."""

from copy import deepcopy

from chat_links import reader_exclusions, reader_url, validate_reader_manuscript

FRONT = ("revisions", "routes", "glossary")
BACK = ("projects", "index")
TITLES = dict(
    revisions="本版新增与修订",
    routes="阅读路线",
    glossary="术语速查",
    projects="按问题找仓库",
    index="按问题查阅",
)
LINK_TITLE = "资料索引"


def required(item, field):
    value = item.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing reader field: {field}")
    return value


def guide_fields(item, key):
    if key == "index":
        return required(item, "terms"), ""
    return required(item, "title"), required(item, "text")


def replay_table(block):
    """Derive both views from one ordered, non-preemptive consumer per lane."""
    durations = block.get("durations")
    scenarios = block.get("scenarios")
    if (
        not isinstance(durations, list)
        or not durations
        or any(type(d) is not int or d <= 0 for d in durations)
    ):
        raise ValueError("Use positive integer replay durations")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Missing replay scenarios")
    rows, lanes = [], []
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            raise ValueError("Expected a replay scenario object")
        name = required(scenario, "name")
        if any(lane["name"] == name for lane in lanes):
            raise ValueError("Use distinct replay scenario names")
        ready = scenario.get("ready")
        gate = scenario.get("not_before", 0)
        if (
            not isinstance(ready, list)
            or len(ready) != len(durations)
            or any(type(t) is not int or t < 0 for t in [gate, *ready])
        ):
            raise ValueError("Provide nonnegative integer times for every replay step")
        segments, gaps = [], []
        finish = gate
        # Preserve work order even if a later item arrives first.
        for i, (arrival, duration) in enumerate(zip(ready, durations)):
            start = max(finish, arrival)
            if i and start > finish:
                gaps.append(start - finish)
            finish = start + duration
            segments.append(
                dict(start=start, end=finish, label=str(i + 1), accent=i % 2 == 0)
            )
        first = segments[0]["start"]
        rows.append(
            [
                name,
                str(first),
                str(len(gaps)),
                str(sum(gaps)),
                str(max(gaps, default=0)),
                str(finish),
            ]
        )
        lanes.append(dict(name=name, segments=segments))
    end = max(lane["segments"][-1]["end"] for lane in lanes)
    ticks = block.get("ticks", [0, end])
    if (
        not isinstance(ticks, list)
        or not ticks
        or any(type(t) is not int or not 0 <= t <= end for t in ticks)
        or ticks != sorted(set(ticks))
    ):
        raise ValueError("Use increasing replay ticks within the computed time axis")
    return {
        "type": "table",
        "headers": ["方案", "首次开始", "空档次数", "总空档", "最长空档", "完成时刻"],
        "rows": rows,
        "timeline": dict(
            title=required(block, "title"),
            unit=required(block, "unit"),
            end=end,
            ticks=ticks,
            lanes=lanes,
        ),
    }


def expand_case(item):
    """Reuse regular chapter blocks so evidence, typesetting and checks still apply."""
    yield {"type": "h2", "text": required(item, "title")}
    yield {"type": "p", "text": required(item, "problem")}
    for block in item.get("example", []):
        if block["type"] not in ("code", "steps", "table", "flow", "p", "replay"):
            raise ValueError("Unsupported example block")
        yield block
    yield {"type": "p", "text": required(item, "reasoning")}
    yield {"type": "box", "title": "怎样验证", "text": required(item, "check")}


def prepare_reader(manuscript, source):
    """Normalize an in-memory copy only. Never rewrite the evidence archive."""
    book = deepcopy(manuscript)
    excluded = reader_exclusions(source if source is not None else book)
    book["group"] = (
        required(book, "group") if book.get("show_group") is True else "技术专题"
    )

    def clean_url(item):
        safe = reader_url(required(item, "url"), excluded)
        if not safe:
            raise ValueError("Remove the restricted URL from the reader")
        item["url"] = safe

    ids = {required(ch, "id") for ch in book["chapters"]}
    for key in FRONT + BACK:
        entries = book.get(key, [])
        if not isinstance(entries, list) or not all(
            isinstance(e, dict) for e in entries
        ):
            raise ValueError(f"Expected a list of guide entries in {key}")
        for entry in entries:
            guide_fields(entry, key)
            targets = entry.get("chapters")
            if (
                not isinstance(targets, list)
                or not targets
                or any(not isinstance(cid, str) or cid not in ids for cid in targets)
                or len(set(targets)) != len(targets)
            ):
                raise ValueError(f"Missing, duplicate or unknown chapter in {key}")
            if "url" in entry:
                if key != "projects":
                    raise ValueError("Only project entries can have an external URL")
                clean_url(entry)
    for ch in book["chapters"]:
        for item in ch.get("sources", []):
            required(item, "title")
            clean_url(item)
        blocks = []
        for block in ch["blocks"]:
            if block["type"] == "case":
                blocks.extend(expand_case(block))
            else:
                blocks.append(block)
        ch["blocks"] = [
            replay_table(item) if item["type"] == "replay" else item for item in blocks
        ]
        for block in ch["blocks"]:
            if block["type"] == "steps":
                required(block, "title")
                required(block, "caption")
                steps = block.get("steps")
                if (
                    not isinstance(steps, list)
                    or not 2 <= len(steps) <= 5
                    or not all(isinstance(s, str) and s.strip() for s in steps)
                ):
                    raise ValueError("Use 2 to 5 short labels per diagram")
    validate_reader_manuscript(book, excluded)
    return book
