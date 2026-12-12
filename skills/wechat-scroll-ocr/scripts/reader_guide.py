"""Public-facing teaching material for the renderer and its independent audit."""

from copy import deepcopy

from chat_links import reader_exclusions, reader_url, validate_reader_manuscript

FRONT = ("routes", "glossary")
BACK = ("projects", "index")
TITLES = dict(
    routes="阅读路线", glossary="术语速查", projects="按问题找仓库", index="按问题查阅"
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


def expand_case(item):
    """Reuse regular chapter blocks so evidence, typesetting and checks still apply."""
    yield {"type": "h2", "text": required(item, "title")}
    yield {"type": "p", "text": required(item, "problem")}
    for block in item.get("example", []):
        if block["type"] not in ("code", "steps", "table", "flow", "p"):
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
        for entry in book.get(key, []):
            guide_fields(entry, key)
            targets = entry.get("chapters")
            if (
                not isinstance(targets, list)
                or not targets
                or any(cid not in ids for cid in targets)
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
        ch["blocks"] = blocks
        for block in blocks:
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
