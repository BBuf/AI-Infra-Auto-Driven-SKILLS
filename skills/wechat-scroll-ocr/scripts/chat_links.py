"""Inventory links visible in a chat export, without opening or resolving them."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import parse_qsl, unquote_plus, urlsplit

FORGES = (
    r"(?:github\.com|gitlab\.com|gitee\.com|gitcode\.com|codeberg\.org|huggingface\.co)"
)
SCP = r"git@(?:[\w.-]+|\[[\da-f:.]+\]):"
START = re.compile(
    rf"(?<![A-Za-z0-9])(?:(?:https?|ssh|git)://|{SCP})|"
    rf"(?<![A-Za-z0-9_./@\\-])(?:www\.)?{FORGES}/(?=[^/\s]+/[^/\s])",
    re.I,
)
REMOTE_START = re.compile(rf"^(?:ssh://|git://|{SCP})", re.I)
SCHEME = re.compile(r"^https?://", re.I)
PAIR = {"(": ")", "[": "]", "{": "}"}
CLOSING = set(PAIR.values())
SEPARATORS = frozenset('<>"`“”‘’「」『』《》【】，。；！？：、（）')
CREDENTIAL_KEYS = {
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "token",
    "api_key",
    "apikey",
    "password",
    "passwd",
    "pwd",
    "passcode",
    "client_secret",
    "secret",
    "secret_access_key",
    "security_token",
    "signature",
    "sig",
    "x-amz-signature",
    "x-amz-security-token",
    "x-amz-credential",
    "x-goog-signature",
    "x-goog-credential",
    "x-auth-token",
    "xsec_token",
    "casa_token",
    "pass_ticket",
    "exportkey",
    "appmsg_token",
    "oauth_token",
    "share_token",
    "session_token",
    "sessionid",
    "session_id",
    "authorization",
}

# Remove only unambiguous campaign tags across hosts. Short keys such as "t"
# mean different things on different sites (e.g. a video timestamp).
CAMPAIGN_KEYS = {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid"}
SHARE_KEYS = {
    "mp.weixin.qq.com": {
        "scene",
        "subscene",
        "ascene",
        "from",
        "isappinstalled",
        "clicktime",
        "enterid",
        "uin",
        "sharer_uin",
        "sharer_shareinfo",
        "sharer_shareinfo_first",
        "srcid",
        "mpshare",
        "sharer_shareid",
    },
    "xiaohongshu.com": {
        "xsec_source",
        "app_platform",
        "app_version",
        "share_from_user_hidden",
        "share_from_user_id",
        "share_id",
        "share_source",
        "xhsshare",
        "shareuid",
        "timestamp",
        "source",
    },
    "bilibili.com": {
        "spm_id_from",
        "vd_source",
        "share_source",
        "share_medium",
        "share_plat",
        "share_session_id",
        "share_tag",
        "share_times",
    },
    "youtu.be": {"si"},
    "youtube.com": {"si"},
}


def _parsed(value, remote):
    """Return validated components; the original string is still the emitted target."""
    scp = re.match(SCP, value, flags=re.I) if remote else None
    if scp:
        value = "ssh://" + scp.group()[:-1] + "/" + value[scp.end() :]
    try:
        parts = urlsplit(value)
        _ = parts.port  # urlsplit checks the port lazily.
        schemes = ("ssh", "git") if remote else ("http", "https")
        if (
            parts.hostname
            and parts.scheme in schemes
            and (not remote or parts.path.strip("/"))
        ):
            return parts
    except ValueError:
        pass
    return None


def _target(value):
    if not START.match(value) or any(
        ch.isspace() or ord(ch) < 32 or ch in '<>"' for ch in value
    ):
        return None
    remote = bool(REMOTE_START.match(value))
    if not remote and not SCHEME.match(value):
        value = "https://" + value
    if _parsed(value, remote):
        return remote, value
    return None


def _bounded(text, start):
    """Return (destination, end) for Markdown or angle-bracket targets.

    A line break inside a delimited link can be layout wrapping. Never join prose
    paragraphs or guess how an incomplete destination continues.
    """
    if start and text[start - 1] == "<":
        closing = text.find(">", start)
        if closing < 0:
            return "", start + 1
        value = text[start:closing]
    elif text.endswith("](", 0, start):
        depth = 0
        closing = start
        while closing < len(text):
            char = text[closing]
            if char == "\\" and closing + 1 < len(text):
                closing += 2
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                if not depth:
                    break
                depth -= 1
            closing += 1
        if closing == len(text):
            return "", start + 1
        value = text[start:closing]
        value = re.sub(r"""[ \t]+(?:"[^"]*"|'[^']*'|\([^()]*\))$""", "", value)
        value = re.sub(r"\\([()])", r"\1", value)
    else:
        return None
    lines = [part.strip(" \t") for part in value.splitlines()]
    if not lines or any(not line or re.search(r'[\s<>"]', line) for line in lines):
        return "", start + 1
    if any(START.match(line) for line in lines[1:]):
        return "", start + 1
    return "".join(lines), closing + 1


def _scan(text):
    cursor = 0
    while match := START.search(text, cursor):
        start, end = match.span()
        enclosed = _bounded(text, start)
        if enclosed is not None:
            value, cursor = enclosed
        else:
            stack = []
            while end < len(text):
                ch = text[end]
                if ch.isspace() or ord(ch) < 32 or ch in SEPARATORS:
                    break
                if ch == "'" and start and text[start - 1] == "'":
                    break
                if ch in CLOSING:
                    if not stack or stack.pop() != ch:
                        break
                elif ch in PAIR:
                    stack.append(PAIR[ch])
                if ch in ",;" and START.match(text, end + 1):
                    break
                end += 1
            cursor = end
            value = text[start:end]
            for markup in ("**", "__", "~~", "*", "_"):
                if text.endswith(markup, 0, start) and value.endswith(markup):
                    value = value[: -len(markup)]
                    break
            opening = text[start - 1 : start] if start else ""
            closing = text[end : end + 1]
            delimited = bool(
                opening
                and closing
                and (
                    PAIR.get(opening) == closing
                    or (opening, closing)
                    in {('"', '"'), ("'", "'"), ("`", "`"), ("“", "”"), ("「", "」")}
                )
            )
            if not delimited:
                if value.endswith(("...", "…")):
                    continue
                value = value.rstrip(".,;:!?")
        target = _target(value)
        if target:
            yield target


def _row_boundaries(row, reviews, observed):
    replacements = {}
    for review in reviews:
        original = review["extracted"]
        literal = review.get("literal", original)
        targets = review.get("targets", [review.get("target")])
        if (
            not re.fullmatch(r"[0-9a-f]{64}", review.get("fingerprint", ""))
            or review["fingerprint"] != row.get("fingerprint")
            or not isinstance(literal, str)
            or not literal
            or literal not in row.get("text", "")
            or (False, original) not in observed
            or (False, original) not in set(_scan(literal))
            or not isinstance(review.get("evidence"), str)
            or not review["evidence"].strip()
            or not isinstance(targets, list)
            or not targets
        ):
            raise ValueError("Reviewed URL boundaries do not match the source message")
        for target in targets:
            if (
                not isinstance(target, str)
                or not SCHEME.match(target)
                or _target(target) != (False, target)
                or (
                    target not in literal
                    and not (
                        target.startswith("https://")
                        and target[len("https://") :] in literal
                    )
                )
            ):
                raise ValueError("A reviewed URL is absent from the visible address")
        if original in replacements and replacements[original] != targets:
            raise ValueError("Conflicting URL boundary reviews for one message")
        replacements[original] = targets
    return replacements


def _inventory(source):
    result = {}
    pending = {}
    for review in source.get("verified_url_boundaries", []):
        pending.setdefault(review["id"], []).append(review)
    for row in source.get("rows", []):
        items = (
            *row.get("screen_items_before", []),
            row,
            *row.get("screen_items_after", []),
        )
        for item in items:
            # Forward screenshots contain unverified OCR; their separate URL field
            # or verified_chat_links carries any address checked against the image.
            if item.get("kind") != "forward-ocr" and isinstance(item.get("text"), str):
                observed = list(_scan(item["text"]))
                reviews = pending.pop(row.get("id"), []) if item is row else []
                replacements = _row_boundaries(row, reviews, observed)
                for remote, url in observed:
                    if not remote and url in replacements:
                        result.update(
                            dict.fromkeys((False, u) for u in replacements[url])
                        )
                    else:
                        result[remote, url] = None
            if isinstance(item.get("url"), str):
                target = _target(item["url"].strip())
                if target:
                    result[target] = None
    if pending:
        raise ValueError("URL boundary review refers to a missing source message")
    # This field holds manually checked transcriptions of complete card/image targets.
    for url in source.get("verified_chat_links", []):
        target = _target(url) if isinstance(url, str) else None
        if not target:
            raise ValueError(
                "verified_chat_links must contain complete, confirmed web or Git targets"
            )
        result[target] = None
    return result


def collect_links(source) -> list[str]:
    """Exact HTTP(S) targets in first-seen order, preserving query strings and fragments."""
    return [url for remote, url in _inventory(source) if not remote]


def collect_remotes(source) -> list[str]:
    """Git clone addresses as copyable text, never HTTPS approximations."""
    return [url for remote, url in _inventory(source) if remote]


def _credential_query(parts):
    for params in (parts.query, *parts.fragment.split("?")):
        if any(
            value and key.lower() in CREDENTIAL_KEYS for key, value in parse_qsl(params)
        ):
            return True
    return False


def _public_host(host):
    """Exclude local names and non-public address literals without a DNS lookup."""
    host = host.lower().rstrip(".")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return (
            "." in host
            and host != "home.arpa"
            and not re.fullmatch(r"[\d.]+", host)
            and not host.endswith(
                (
                    ".localhost",
                    ".local",
                    ".localdomain",
                    ".lan",
                    ".internal",
                    ".intranet",
                    ".corp",
                    ".home",
                    ".home.arpa",
                )
            )
        )
    return address.is_global and not address.is_multicast


def reader_exclusions(source):
    """Include the original private address and any equivalent cleaned URL."""
    urls = source.get("reader_excluded_links", [])
    if not isinstance(urls, list) or not all(
        isinstance(u, str) and _target(u) for u in urls
    ):
        raise ValueError(
            "reader_excluded_links must be a list of complete web or Git addresses"
        )
    excluded = {_target(u)[1] for u in urls}
    return excluded | {safe for u in excluded if (safe := reader_public_url(u))}


def is_reader_remote(url, excluded=()) -> bool:
    parts = _parsed(url, remote=True)
    return bool(
        parts
        and url not in excluded
        and _public_host(parts.hostname)
        and parts.username in (None, "git")
        and parts.password is None
        and not _credential_query(parts)
    )


def _meeting_link(parts):
    host = parts.hostname.lower().rstrip(".")
    path = parts.path.lower()
    if host == "tel.meet":
        return True
    if host == "meet.google.com":
        return bool(
            re.fullmatch(r"/(?:[a-z]{3}-[a-z]{4}-[a-z]{3}|lookup/[^/]+)/?", path)
        )
    if host in {"teams.microsoft.com", "teams.live.com"}:
        return path.startswith(("/l/meetup-join/", "/meet/"))
    if host in {
        "meeting.tencent.com",
        "voovmeeting.com",
        "vc.feishu.cn",
        "vc.larksuite.com",
    }:
        return path.startswith(("/dm/", "/dw/", "/j/"))
    if host in {"zoom.us", "zoom.com", "zoom.com.cn"} or host.endswith(
        (".zoom.us", ".zoom.com", ".zoom.com.cn")
    ):
        return path.startswith(("/j/", "/s/", "/my/", "/w/", "/wc/join/"))
    if host.endswith(".webex.com"):
        return path.startswith(("/meet/", "/join/"))
    return False


def _without_tracking(url, parts):
    if not parts.query:
        return url
    host = parts.hostname.lower().rstrip(".").removeprefix("www.")
    site_keys = SHARE_KEYS.get(host, ())
    kept = []
    for field in parts.query.split("&"):
        # Preserve the original spelling, order, repeats, and bare flags. Rebuilding
        # with urlencode would change escapes, plus signs, and empty values.
        key = unquote_plus(field.partition("=")[0]).lower()
        if key.startswith("utm_") or key in CAMPAIGN_KEYS or key in site_keys:
            continue
        kept.append(field)
    query = "&".join(kept)
    if query == parts.query:
        return url
    base = url.partition("?")[0]
    _, marker, fragment = url.partition("#")
    return base + ("?" + query if query else "") + marker + fragment


def reader_public_url(url, excluded=()):
    """Filter a raw HTTP(S) address before removing tracking tags for publication."""
    if not isinstance(url, str) or not SCHEME.match(url) or not _target(url):
        return None
    parts = _parsed(url, remote=False)
    if (
        not parts
        or url in excluded
        or parts.username is not None
        or parts.password is not None
        or not _public_host(parts.hostname)
        or _meeting_link(parts)
    ):
        return None
    if not _credential_query(parts):
        cleaned = _without_tracking(url, parts)
        return None if cleaned in excluded else cleaned
    # These publishers identify the article in the path alone. An unrelated
    # signed URL may identify private content even after its signature is gone.
    host = parts.hostname.lower().rstrip(".")
    if (
        host in {"www.xiaohongshu.com", "xiaohongshu.com"}
        and re.fullmatch(r"/(?:explore|discovery/item)/[a-fA-F0-9]{24}/?", parts.path)
    ) or (
        host == "ieeexplore.ieee.org"
        and re.fullmatch(r"/(?:abstract/)?document/[0-9]+/?", parts.path)
    ):
        article = parts._replace(query="", fragment="").geturl()
        if article not in excluded:
            return article
    return None


# Retain the original import for the period selector and existing renderers.
reader_url = reader_public_url


def is_reader_link(url, excluded=()) -> bool:
    return isinstance(url, str) and reader_url(url, excluded) == url


def validate_reader_manuscript(book, excluded):
    """Check user-authored URLs wherever the manuscript could print or link them."""

    def check(value):
        if isinstance(value, str):
            for remote, url in _scan(value):
                allowed = (
                    is_reader_remote(url, excluded)
                    if remote
                    else is_reader_link(url, excluded)
                )
                if not allowed:
                    raise ValueError(
                        "Replace a private or credential-bearing address in the reader text"
                    )
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, dict):
            for item in value.values():
                check(item)

    for key in (
        "title",
        "running_title",
        "subtitle",
        "collection",
        "group",
        "period",
        "author",
        "cover_lines",
        "cover_note",
        "cover_stages",
        "provenance",
        "parts",
        "index",
        "revisions",
        "routes",
        "glossary",
        "projects",
    ):
        check(book.get(key))
    for chapter in book["chapters"]:
        for key in ("title", "lead", "question", "blocks"):
            check(chapter.get(key))
        for source in chapter.get("sources", []):
            check(source["title"])
            if not is_reader_link(source["url"], excluded):
                raise ValueError("Supply a public, credential-free chapter source URL")


def reader_links(source) -> list[str]:
    excluded = reader_exclusions(source)
    return list(
        dict.fromkeys(
            safe
            for url in collect_links(source)
            if (safe := reader_url(url, excluded)) is not None
        )
    )


def reader_remotes(source) -> list[str]:
    excluded = reader_exclusions(source)
    return [url for url in collect_remotes(source) if is_reader_remote(url, excluded)]
