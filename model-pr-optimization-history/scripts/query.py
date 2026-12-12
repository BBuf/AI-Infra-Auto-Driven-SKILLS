#!/usr/bin/env python3
"""Query the model PR optimization history knowledge base."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO_TO_FRAMEWORK = {
    "sgl-project/sglang": "sglang",
    "vllm-project/vllm": "vllm",
    "nvidia/tensorrt-llm": "tensorrt_llm",
    "lightseekorg/tokenspeed": "tokenspeed",
}
FRAMEWORKS = tuple(REPO_TO_FRAMEWORK.values())
LANG_TO_FILES = {
    "en": ("README.en.md",),
    "zh": ("README.zh.md",),
    "both": ("README.en.md", "README.zh.md"),
}


# Checkpoint IDs and implementation class names can join words or add versions.
CHECKPOINT_ALIASES = {
    "reflectionbeam": "beam",
    "reflectionaibeam": "beam",
    "musespark": "muse-spark",
    "museglimmer": "muse-glimmer",
    "ernie55": "ernie55",
    "gigachat": "gigachat",
    "interns2": "intern-s2",
    "loopcoder": "iquest",
    "iquest": "iquest",
    "phi4reasoningvision15b": "phi4-reasoning-vision",
    "phi4forcausallmv": "phi4-reasoning-vision",
    "liquidailfm": "lfm",
    "lfm2": "lfm",
    "lfm3": "lfm",
    "minicpm": "minicpm",
    "unlimitedocr": "unlimited-ocr",
    "paddleocrvl": "paddleocr-vl",
    "mistrallarge4": "mistral-large-4",
    "nemotronshortcut": "nemotron-shortcut",
    "nemotron35decision": "nemotron-decision",
    "nemotrondecision": "nemotron-decision",
    "nemotron3super": "nemotron-super",
    "nemotronh": "nemotron-super",
    "step35flash": "step35",
    "step37flash": "step37",
    "bailingmoev3": "ling3",
    "inclusionailing30": "ling3",
    "inclusionailing31": "ling3",
}


@dataclass(frozen=True)
class Doc:
    framework: str
    model: str
    path: Path
    text: str


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _tokenize(value: str) -> list[str]:
    tokens = [token for token in re.split(r"[^a-z0-9]+", value.lower()) if token]
    return list(dict.fromkeys(tokens))


def _preferred_model_slugs(query: str) -> tuple[str, ...]:
    normalized = query.lower().replace("_", "-")
    compact = re.sub(r"[^a-z0-9]+", "", normalized)
    ocr = re.fullmatch(r"(?:deepseekai)?deepseekocr(2)?(?:forcausallm)?", compact)
    if ocr:
        return ("deepseek-ocr-2" if ocr[1] else "deepseek-ocr",)
    # Published checkpoint names can have distinct implementation and recipe histories.
    if "qwen38flashnext" in compact:
        return ("qwen4-exp", "qwen38")
    if "qwen3827b" in compact:
        return ("qwen35", "qwen38")
    if "qwen3627b" in compact or "qwen3635ba3b" in compact:
        return ("qwen36", "qwen35")
    if re.search(r"(?:^|/)qwen4(?:-35b-a3b(?:-[a-z0-9.]+)*)?$", normalized):
        return ("qwen4", "qwen4-exp")
    if "qwen4exp" in compact:
        return ("qwen4-exp",)
    if re.search(r"(?:^|[/\s])ling-?3[.-]\d+\b", normalized):
        return ("ling3",)
    if re.search(r"qwen3[.-]?8\b", normalized):
        return ("qwen38",)
    if re.search(r"deepseek-v4\.1|dsv4\.1|deepseek-v41|dsv41", normalized):
        return ("deepseek-v41",)
    if re.search(r"(?:^|[/\-\s])(?:hy4|hunyuan-v4|hy-v4)", normalized):
        return ("hunyuan4",)
    if "glm-5" in normalized or "glm5" in normalized:
        return ("glm5-glm51",)
    if "qwen3.5" in normalized or "qwen3-5" in normalized or "qwen35" in normalized:
        return ("qwen35",)
    if "qwen3-next" in normalized:
        return ("qwen3-next",)
    if "qwen3-coder" in normalized:
        return ("qwen3-coder",)
    if "qwen3-vl" in normalized or "qwen-vl" in normalized or "qwen3-omni" in normalized:
        return ("qwen-vlm-omni-asr",)
    if re.search(r"qwen3[.-]?6\b", normalized):
        return ("qwen36",)
    for alias, slug in CHECKPOINT_ALIASES.items():
        if alias in compact:
            return (slug,)
    if re.search(r"(?:^|[/\-\s])qwen3-\d", normalized):
        return ("qwen3-core",)
    return ()


def _frameworks(selected: str | None) -> list[str]:
    if selected:
        return [selected]
    return list(FRAMEWORKS)


def _model_dirs(framework: str, selected: str | None) -> list[Path]:
    root = ROOT / framework
    if not root.exists():
        return []
    if selected:
        target = root / _slugify(selected)
        if target.is_dir():
            return [target]
        preferred = _preferred_model_slugs(selected)
        if preferred:
            if preferred[0] == "qwen4" and not (root / "qwen4").is_dir():
                return []
            return [root / slug for slug in preferred if (root / slug).is_dir()]
        tokens = _tokenize(selected)
        return [
            path
            for path in sorted(root.iterdir())
            if path.is_dir() and any(token in path.name.lower() for token in tokens)
        ]
    return [path for path in sorted(root.iterdir()) if path.is_dir()]


def _docs(framework: str | None, model: str | None, lang: str) -> list[Doc]:
    docs: list[Doc] = []
    for fw in _frameworks(framework):
        for model_dir in _model_dirs(fw, model):
            for filename in LANG_TO_FILES[lang]:
                path = model_dir / filename
                if path.exists():
                    docs.append(
                        Doc(
                            framework=fw,
                            model=model_dir.name,
                            path=path,
                            text=path.read_text(encoding="utf-8"),
                        )
                    )
    return docs


def _list_models(framework: str | None) -> None:
    for fw in _frameworks(framework):
        root = ROOT / fw
        if not root.exists():
            continue
        for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            print(f"{fw}/{model_dir.name}")


def _print_paths(docs: list[Doc]) -> None:
    for doc in docs:
        print(doc.path.relative_to(ROOT))


def _score(doc: Doc, terms: list[str], preferred_models: tuple[str, ...] = ()) -> int:
    haystack = f"{doc.framework} {doc.model} {doc.path.name}\n{doc.text}".lower()
    model_slug = doc.model.lower()
    score = 0
    if model_slug in preferred_models:
        score += 100000
    for term in terms:
        slug_term = _slugify(term)
        score += haystack.count(term) * 2
        if slug_term and slug_term in model_slug:
            score += 1000
            if any(char.isdigit() for char in slug_term):
                score += 5000
        if term in doc.framework:
            score += 10
    return score


def _matching_lines(doc: Doc, terms: list[str], limit: int = 6) -> list[str]:
    matches: list[str] = []
    for line_no, line in enumerate(doc.text.splitlines(), 1):
        lowered = line.lower()
        if any(term in lowered for term in terms):
            compact = re.sub(r"\s+", " ", line).strip()
            if compact:
                matches.append(f"{doc.path.relative_to(ROOT)}:{line_no}: {compact[:220]}")
        if len(matches) >= limit:
            break
    if matches:
        return matches

    fallback: list[str] = []
    for line_no, line in enumerate(doc.text.splitlines(), 1):
        if line.startswith("## ") or line.startswith("### PR #"):
            fallback.append(f"{doc.path.relative_to(ROOT)}:{line_no}: {line.strip()[:220]}")
        if len(fallback) >= limit:
            break
    return fallback


def _review_note(doc: Doc, query: str) -> re.Match[str] | None:
    """Find a dated preamble dedicated to this PR, excluding incidental mentions."""
    repo = next(repo for repo, framework in REPO_TO_FRAMEWORK.items() if framework == doc.framework)
    link = re.escape(f"https://github.com/{repo}/pull/{query[1:]}")
    review = re.compile(
        rf"^## \d{{4}}-\d{{2}}-\d{{2}} [^\n]+\n\n"
        rf"\[PR {query}\]\({link}\).*?(?=^#{{1,3}} |\Z)",
        re.M | re.S | re.I,
    )
    boundary = re.search(r"^## (?:Implementation File Coverage|模型实现文件覆盖)$", doc.text, re.M)
    return review.search(doc.text, 0, boundary.start() if boundary else len(doc.text))


def _search(docs: list[Doc], query: str, limit: int, paths_only: bool = False) -> None:
    if re.fullmatch(r"#[0-9]+", query):
        card = re.compile(rf"^#{{2,3}} PR {query}\b.*?(?=^#{{1,3}} |\Z)", re.M | re.S)
        matches = [
            (doc, match, _review_note(doc, query))
            for doc in docs
            if (match := card.search(doc.text))
        ]
        # The same PR can occur under several model families. Show the one
        # carrying the dedicated review first, even when --limit is 1.
        matches.sort(key=lambda item: item[2] is None)
        for doc, match, review in matches[:limit]:
            path = doc.path.relative_to(ROOT)
            if paths_only:
                print(path)
            else:
                print(f"## {doc.framework}/{doc.model} ({doc.path.name})")
                for section in (review, match):
                    if section is None:
                        continue
                    line = doc.text.count("\n", 0, section.start()) + 1
                    print(f"Read: {path}:{line}\n")
                    print(section.group().rstrip(), end="\n\n")
        return

    terms = _tokenize(query)
    if not terms:
        for doc in docs[:limit]:
            print(doc.path.relative_to(ROOT))
        return

    preferred = _preferred_model_slugs(query)
    priority = {slug: rank for rank, slug in enumerate(preferred)}
    scored = [
        (score, doc)
        for doc in docs
        if (score := _score(doc, terms, preferred)) > 0
    ]
    scored.sort(key=lambda item: (
        priority.get(item[1].model, len(preferred)), -item[0], str(item[1].path)
    ))

    for score, doc in scored[:limit]:
        if paths_only:
            print(doc.path.relative_to(ROOT))
            continue
        print(f"## {doc.framework}/{doc.model} ({doc.path.name}) score={score}")
        print(f"Read: {doc.path.relative_to(ROOT)}")
        for line in _matching_lines(doc, terms):
            print(f"- {line}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Query PR-driven model optimization history docs."
    )
    parser.add_argument("query", nargs="*", help="Search terms, model name, PR, or file path")
    parser.add_argument("--list", action="store_true", help="List framework/model slugs")
    parser.add_argument("--framework", choices=FRAMEWORKS, help="Restrict to one framework")
    parser.add_argument("--model", help="Restrict to one model-family slug")
    parser.add_argument(
        "--lang",
        choices=tuple(LANG_TO_FILES),
        default="en",
        help="Select English, Chinese, or both docs",
    )
    parser.add_argument("--paths-only", action="store_true", help="Only print matching doc paths")
    parser.add_argument("--limit", type=int, default=10, help="Maximum search results")
    args = parser.parse_args()

    if args.list:
        _list_models(args.framework)
        return 0

    query = " ".join(args.query).strip()
    framework = args.framework
    pr_url = re.fullmatch(
        r"https?://github\.com/([^/?#]+/[^/?#]+)/pull/(\d+)(?:/(?:files|commits)?)?(?:[?#].*)?",
        query, re.IGNORECASE,
    )
    if pr_url:
        upstream = REPO_TO_FRAMEWORK.get(pr_url[1].lower())
        if upstream is None or (framework and upstream != framework):
            return 0
        framework = upstream
        query = f"#{pr_url[2]}"

    selected = args.model
    if not selected and (args.paths_only or len(query.split()) == 1) and _preferred_model_slugs(query):
        selected = query
    docs = _docs(framework, selected, args.lang)
    if args.paths_only and (not query or selected and not args.model):
        _print_paths(docs[:args.limit] if query else docs)
        return 0

    if not query and args.model:
        query = args.model
    if not query:
        parser.error("provide a query, --model, --paths-only, or --list")

    _search(docs, query, args.limit, paths_only=args.paths_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
