# Model PR Optimization History

This directory stores PR-driven model optimization histories by serving
framework. These records are documentation, not installable per-model skills:
the directory acts as one queryable knowledge base for model-family PR evidence.

- `sglang/`: SGLang model histories and audits.
- `vllm/`: vLLM model histories and audits.
- `tensorrt_llm/`: TensorRT-LLM model histories and audits.
- `tokenspeed/`: TokenSpeed model histories and audits.
- `SKILL.md`: agent instructions for using this directory as knowledge.
- `scripts/query.py`: small local search helper for model slugs, doc paths, and
  keyword snippets.
- `open-pr-watch.md`: generated watch list for current open PRs that may affect
  benchmark, profiler, and model-history guidance.

Each model history is bilingual when practical (`README.zh.md` and
`README.en.md`) and should be grounded in inspected PR diffs, source files, and
validation/risk notes. SGLang, vLLM, TensorRT-LLM, and TokenSpeed entries use
the same timeline plus per-PR diff-card format whenever a model family has
upstream PR evidence.

Each framework index links both dossier languages. The PR coverage summary records
the commit checked for that model. A quiet family can have an older final PR.
Muse Spark has entries for all four frameworks. Muse Glimmer has separate SGLang
and vLLM entries, and TensorRT-LLM tracks Inkling in the `modeling_v2` path.

All four framework trees are rebuilt by
`tools/rebuild_model_pr_history_from_git.py` from upstream git history. Merged
PRs that already have an audited card keep that card verbatim; new and unmerged
PRs are fetched again, including closed PRs that may have reopened. Persisted
open/closed/error cache entries expire between runs; `--refetch-existing` also
bypasses the merged cache. Hand-written dated notes (a source-head
refresh, a backfill audit, or a reviewed kernel addendum) sit between the title
and `Implementation File Coverage` and survive regeneration. Read them first.
For a review dedicated to one PR, start its section with `## YYYY-MM-DD Title`,
a blank line and a canonical `[PR #123](https://github.com/owner/repo/pull/123)`
link. Exact-number and URL queries then return the review alongside its card.
A passing mention elsewhere does not qualify.

Previously cited open and closed PRs retain a state-labelled timeline row when
the upstream reference resolves. Before a long refresh, scan all open PR pages. Publish the compact watch view
with `--preview-per-repo 12` and use `--output /tmp/open-pr-watch.md` without the
preview option for a full local copy. Review the diff before using any open item.

Generated entries labeled **not a manual audit** are PR discovery inventories.
Read their full diffs and current callers before making optimization conclusions;
API file counts and snippets do not establish complete diff coverage. Existing
manual audit notes retain their original dates.

Quick queries:

```bash
python3 scripts/query.py --list
python3 scripts/query.py --framework sglang --model qwen3-core --paths-only
python3 scripts/query.py --framework vllm "qwen3 fused qk norm"
```

Optimization work should read the matching target-framework history before
patch planning, read competitor history when vLLM, TensorRT-LLM, or TokenSpeed
is the leading competitor, and save the short extracted evidence under
`history/model-pr-history-notes.md`.
