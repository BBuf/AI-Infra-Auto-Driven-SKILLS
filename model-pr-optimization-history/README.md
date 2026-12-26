# Model PR Optimization History

Run a search from this directory, or open a model in
[SGLang](sglang/), [vLLM](vllm/), [TensorRT-LLM](tensorrt_llm/) or
[TokenSpeed](tokenspeed/). The [open PR list](open-pr-watch.md) tracks proposals
separately.

On December 26 we checked how four changes behave on small inputs. Each
note links to the code and describes the limits of the CPU check.

| Model | What to reproduce | Notes |
| --- | --- | --- |
| SGLang Qwen3.5 and Qwen4 | A draft can use the right KV slots and still miss the image offset. | [EN](sglang/qwen35/README.en.md) · [中文](sglang/qwen35/README.zh.md) |
| vLLM PaddleOCR-VL | A budget of 65 tokens across four image slots exposes a rounding error that 64 hides. | [EN](vllm/paddleocr-vl/README.en.md) · [中文](vllm/paddleocr-vl/README.zh.md) |
| TensorRT-LLM GLM-5.2 | Either determinism flag can change target selection on four B300s. | [EN](tensorrt_llm/glm5-glm51/README.en.md) · [中文](tensorrt_llm/glm5-glm51/README.zh.md) |
| TokenSpeed GLM-5.4 | Two rotary tables read three times each need only two indexed reads per forward. | [EN](tokenspeed/glm5-glm51/README.en.md) · [中文](tokenspeed/glm5-glm51/README.zh.md) |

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

Generated entries list matching files and excerpts. GitHub can omit or
truncate patches. Check the complete diff and the current caller before
drawing conclusions about performance. Dated reviews keep the original
validation scope.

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
