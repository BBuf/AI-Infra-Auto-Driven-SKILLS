---
name: model-pr-history-knowledge
description: Use when an SGLang, vLLM, TensorRT-LLM, or TokenSpeed serving/model optimization task needs prior model-family PR evidence. Query and read the PR-driven history docs under model-pr-optimization-history before choosing source paths, fast paths, kernel/fusion ideas, regression risks, or validation lanes.
---

# Model PR History Knowledge

This is a PR-driven knowledge base for model optimization history. It is not a
set of per-model skills. Each model family keeps bilingual docs with inspected
PR diffs, implementation file coverage, timelines, changed files, code excerpts,
and validation/risk notes.

Use it before patching model-specific serving paths, choosing an optimization
target, or explaining why a framework already has a faster path.

Use the maintained [source contracts](../docs/upstream-source-contracts.md)
when applying historical evidence to a current branch. The review/history
corpora retain their own capture dates; they do not certify today's dispatch
or numerical defaults. For kernel replacements, verify that the real model
executes the candidate before treating end-to-end tests as coverage.

Check the upstream object type and current PR state before using a reference.
A closed issue is not a merged PR, and a PR number in a commit's subject may
refer to an issue or an earlier change. Metadata refresh does not renew a diff
review or a benchmark result.

Generated entries labeled **not a manual audit** are PR discovery inventories.
Read their full diffs and current callers before making optimization conclusions;
API file counts and snippets do not establish complete diff coverage. Existing
manual audit notes retain their original dates. The source-contract
refresh covers the named dispatch paths. Each dossier records its own PR coverage. For current
V4.1 work, follow `deepseek_v4_mhc.py` and `deepseek_v4_boundary.py` as well as
the historical monolithic model path; a subject-filtered V4.1 inventory can
miss generic refactors that changed its dispatch.

## What to verify in a trace or reproduction

These four December 12 reviews combine full diffs with current callers.
The checks use CPU fixtures or dispatch stubs. Timing reported by an upstream
author is labeled separately.

| Symptom | Start here | Decisive observation |
| --- | --- | --- |
| Reload cannot find a successor weight | [SGLang DeepSeek V4.1](sglang/deepseek-v41/README.en.md) | Compare parameter names and identities before and after linking the layers twice. |
| The same 32-row request uses different HC kernels | [vLLM Qwen4Exp](vllm/qwen4-exp/README.en.md) | Record actual rows at the call site, GPU family, LoRA wrapping and batch-invariance settings. |
| Draft validation reports missing pages | [TensorRT-LLM Kimi K3.1](tensorrt_llm/kimi/README.en.md) | Compute the first required ledger block from both committed and published positions. |
| Indexer sharding is enabled but absent in traces | [TokenSpeed DeepSeek V4.1](tokenspeed/deepseek-v41/README.en.md) | Check the row threshold and the compressed visible history separately. |

## Query

Run commands from this directory:

```bash
python3 scripts/query.py --list
python3 scripts/query.py --limit 1 https://github.com/sgl-project/sglang/pull/55930
python3 scripts/query.py --lang zh --limit 1 https://github.com/lightseekorg/tokenspeed/pull/4474
python3 scripts/query.py --framework sglang --model qwen3-core --paths-only
python3 scripts/query.py --framework sglang --model qwen3-core "fused qk norm rope"
python3 scripts/query.py --framework vllm "DeepSeek-V4 fused norm router" --limit 5
python3 scripts/query.py --framework tensorrt_llm --model deepseek-v41 '#22792'
python3 scripts/query.py --framework vllm --model deepseek-ai/DeepSeek-OCR '#71612'
python3 scripts/query.py --framework tokenspeed --model qwen35 --paths-only
python3 scripts/query.py --model openbmb/MiniCPM-V-4_6 --paths-only
python3 scripts/query.py --framework tokenspeed --paths-only Qwen/Qwen3.6-35B-A3B-FP8
python3 scripts/query.py --framework sglang --paths-only nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
```

Useful options:

- Quote an exact PR number such as `'#22792'` to read its full card. Combine
  it with `--framework` to disambiguate numbers across repositories. A GitHub
  pull request URL selects its repository and exact card automatically. Dedicated
  dated reviews are printed ahead of their cards and ranked first. For file
  coverage or other mentions, use ordinary search terms.

- `--framework sglang|vllm|tensorrt_llm|tokenspeed`: restrict to one serving
  framework.
- `--model <slug-or-checkpoint>`: select a family directory or the implementation
  and recipe histories associated with a known checkpoint. The output lists
  directories present in the chosen framework. Verify deployment support for
  the exact checkpoint separately.
- `--lang en|zh|both`: select English, Chinese, or both docs.
- `--paths-only`: print the exact docs to read without snippets.
- `--limit N`: bound search results.

## Workflow

1. Infer the model-family slug from the user's model id, checkpoint path, or
   SGLang source path. If unsure, run `scripts/query.py "<model name>"`.
2. Read the matching SGLang history first for SGLang patch work. Read competitor
   history too when vLLM, TensorRT-LLM, or TokenSpeed is the leading competitor
   or its trace suggests a missing SGLang fast path. If the doc opens with a
   dated note (source-head refresh, backfill audit, or reviewed kernel
   addendum), read it first: it carries hand-reviewed context that the
   generated timeline and cards below do not.
3. Extract only actionable evidence:
   - model implementation files and symbols
   - PRs that changed the hot source path
   - prior fusions, overlap work, quantization, MoE, attention, cache, sampler,
     or loader changes
   - open/watch PRs that may explain a known gap or pending support issue
   - validation lanes and regression risks implied by the PR cards
4. Save a short note in the active run artifacts, for example
   `history/model-pr-history-notes.md`, with paths read, PR numbers, source
   files, and the decision each item influenced.
5. Do not copy long PR cards into the final answer. Cite paths and summarize the
   relevant implementation/risk.

## Model Slugs

Browse the [SGLang](sglang/README.md), [vLLM](vllm/README.md),
[TensorRT-LLM](tensorrt_llm/README.md) and [TokenSpeed](tokenspeed/README.md)
indexes for English and Chinese dossiers. Run `python3 scripts/query.py --list`
to print the available framework/model combinations. The timeline summary in
each dossier identifies the exact commit used for file history.

- `muse-spark` and `muse-glimmer` have separate implementations. `beam` refers to
  the Reflection model. Its dedicated projection and configuration paths distinguish it
  from beam-search decoding.
- `ling25` and `ring25` share the Bailing 2.5 hybrid model. Check the model-specific
  test or recipe before transferring a checkpoint-level conclusion between them.
- Read `deepseek-v4` alongside `deepseek-v41` for shared backend changes.
  V4.1-specific paths can trace a PR even when its title only mentions a backend.
- `glm5-glm51` covers GLM-5, 5.1, 5.2 and 5.3-Flash (`glm5_next`,
  `glm53_flash`, `GlmMoeDsa`).
- Qwen3.6-27B and Qwen3.6-35B-A3B share their implementation classes with
  Qwen3.5. A checkpoint query returns the `qwen36` recipe and test history
  where available, then the `qwen35` runtime history. [Dense config](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/config.json)
  · [MoE FP8 config](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/blob/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2/config.json)
- For `Qwen/Qwen4-35B-A3B`, read `qwen4` for release recipes, checkpoint
  configuration and chat protocol, and `qwen4-exp` for the shared runtime.
  In SGLang and vLLM the release history includes parsing. TokenSpeed records
  checkpoint admission, its QSA cache and hardware-specific launch recipes.
  Query TensorRT-LLM `qwen4-exp` separately for the experimental architecture.
- Qwen3.8-27B resolves to `qwen35`, and Flash-Next resolves to `qwen4-exp`.
  Both include SGLang's `qwen38` cookbook history as a second lookup.
  The 2.4T recipe has its own entry in that cookbook. [27B FP8 config](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/blob/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/config.json)
  · [Flash-Next FP8 config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/7fb48d708ca6cd8eeed8f4db0433be18af96984f/config.json)
- `nemotron-decision` covers SGLang's Decision 8B endpoints and admission
  checks. `nemotron-shortcut` covers vLLM's Shortcut expert, sparse-attention
  and refit paths.
- `hunyuan4` is Hy4 (`hunyuan_v4` / `hy_v4`); `ling3` is BailingMoeV3;
  `nemotron-super` also covers Nemotron-H; `minimax` covers M2 and M3; `kimi`
  covers K2, K2.5, K3, Linear and VL.
- TensorRT-LLM and TokenSpeed dossiers are generated the same way as SGLang and
  vLLM. Their dated hand-written refresh notes stay at the top of the page.

## Optimization Workflow Contract

When a profiling or optimization task uses this knowledge base:

- Read it after model identification and before patch planning.
- Record the history paths and key PR evidence in the run notes (for example
  `history/model-pr-history-notes.md`).
- If the profiler points at a known model path, check whether the history has
  prior changes on that file before writing a new patch.
- If a competitor is faster, search that competitor's model history for the
  same model family and stage before assuming the gap is kernel-local. Refresh
  live source/PRs for the exact target commit when the comparison depends on
  the latest upstream behavior.
