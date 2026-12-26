# SGLang ModernBERT Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` | [#11256](https://github.com/sgl-project/sglang/pull/11256), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938) |
| `python/sglang/srt/models/modernbert.py` | [#11256](https://github.com/sgl-project/sglang/pull/11256), [#55506](https://github.com/sgl-project/sglang/pull/55506) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 4
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 4
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#11256](https://github.com/sgl-project/sglang/pull/11256) | merged | [Feat] model: Support ModernBERT embeddings | `python/sglang/srt/models/modernbert.py`, `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` |
| 2026-12-06 | [#55506](https://github.com/sgl-project/sglang/pull/55506) | merged | [Fix] models: Import add_prefix from its new module in ModernBERT | `python/sglang/srt/models/modernbert.py` |
| 2026-12-13 | [#54831](https://github.com/sgl-project/sglang/pull/54831) | merged | [Doc] cookbook: Reorganize sidebar and add interactive model directory | `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` |

## Per-PR Diff Audit Cards

### PR #11256 - [Feat] model: Support ModernBERT embeddings

- Link: https://github.com/sgl-project/sglang/pull/11256
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx`, `python/sglang/srt/models/modernbert.py`; associated commits `7432aea11574`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +562/-1, 606 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/modernbert.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: ModernBertEmbeddings, __init__, forward, ModernBertSelfAttention, touching `ModernBertEmbeddings, __init__, forward`; `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` added +52/-0 (52 lines); hunks: -0,0 +1,52.
- Code diff details:
  - `python/sglang/srt/models/modernbert.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: ModernBertEmbeddings, __init__, forward, ModernBertSelfAttention
  - `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` added +52/-0 (52 lines); hunks: -0,0 +1,52
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/modernbert.py
@@ -0,0 +1,485 @@
+# Copyright 2023-2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx
@@ -0,0 +1,52 @@
+---
+title: ModernBERT-base
+description: Serve ModernBERT-base on one NVIDIA GPU and get a normalized vector for each input text.
+tag: NEW
+modalities: [text]
+---
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/modernbert.py` added +485/-0
  - docs: `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` added +52/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/modernbert.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55506 - [Fix] models: Import add_prefix from its new module in ModernBERT

- Link: https://github.com/sgl-project/sglang/pull/55506
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/modernbert.py`; associated commits `4c2b1aed5335`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/modernbert.py` modified +1/-1 (2 lines); hunks: -33,11 +33,11; symbols: ModernBertEmbeddings, touching `ModernBertEmbeddings`.
- Code diff details:
  - `python/sglang/srt/models/modernbert.py` modified +1/-1 (2 lines); hunks: -33,11 +33,11; symbols: ModernBertEmbeddings
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/modernbert.py
@@ -33,11 +33,11 @@
+from sglang.srt.layers.utils.common import add_prefix
-from sglang.srt.utils import add_prefix
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/modernbert.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/modernbert.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- Link: https://github.com/sgl-project/sglang/pull/54831
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx`; associated commits `4629df29925d`
- Generated inventory (not a manual audit): GitHub files API, 128 files, +1671/-381, 2898 patch lines available.

- `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ title: ModernBERT-base

```diff
diff -- docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx
@@ -3,6 +3,7 @@ title: ModernBERT-base
+use_cases: [embeddings]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` modified +2/-0 (2 lines); hunks: -6,6 +6,8 @@ modalities: [text]

```diff
diff -- docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx
@@ -6,6 +6,8 @@ modalities: [text]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=embeddings">Embeddings</a></div>
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
