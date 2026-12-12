# SGLang ModernBERT Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` | [#11256](https://github.com/sgl-project/sglang/pull/11256) |
| `python/sglang/srt/models/modernbert.py` | [#11256](https://github.com/sgl-project/sglang/pull/11256), [#55506](https://github.com/sgl-project/sglang/pull/55506) |

## PR Coverage Summary

- Git timeline checked through [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2) on 2026-12-12
- Git-traced PRs: 2
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 2
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#11256](https://github.com/sgl-project/sglang/pull/11256) | merged | [Feat] model: Support ModernBERT embeddings | `python/sglang/srt/models/modernbert.py`, `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` |
| 2026-12-06 | [#55506](https://github.com/sgl-project/sglang/pull/55506) | merged | [Fix] models: Import add_prefix from its new module in ModernBERT | `python/sglang/srt/models/modernbert.py` |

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

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
