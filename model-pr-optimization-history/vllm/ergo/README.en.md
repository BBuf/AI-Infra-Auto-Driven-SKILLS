# vLLM Amazon Ergo Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/Amazon-FMR/Ergo.yaml` | [#71113](https://github.com/vllm-project/vllm/pull/71113), [#71118](https://github.com/vllm-project/vllm/pull/71118), [#71232](https://github.com/vllm-project/vllm/pull/71232) |
| `vllm/models/ergo/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/configs.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/attention.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/model.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/strict_thinking.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/parser/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/reasoning/ergo_engine_reasoning_parser.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/renderers/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/tokenizers/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/tool_parsers/ergo_engine_tool_parser.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |

## PR Coverage Summary

- Git timeline checked through [b57e6c4dfb6b](https://github.com/vllm-project/vllm/commit/b57e6c4dfb6b6ecdb7358efb406ebf55f64bd2e9) on 2026-12-08
- Git-traced PRs: 4
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 4
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-01 | [#71113](https://github.com/vllm-project/vllm/pull/71113) | merged | [Recipe] Add Ergo | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-01 | [#71118](https://github.com/vllm-project/vllm/pull/71118) | merged | [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-04 | [#71117](https://github.com/vllm-project/vllm/pull/71117) | merged | [Model] Add Ergo support | `vllm/models/ergo/nvidia/moe.py`, `vllm/tokenizers/ergo.py`, `vllm/models/ergo/nvidia/model.py` |
| 2026-12-08 | [#71232](https://github.com/vllm-project/vllm/pull/71232) | merged | [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X | `recipes/models/Amazon-FMR/Ergo.yaml` |

## Per-PR Diff Audit Cards

### PR #71113 - [Recipe] Add Ergo

- Link: https://github.com/vllm-project/vllm/pull/71113
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `42e38d2eea6c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +391/-0, 392 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0 (391 lines); hunks: -0,0 +1,391.
- Code diff details:
  - `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0 (391 lines); hunks: -0,0 +1,391
- Key code excerpts:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -0,0 +1,391 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Ergo"
+  slug: "ergo"
+  provider: "Amazon FMR"
+  description: "1.1T-parameter MoE (55B active): 256 non-gated ReLU² experts (top-8) + one shared expert with per-expert output RMSNorm, GQA attention with sliding window on 3 of
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/Amazon-FMR/Ergo.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71118 - [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image

- Link: https://github.com/vllm-project/vllm/pull/71118
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `d98eaeac8a03`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +3/-4, 23 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4 (7 lines); hunks: -22,11 +22,10 @@ model:; -366,7 +365,7 @@ presets:.
- Code diff details:
  - `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4 (7 lines); hunks: -22,11 +22,10 @@ model:; -366,7 +365,7 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -22,11 +22,10 @@ model:
-  # TODO(public image): replace with the public tag once published.
-  docker_image: "inferactinc/dev:aag-ergo1-day0-x86_64-cu13-7fd7b0f"
+  docker_image: "vllm/vllm-openai:amazon-fmr-ergo"
-      note: "Serve from the Ergo day-0 image; no pip wheel is available yet."
+      note: "Serve from the dedicated Ergo image; no pip wheel is available yet."
@@ -366,7 +365,7 @@ presets:
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4
- Risk and verification: The matched documentation or recipe is in `recipes/models/Amazon-FMR/Ergo.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71117 - [Model] Add Ergo support

- Link: https://github.com/vllm-project/vllm/pull/71117
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/__init__.py`, `vllm/models/ergo/configs.py`, `vllm/models/ergo/nvidia/__init__.py`, `vllm/models/ergo/nvidia/attention.py`, `vllm/models/ergo/nvidia/model.py` and 16 files; associated commits `d6ee23fd2e8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +6840/-279, 8220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/moe.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: non_expert_linear_quant_config, ErgoMLP, __init__, forward, touching `non_expert_linear_quant_config, ErgoMLP, __init__`; `vllm/tokenizers/ergo.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: ErgoTokenizer, from_pretrained, __init__, _is_control_piece, touching `ErgoTokenizer, from_pretrained, __init__`; `vllm/models/ergo/nvidia/model.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ErgoDecoderLayer, __init__, forward, ErgoModel, touching `ErgoDecoderLayer, __init__, forward`; `vllm/models/ergo/strict_thinking.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _scan_block_end_kernel, scan_block_end, mask_strict_thinking, ErgoStrictThinkingLogitsProcessor, touching `_scan_block_end_kernel, scan_block_end, mask_strict_thinking`.
- Code diff details:
  - `vllm/models/ergo/nvidia/moe.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: non_expert_linear_quant_config, ErgoMLP, __init__, forward
  - `vllm/tokenizers/ergo.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: ErgoTokenizer, from_pretrained, __init__, _is_control_piece
  - `vllm/models/ergo/nvidia/model.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ErgoDecoderLayer, __init__, forward, ErgoModel
  - `vllm/models/ergo/strict_thinking.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _scan_block_end_kernel, scan_block_end, mask_strict_thinking, ErgoStrictThinkingLogitsProcessor
  - `vllm/models/ergo/nvidia/ops/norm.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _residual_norm_kernel, _residual_norm_impl, _residual_norm_fake, residual_norm
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/moe.py
@@ -0,0 +1,312 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
+output RMSNorm before the top-k sum, plus a shared expert."""
+from collections.abc import Iterable
+import torch
diff -- vllm/tokenizers/ergo.py
@@ -0,0 +1,265 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SentencePiece tokenizer of Ergo models.
+Ergo frames chat turns with SentencePiece CONTROL pieces, which text never
+encodes to. Decoding keeps them as their piece text unless special tokens are
+skipped, so the output parser can find them.
diff -- vllm/models/ergo/nvidia/model.py
@@ -0,0 +1,255 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/moe.py` added +312/-0; `vllm/tokenizers/ergo.py` added +265/-0; `vllm/models/ergo/nvidia/model.py` added +255/-0; `vllm/models/ergo/strict_thinking.py` added +186/-0; `vllm/models/ergo/nvidia/ops/norm.py` added +144/-0; `vllm/models/ergo/nvidia/attention.py` added +106/-0
  - tests: `tests/tokenizers_/test_ergo.py` added +89/-0
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_ergo.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71232 - [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X

- Status/date: merged / 2026-12-08T00:55:35Z

The Ergo ROCm recipe adds an MXFP4 setup with BF16 activations and TP8, including tool calling and DSpark configurations. The recipe marks MI350X verified and MI355X supported. Check the model-specific image, skipped K/V layers and draft flags before reproducing the upstream run.

`mi355x: supported` · [Changed source: `recipes/models/Amazon-FMR/Ergo.yaml`](https://github.com/vllm-project/vllm/blob/716091df5f0e99dc6e7631964bc9af4ac2f91220/recipes/models/Amazon-FMR/Ergo.yaml) · [Full patch, 129 lines, 1 files, +74/−1](https://github.com/vllm-project/vllm/pull/71232/files)

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
