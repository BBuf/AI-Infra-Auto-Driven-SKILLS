# vLLM Amazon Ergo Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/Amazon-FMR/Ergo.yaml` | [#71113](https://github.com/vllm-project/vllm/pull/71113), [#71118](https://github.com/vllm-project/vllm/pull/71118), [#71232](https://github.com/vllm-project/vllm/pull/71232), [#72928](https://github.com/vllm-project/vllm/pull/72928), [#73336](https://github.com/vllm-project/vllm/pull/73336) |
| `tests/models/ergo/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `tests/models/ergo/nvidia/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `tests/models/ergo/nvidia/specialized_decode/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `tests/models/ergo/nvidia/specialized_decode/test_collectives.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72751](https://github.com/vllm-project/vllm/pull/72751), [#72980](https://github.com/vllm-project/vllm/pull/72980), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `tests/models/ergo/test_mega_moe.py` | [#72649](https://github.com/vllm-project/vllm/pull/72649), [#73564](https://github.com/vllm-project/vllm/pull/73564) |
| `tests/models/ergo/test_strict_thinking.py` | [#72412](https://github.com/vllm-project/vllm/pull/72412) |
| `vllm/models/ergo/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/configs.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/attention.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72370](https://github.com/vllm-project/vllm/pull/72370), [#72649](https://github.com/vllm-project/vllm/pull/72649) |
| `vllm/models/ergo/nvidia/mega_moe.py` | [#72649](https://github.com/vllm-project/vllm/pull/72649), [#73402](https://github.com/vllm-project/vllm/pull/73402), [#73564](https://github.com/vllm-project/vllm/pull/73564) |
| `vllm/models/ergo/nvidia/model.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72649](https://github.com/vllm-project/vllm/pull/72649) |
| `vllm/models/ergo/nvidia/model_state.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72751](https://github.com/vllm-project/vllm/pull/72751) |
| `vllm/models/ergo/nvidia/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72649](https://github.com/vllm-project/vllm/pull/72649), [#72928](https://github.com/vllm-project/vllm/pull/72928) |
| `vllm/models/ergo/nvidia/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#73175](https://github.com/vllm-project/vllm/pull/73175) |
| `vllm/models/ergo/nvidia/ops/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/specialized_decode/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/boundary.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/decode.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72649](https://github.com/vllm-project/vllm/pull/72649), [#72751](https://github.com/vllm-project/vllm/pull/72751), [#72980](https://github.com/vllm-project/vllm/pull/72980), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/comm.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/gqa.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/markov.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` | [#72980](https://github.com/vllm-project/vllm/pull/72980), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72751](https://github.com/vllm-project/vllm/pull/72751), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/routing.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` | [#72751](https://github.com/vllm-project/vllm/pull/72751), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/strict_thinking.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72412](https://github.com/vllm-project/vllm/pull/72412) |
| `vllm/parser/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72841](https://github.com/vllm-project/vllm/pull/72841), [#73751](https://github.com/vllm-project/vllm/pull/73751) |
| `vllm/reasoning/ergo_engine_reasoning_parser.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/renderers/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/tokenizers/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/tool_parsers/ergo_engine_tool_parser.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |

## PR Coverage Summary

- Git timeline checked through [5f121cffb499](https://github.com/vllm-project/vllm/commit/5f121cffb49909094ea8bc34ed6523656296afb0) on 2026-12-12
- Git-traced PRs: 18
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 18
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-01 | [#71113](https://github.com/vllm-project/vllm/pull/71113) | merged | [Recipe] Add Ergo | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-01 | [#71118](https://github.com/vllm-project/vllm/pull/71118) | merged | [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-04 | [#71117](https://github.com/vllm-project/vllm/pull/71117) | merged | [Model] Add Ergo support | `vllm/models/ergo/nvidia/moe.py`, `vllm/tokenizers/ergo.py`, `vllm/models/ergo/nvidia/model.py` |
| 2026-12-08 | [#71232](https://github.com/vllm-project/vllm/pull/71232) | merged | [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-08 | [#72370](https://github.com/vllm-project/vllm/pull/72370) | merged | [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert | `vllm/models/ergo/nvidia/attention.py` |
| 2026-12-08 | [#72412](https://github.com/vllm-project/vllm/pull/72412) | merged | [Perf][Ergo] Fuse strict thinking logits processor into a single Triton kernel | `tests/models/ergo/test_strict_thinking.py`, `vllm/models/ergo/strict_thinking.py` |
| 2026-12-08 | [#72238](https://github.com/vllm-project/vllm/pull/72238) | merged | [Perf][Model] Ergo: NVIDIA specialized decode | `vllm/models/ergo/nvidia/specialized_decode/routing.py`, `vllm/models/ergo/nvidia/specialized_decode/boundary.py`, `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` |
| 2026-12-09 | [#72751](https://github.com/vllm-project/vllm/pull/72751) | merged | [Perf][Model] Ergo: specialized SWA decode attention | `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` |
| 2026-12-10 | [#73175](https://github.com/vllm-project/vllm/pull/73175) | merged | [Bugfix][Ergo] Update ErgoResidual coefficients in place on reload | `vllm/models/ergo/nvidia/norm.py` |
| 2026-12-10 | [#72649](https://github.com/vllm-project/vllm/pull/72649) | merged | [Perf][Model] Ergo: TRT-LLM MoE below 288 tokens, MegaMoE on the same MXFP4 weights above | `vllm/models/ergo/nvidia/mega_moe.py`, `tests/models/ergo/test_mega_moe.py`, `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` |
| 2026-12-10 | [#73336](https://github.com/vllm-project/vllm/pull/73336) | merged | [Recipe] Drop `rust_frontend: unsupported` from Flint and ERNIE-5.5-Flash | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-10 | [#73402](https://github.com/vllm-project/vllm/pull/73402) | merged | [Bugfix] Update Ergo MegaMoE to the new MXFP4 weight conversion signature | `vllm/models/ergo/nvidia/mega_moe.py` |
| 2026-12-10 | [#72928](https://github.com/vllm-project/vllm/pull/72928) | merged | [Performance] Ergo: run MXFP4xBlockFP8 experts with Humming on Hopper | `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py`, `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py`, `vllm/models/ergo/nvidia/moe.py` |
| 2026-12-11 | [#72980](https://github.com/vllm-project/vllm/pull/72980) | merged | [Perf][Model] Ergo: specialized global decode attention | `vllm/models/ergo/nvidia/specialized_decode/global_attention.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py` |
| 2026-12-11 | [#73564](https://github.com/vllm-project/vllm/pull/73564) | merged | [Model] Ergo: fuse the online MXFP8 shared expert into MegaMoE | `vllm/models/ergo/nvidia/mega_moe.py`, `tests/models/ergo/test_mega_moe.py` |
| 2026-12-11 | [#73069](https://github.com/vllm-project/vllm/pull/73069) | merged | [Perf][Model] Ergo: specialized decode for several requests | `vllm/models/ergo/nvidia/specialized_decode/boundary.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` |
| 2026-12-11 | [#72841](https://github.com/vllm-project/vllm/pull/72841) | merged | [Bugfix][Parser] Stream Ergo tool-call arguments as generated | `tests/parser/engine/test_ergo.py`, `vllm/parser/ergo.py` |
| 2026-12-12 | [#73751](https://github.com/vllm-project/vllm/pull/73751) | merged | [Bugfix][Parser] Scan JSON-wrapped tool arguments incrementally | `tests/parser/engine/test_ergo.py`, `vllm/parser/ergo.py` |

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

### PR #72370 - [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert

- Link: https://github.com/vllm-project/vllm/pull/72370
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/attention.py`; associated commits `fb87fa1c2650`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +234/-43, 426 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/attention.py` modified +61/-1 (62 lines); hunks: -7,8 +7,9; -84,9 +85,32 @@ def __init__(; symbols: __init__, forward, _qk_norm_rope_kv_insert, touching `__init__, forward, _qk_norm_rope_kv_insert`.
- Code diff details:
  - `vllm/models/ergo/nvidia/attention.py` modified +61/-1 (62 lines); hunks: -7,8 +7,9; -84,9 +85,32 @@ def __init__(; symbols: __init__, forward, _qk_norm_rope_kv_insert
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/attention.py
@@ -7,8 +7,9 @@
-from vllm.config import CacheConfig
+from vllm.config import CacheConfig, get_current_vllm_config
+from vllm.model_executor.layers.attention.attention import get_attention_context
@@ -84,9 +85,32 @@ def __init__(
+        # The QK-norm/RoPE kernel can also write K/V to the cache and, for an
+        # FP8 KV cache, emit the FP8 query the attention layer would otherwise
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/attention.py` modified +61/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/ergo/nvidia/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72412 - [Perf][Ergo] Fuse strict thinking logits processor into a single Triton kernel

- Link: https://github.com/vllm-project/vllm/pull/72412
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_strict_thinking.py`, `vllm/models/ergo/strict_thinking.py`; associated commits `ec3d17cbb9d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +354/-64, 488 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/ergo/test_strict_thinking.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: _ref_strict_thinking, test_apply_strict_thinking_matches_reference, t32, test_apply_strict_thinking_empty_batch, touching `_ref_strict_thinking, test_apply_strict_thinking_matches_reference, t32`; `vllm/models/ergo/strict_thinking.py` modified +106/-64 (170 lines); hunks: -27,82 +27,129; -114,10 +161,12 @@ def __init__(self, vllm_config: VllmConfig, req_states: Lo...; symbols: _scan_block_end_kernel, _strict_thinking_kernel, scan_block_end, apply_strict_thinking, touching `_scan_block_end_kernel, _strict_thinking_kernel, scan_block_end`.
- Code diff details:
  - `tests/models/ergo/test_strict_thinking.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: _ref_strict_thinking, test_apply_strict_thinking_matches_reference, t32, test_apply_strict_thinking_empty_batch
  - `vllm/models/ergo/strict_thinking.py` modified +106/-64 (170 lines); hunks: -27,82 +27,129; -114,10 +161,12 @@ def __init__(self, vllm_config: VllmConfig, req_states: Lo...; symbols: _scan_block_end_kernel, _strict_thinking_kernel, scan_block_end, apply_strict_thinking
- Key code excerpts:

```diff
diff -- tests/models/ergo/test_strict_thinking.py
@@ -0,0 +1,246 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from types import SimpleNamespace
+import numpy as np
+import pytest
+import torch
diff -- vllm/models/ergo/strict_thinking.py
@@ -27,82 +27,129 @@
-@triton.jit
-def _scan_block_end_kernel(
+@triton.jit(
+    do_not_specialize=("num_rows", "num_excluded", "end_id"),
+    do_not_specialize_on_alignment=(
+        "expanded_idx_mapping_ptr",
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/ergo/test_strict_thinking.py` added +246/-0
  - runtime: `vllm/models/ergo/strict_thinking.py` modified +106/-64
- Risk and verification: The selected diff files include tests in `tests/models/ergo/test_strict_thinking.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72238 - [Perf][Model] Ergo: NVIDIA specialized decode

- Link: https://github.com/vllm-project/vllm/pull/72238
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/__init__.py`, `tests/models/ergo/nvidia/__init__.py`, `tests/models/ergo/nvidia/specialized_decode/__init__.py`, `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` and 16 files; associated commits `33fcfc6d2237`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +3665/-0, 3709 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/routing.py` added +676/-0 (676 lines); hunks: -0,0 +1,676; symbols: metadata_size, _sigmoid, _div_rn, _RoutingKernel, touching `metadata_size, _sigmoid, _div_rn`; `vllm/models/ergo/nvidia/specialized_decode/boundary.py` added +643/-0 (643 lines); hunks: -0,0 +1,643; symbols: tree_row_sum, row_sum, _ErgoBoundaryKernel, __init__, touching `tree_row_sum, row_sum, _ErgoBoundaryKernel`; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` added +580/-0 (580 lines); hunks: -0,0 +1,580; symbols: QkvFrontKernel, __init__, __call__, kernel, touching `QkvFrontKernel, __init__, __call__`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: inverse_scales, layer_metadata, one_request, DecodeLayer, touching `inverse_scales, layer_metadata, one_request`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/routing.py` added +676/-0 (676 lines); hunks: -0,0 +1,676; symbols: metadata_size, _sigmoid, _div_rn, _RoutingKernel
  - `vllm/models/ergo/nvidia/specialized_decode/boundary.py` added +643/-0 (643 lines); hunks: -0,0 +1,643; symbols: tree_row_sum, row_sum, _ErgoBoundaryKernel, __init__
  - `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` added +580/-0 (580 lines); hunks: -0,0 +1,580; symbols: QkvFrontKernel, __init__, __call__, kernel
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: inverse_scales, layer_metadata, one_request, DecodeLayer
  - `vllm/models/ergo/nvidia/specialized_decode/drafter/comm.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: ArNorm, __init__, __call__, kernel
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/routing.py
@@ -0,0 +1,676 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo routing for decode batches of at most 16 tokens, in one launch: the
+sigmoid of the FP32 router logits plus the correction bias, top-8 of 256
+experts, the selected sigmoid scores renormalized and scaled, written as
+global expert ids (int32 [b, 8]) and weights (FP32 [b, 8]), and the TRT-LLM-gen
diff -- vllm/models/ergo/nvidia/specialized_decode/boundary.py
@@ -0,0 +1,643 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The Ergo sublayer boundary with its all-reduce fused in: one launch per
+boundary, what the stock all-reduce(s) followed by `residual_norm` compute.
+Each rank multicasts its BF16 partial rows into Lamport mailboxes (Muse
+Spark's, `[3, tp, capacity, H]`): the attention boundary's o_proj partial
diff -- vllm/models/ergo/nvidia/specialized_decode/qkv_front.py
@@ -0,0 +1,580 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/routing.py` added +676/-0; `vllm/models/ergo/nvidia/specialized_decode/boundary.py` added +643/-0; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` added +580/-0; `vllm/models/ergo/nvidia/specialized_decode/decode.py` added +445/-0; `vllm/models/ergo/nvidia/specialized_decode/drafter/comm.py` added +438/-0; `vllm/models/ergo/nvidia/specialized_decode/drafter/markov.py` added +336/-0
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` added +159/-0; `tests/models/ergo/nvidia/specialized_decode/test_collectives.py` added +155/-0
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72751 - [Perf][Model] Ergo: specialized SWA decode attention

- Link: https://github.com/vllm-project/vllm/pull/72751
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/model_state.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py`, `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py`; associated commits `5787df724f32`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +623/-5, 690 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: padded_tokens, query_groups, unsupported, ErgoSwaKernel, touching `padded_tokens, query_groups, unsupported`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +48/-5 (53 lines); hunks: -55,10 +55,12; -202,6 +204,9 @@ def buffer(name: str, width: int, dtype: torch.dtype) -> tor...; symbols: buffer, prepare_kv, plan, front_unsupported, touching `buffer, prepare_kv, plan`; `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +51/-0 (51 lines); hunks: -157,3 +157,54 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_qkv_front, _fp32_decode_attn_ref, test_swa_attention, touching `test_qkv_front, _fp32_decode_attn_ref, test_swa_attention`; `vllm/models/ergo/nvidia/model_state.py` modified +6/-0 (6 lines); hunks: -12,3 +12,9 @@ def __init__(self, vllm_config, model, encoder_cache, device):; symbols: __init__, initialize_kv_cache, touching `__init__, initialize_kv_cache`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: padded_tokens, query_groups, unsupported, ErgoSwaKernel
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +48/-5 (53 lines); hunks: -55,10 +55,12; -202,6 +204,9 @@ def buffer(name: str, width: int, dtype: torch.dtype) -> tor...; symbols: buffer, prepare_kv, plan, front_unsupported
  - `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +51/-0 (51 lines); hunks: -157,3 +157,54 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_qkv_front, _fp32_decode_attn_ref, test_swa_attention
  - `vllm/models/ergo/nvidia/model_state.py` modified +6/-0 (6 lines); hunks: -12,3 +12,9 @@ def __init__(self, vllm_config, model, encoder_cache, device):; symbols: __init__, initialize_kv_cache
  - `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` modified +1/-0 (1 lines); hunks: -252,6 +252,7 @@ def kernel(; symbols: kernel
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/swa_attention.py
@@ -0,0 +1,517 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo sliding-window verify-decode attention (SM100/103, BF16 KV HND).
+Cluster-split register-resident m16n8k16 attention (1 sub-page/warp, M=1..16).
+Preloads past KV pages before griddepcontrol.wait() and launches wo early via PDL.
+"""
diff -- vllm/models/ergo/nvidia/specialized_decode/decode.py
@@ -55,10 +55,12 @@
+from vllm.v1.attention.backends.flashinfer import FlashInferTrtllmAPIDecode
+from . import swa_attention as swa
@@ -202,6 +204,9 @@ def buffer(name: str, width: int, dtype: torch.dtype) -> torch.Tensor:
+        self.attn_out = buffer("attn_out", layers[0].attention.q_size, torch.bfloat16)
+        # Per attention layer: why it runs the stock attention (None: ours).
+        self.attn_fallback: dict[str, str | None] = {}
diff -- tests/models/ergo/nvidia/specialized_decode/test_kernels.py
@@ -157,3 +157,54 @@ def test_qkv_front(m, kind, use_rope):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` added +517/-0; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +48/-5; `vllm/models/ergo/nvidia/model_state.py` modified +6/-0; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` modified +1/-0
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +51/-0
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73175 - [Bugfix][Ergo] Update ErgoResidual coefficients in place on reload

- Link: https://github.com/vllm-project/vllm/pull/73175
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/norm.py`; associated commits `25136c519ec1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +48/-4, 75 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/norm.py` modified +11/-4 (15 lines); hunks: -23,19 +23,26 @@ def __init__(self, hidden_size: int) -> None:; symbols: __init__, process_weights_after_loading, touching `__init__, process_weights_after_loading`.
- Code diff details:
  - `vllm/models/ergo/nvidia/norm.py` modified +11/-4 (15 lines); hunks: -23,19 +23,26 @@ def __init__(self, hidden_size: int) -> None:; symbols: __init__, process_weights_after_loading
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/norm.py
@@ -23,19 +23,26 @@ def __init__(self, hidden_size: int) -> None:
-            "branch_coefficient", torch.empty(hidden_size), persistent=False
+            "branch_coefficient",
+            torch.empty(hidden_size, dtype=torch.float32),
+            persistent=False,
-            "residual_coefficient", torch.empty(hidden_size), persistent=False
+            "residual_coefficient",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/norm.py` modified +11/-4
- Risk and verification: Runtime changes concentrate in `vllm/models/ergo/nvidia/norm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72649 - [Perf][Model] Ergo: TRT-LLM MoE below 288 tokens, MegaMoE on the same MXFP4 weights above

- Link: https://github.com/vllm-project/vllm/pull/72649
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_mega_moe.py`, `vllm/models/ergo/nvidia/attention.py`, `vllm/models/ergo/nvidia/mega_moe.py`, `vllm/models/ergo/nvidia/model.py`, `vllm/models/ergo/nvidia/moe.py` and 6 files; associated commits `38e6a73a7631`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1408/-107, 2044 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/mega_moe.py` added +489/-0 (489 lines); hunks: -0,0 +1,489; symbols: trtllm_max_tokens, _check_online_mxfp8, _weight_format, ErgoMegaMoEExperts, touching `trtllm_max_tokens, _check_online_mxfp8, _weight_format`; `tests/models/ergo/test_mega_moe.py` added +388/-0 (388 lines); hunks: -0,0 +1,388; symbols: _has_relu2_mega_moe, _write_checkpoint, w, linear, touching `_has_relu2_mega_moe, _write_checkpoint, w`; `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +138/-19 (157 lines); hunks: -47,22 +47,23; -75,6 +76,15 @@ def __post_init__(self) -> None:; symbols: MegaMoEActivation, __post_init__, is_gated, kernel_kwargs, touching `MegaMoEActivation, __post_init__, is_gated`; `vllm/models/ergo/nvidia/moe.py` modified +82/-29 (111 lines); hunks: -8,6 +8,7; -44,6 +45,9; symbols: non_expert_linear_quant_config, ErgoSharedExpert, __init__, forward, touching `non_expert_linear_quant_config, ErgoSharedExpert, __init__`.
- Code diff details:
  - `vllm/models/ergo/nvidia/mega_moe.py` added +489/-0 (489 lines); hunks: -0,0 +1,489; symbols: trtllm_max_tokens, _check_online_mxfp8, _weight_format, ErgoMegaMoEExperts
  - `tests/models/ergo/test_mega_moe.py` added +388/-0 (388 lines); hunks: -0,0 +1,388; symbols: _has_relu2_mega_moe, _write_checkpoint, w, linear
  - `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +138/-19 (157 lines); hunks: -47,22 +47,23; -75,6 +76,15 @@ def __post_init__(self) -> None:; symbols: MegaMoEActivation, __post_init__, is_gated, kernel_kwargs
  - `vllm/models/ergo/nvidia/moe.py` modified +82/-29 (111 lines); hunks: -8,6 +8,7; -44,6 +45,9; symbols: non_expert_linear_quant_config, ErgoSharedExpert, __init__, forward
  - `vllm/models/ergo/nvidia/model.py` modified +98/-12 (110 lines); hunks: -4,6 +4,12; -12,7 +18,9; symbols: use_sequence_parallel, ErgoDecoderLayer, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/mega_moe.py
@@ -0,0 +1,489 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo's MoE on one DeepGEMM MegaMoE launch (`--moe-backend
+deep_gemm_mega_moe`): the routed ReLU² experts, the BF16 shared expert and
+every per-expert output RMSNorm. MXFP4 at TEP4/TEP8 runs small replicated
+steps on TRT-LLM over the same weights."""
diff -- tests/models/ergo/test_mega_moe.py
@@ -0,0 +1,388 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo on DeepGEMM MegaMoE through the engine, against DeepGEMM FusedMoE on
+the same online MXFP8 experts, on a tiny random checkpoint: the prompt
+logprobs of both, each position conditioned on the same prompt."""
+import asyncio
diff -- vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py
@@ -47,22 +47,23 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/mega_moe.py` added +489/-0; `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +138/-19; `vllm/models/ergo/nvidia/moe.py` modified +82/-29; `vllm/models/ergo/nvidia/model.py` modified +98/-12; `vllm/models/ergo/nvidia/attention.py` modified +61/-19; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +4/-4
  - tests: `tests/models/ergo/test_mega_moe.py` added +388/-0; `tests/kernels/moe/test_deep_gemm_mega_moe.py` modified +130/-22
- Risk and verification: The selected diff files include tests in `tests/models/ergo/test_mega_moe.py`, `tests/kernels/moe/test_deep_gemm_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73336 - [Recipe] Drop `rust_frontend: unsupported` from Flint and ERNIE-5.5-Flash

- Link: https://github.com/vllm-project/vllm/pull/73336
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `22e5fa613420`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +2/-10, 54 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Amazon-FMR/Ergo.yaml` modified +0/-2 (2 lines); hunks: -201,7 +201,6 @@ presets:; -400,7 +399,6 @@ presets:.
- Code diff details:
  - `recipes/models/Amazon-FMR/Ergo.yaml` modified +0/-2 (2 lines); hunks: -201,7 +201,6 @@ presets:; -400,7 +399,6 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -201,7 +201,6 @@ presets:
-      VLLM_USE_RUST_FRONTEND: "1"
@@ -400,7 +399,6 @@ presets:
-      VLLM_USE_RUST_FRONTEND: "1"
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` modified +0/-2
- Risk and verification: The matched documentation or recipe is in `recipes/models/Amazon-FMR/Ergo.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #73402 - [Bugfix] Update Ergo MegaMoE to the new MXFP4 weight conversion signature

- Link: https://github.com/vllm-project/vllm/pull/73402
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/mega_moe.py`; associated commits `07791e1530c6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-1, 21 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/mega_moe.py` modified +4/-1 (5 lines); hunks: -29,6 +29,9; -262,9 +265,9 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading, touching `process_weights_after_loading`.
- Code diff details:
  - `vllm/models/ergo/nvidia/mega_moe.py` modified +4/-1 (5 lines); hunks: -29,6 +29,9; -262,9 +265,9 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/mega_moe.py
@@ -29,6 +29,9 @@
+from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
+    TrtLlmMxfp4Mxfp8ExpertsModular,
+)
@@ -262,9 +265,9 @@ def process_weights_after_loading(self) -> None:
+            TrtLlmMxfp4Mxfp8ExpertsModular,
-            _cache_permute_indices={},
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/mega_moe.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/ergo/nvidia/mega_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72928 - [Performance] Ergo: run MXFP4xBlockFP8 experts with Humming on Hopper

- Link: https://github.com/vllm-project/vllm/pull/72928
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`, `vllm/models/ergo/nvidia/moe.py`; associated commits `0a48cf7b8270`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +235/-80, 529 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py` modified +26/-0 (26 lines); hunks: -30,6 +30,10; -985,6 +989,19 @@ def apply(; symbols: apply, touching `apply`; `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` modified +3/-9 (12 lines); hunks: -20,7 +20,7; -524,15 +524,9 @@ def apply(; symbols: apply, touching `apply`; `vllm/models/ergo/nvidia/moe.py` modified +7/-1 (8 lines); hunks: -23,6 +23,10; -250,14 +254,16 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading, touching `process_weights_after_loading`; `recipes/models/Amazon-FMR/Ergo.yaml` modified +2/-5 (7 lines); hunks: -377,7 +377,7 @@ presets:; -390,9 +390,6 @@ presets:.
- Code diff details:
  - `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py` modified +26/-0 (26 lines); hunks: -30,6 +30,10; -985,6 +989,19 @@ def apply(; symbols: apply
  - `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` modified +3/-9 (12 lines); hunks: -20,7 +20,7; -524,15 +524,9 @@ def apply(; symbols: apply
  - `vllm/models/ergo/nvidia/moe.py` modified +7/-1 (8 lines); hunks: -23,6 +23,10; -250,14 +254,16 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading
  - `recipes/models/Amazon-FMR/Ergo.yaml` modified +2/-5 (7 lines); hunks: -377,7 +377,7 @@ presets:; -390,9 +390,6 @@ presets:
  - `tests/kernels/moe/test_moe.py` modified +100/-43 (143 lines); hunks: -1760,11 +1760,11 @@ def test_fused_marlin_moe_non_gated(; -1797,16 +1797,17 @@ def _make_humming_indexed_experts(activation: MoEActivat...; symbols: test_fused_marlin_moe_non_gated, _make_humming_indexed_experts, _make_humming_experts
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py
@@ -30,6 +30,10 @@
+from vllm.model_executor.layers.fused_moe.moe_output import (
+    permuted_moe_output,
+    route_major_moe_output,
+)
@@ -985,6 +989,19 @@ def apply(
+        if self._uses_post_gemm2_hook(topk_ids.size(0)):
diff -- vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py
@@ -20,7 +20,7 @@
-from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
+from vllm.model_executor.layers.fused_moe.moe_output import permuted_moe_output
@@ -524,15 +524,9 @@ def apply(
-            is_local = topk_ids >= 0
-            if expert_map is not None:
-                is_local &= expert_map[topk_ids.clamp(min=0)] >= 0
diff -- vllm/models/ergo/nvidia/moe.py
@@ -23,6 +23,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py` modified +26/-0; `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` modified +3/-9; `vllm/models/ergo/nvidia/moe.py` modified +7/-1
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` modified +2/-5
  - tests: `tests/kernels/moe/test_moe.py` modified +100/-43
- Risk and verification: The selected diff files include tests in `tests/kernels/moe/test_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72980 - [Perf][Model] Ergo: specialized global decode attention

- Link: https://github.com/vllm-project/vllm/pull/72980
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `vllm/models/ergo/nvidia/specialized_decode/global_attention.py`; associated commits `c41cd1b6d11b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +1135/-13, 1198 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` added +978/-0 (978 lines); hunks: -0,0 +1,978; symbols: ErgoGlobalAttnKernel, __init__, __call__, main_kernel, touching `ErgoGlobalAttnKernel, __init__, __call__`; `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +102/-0 (102 lines); hunks: -208,3 +208,105 @@ def test_swa_attention(m, page, seq_len):; symbols: test_swa_attention, _global_case, _write_kv, _run_global, touching `test_swa_attention, _global_case, _write_kv`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +31/-13 (44 lines); hunks: -6,7 +6,8; -59,6 +60,7; symbols: buffer, prepare_kv, plan, attention, touching `buffer, prepare_kv, plan`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` added +978/-0 (978 lines); hunks: -0,0 +1,978; symbols: ErgoGlobalAttnKernel, __init__, __call__, main_kernel
  - `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +102/-0 (102 lines); hunks: -208,3 +208,105 @@ def test_swa_attention(m, page, seq_len):; symbols: test_swa_attention, _global_case, _write_kv, _run_global
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +31/-13 (44 lines); hunks: -6,7 +6,8; -59,6 +60,7; symbols: buffer, prepare_kv, plan, attention
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/global_attention.py
@@ -0,0 +1,978 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo BF16-Q FP8-KV global verify-decode attention (SM100/103 tcgen05 kind::f16).
+One request verifying q_tokens <= 10 tokens, 8 query heads sharing one KV head of 128,
+paged FP8 E4M3 K|V. Query rows (token * 8 + head, <= 80) sit on MMA M / TMEM
+lanes, so each softmax thread owns one row: row max and sum stay thread-local.
diff -- tests/models/ergo/nvidia/specialized_decode/test_kernels.py
@@ -208,3 +208,105 @@ def test_swa_attention(m, page, seq_len):
+def _global_case(m, seq_len, seed):
+    """q, a page-shuffled FP8 cache (128-slot pages) whose unwritten slots hold
+    FP8 NaN (0x7F), its block table, and the cache's K|V rows in sequence order."""
+    dev = torch.device("cuda")
+    gen = torch.Generator(device=dev).manual_seed(seed)
+    page, spare = 128, 3
diff -- vllm/models/ergo/nvidia/specialized_decode/decode.py
@@ -6,7 +6,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` added +978/-0; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +31/-13
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +102/-0
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73564 - [Model] Ergo: fuse the online MXFP8 shared expert into MegaMoE

- Link: https://github.com/vllm-project/vllm/pull/73564
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_mega_moe.py`, `vllm/models/ergo/nvidia/mega_moe.py`; associated commits `948d85a3e288`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +113/-27, 275 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/mega_moe.py` modified +66/-16 (82 lines); hunks: -1,9 +1,9; -47,6 +47,7; symbols: trtllm_max_tokens, _online_config, _shared_expert_spec, _check_online_mxfp8, touching `trtllm_max_tokens, _online_config, _shared_expert_spec`; `tests/models/ergo/test_mega_moe.py` modified +43/-8 (51 lines); hunks: -176,6 +176,16 @@ def _mega_moe_layout(model) -> tuple[bool, list[bool]]:; -232,10 +242,12 @@ def _prompt_logprobs(request_outputs) -> torch.Tensor:; symbols: _mega_moe_layout, _fused_shared_dtypes, _binds_gemm_rs, _prompt_logprobs, touching `_mega_moe_layout, _fused_shared_dtypes, _binds_gemm_rs`.
- Code diff details:
  - `vllm/models/ergo/nvidia/mega_moe.py` modified +66/-16 (82 lines); hunks: -1,9 +1,9; -47,6 +47,7; symbols: trtllm_max_tokens, _online_config, _shared_expert_spec, _check_online_mxfp8
  - `tests/models/ergo/test_mega_moe.py` modified +43/-8 (51 lines); hunks: -176,6 +176,16 @@ def _mega_moe_layout(model) -> tuple[bool, list[bool]]:; -232,10 +242,12 @@ def _prompt_logprobs(request_outputs) -> torch.Tensor:; symbols: _mega_moe_layout, _fused_shared_dtypes, _binds_gemm_rs, _prompt_logprobs
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/mega_moe.py
@@ -1,9 +1,9 @@
-deep_gemm_mega_moe`): the routed ReLU² experts, the BF16 shared expert and
-every per-expert output RMSNorm. MXFP4 at TEP4/TEP8 runs small replicated
-steps on TRT-LLM over the same weights."""
+deep_gemm_mega_moe`): the routed ReLU² experts, the shared expert (BF16 or
+online MXFP8) and every per-expert output RMSNorm. MXFP4 at TEP4/TEP8 runs
+small replicated steps on TRT-LLM over the same weights."""
diff -- tests/models/ergo/test_mega_moe.py
@@ -176,6 +176,16 @@ def _mega_moe_layout(model) -> tuple[bool, list[bool]]:
+def _fused_shared_dtypes(model) -> set[torch.dtype]:
+    from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoE
+    return {
+        m.feed_forward.experts.shared_l1_weight.dtype
+        for m in model.model.layers
+        if isinstance(m.feed_forward, ErgoMegaMoE)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/mega_moe.py` modified +66/-16
  - tests: `tests/models/ergo/test_mega_moe.py` modified +43/-8
- Risk and verification: The selected diff files include tests in `tests/models/ergo/test_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73069 - [Perf][Model] Ergo: specialized decode for several requests

- Link: https://github.com/vllm-project/vllm/pull/73069
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/specialized_decode/__init__.py`, `vllm/models/ergo/nvidia/specialized_decode/boundary.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py` and 8 files; associated commits `81444e56e051`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +537/-323, 1648 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/boundary.py` modified +138/-149 (287 lines); hunks: -20,18 +20,13; -144,7 +139,7 @@ def __init__(; symbols: __init__, __call__, consume, touching `__init__, __call__, consume`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +112/-59 (171 lines); hunks: -1,15 +1,17; -18,8 +20,8; symbols: layer_metadata, one_request, uniform_decode, Gemm, touching `layer_metadata, one_request, uniform_decode`; `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` modified +125/-40 (165 lines); hunks: -2,8 +2,8; -13,10 +13,12; symbols: __call__, main_kernel, touching `__call__, main_kernel`; `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +86/-26 (112 lines); hunks: -115,7 +115,8 @@ def test_router(b, layout):; -140,6 +141,8 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_router, test_qkv_front, _fp32_decode_attn_ref, test_swa_attention, touching `test_router, test_qkv_front, _fp32_decode_attn_ref`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/boundary.py` modified +138/-149 (287 lines); hunks: -20,18 +20,13; -144,7 +139,7 @@ def __init__(; symbols: __init__, __call__, consume
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +112/-59 (171 lines); hunks: -1,15 +1,17; -18,8 +20,8; symbols: layer_metadata, one_request, uniform_decode, Gemm
  - `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` modified +125/-40 (165 lines); hunks: -2,8 +2,8; -13,10 +13,12; symbols: __call__, main_kernel
  - `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +86/-26 (112 lines); hunks: -115,7 +115,8 @@ def test_router(b, layout):; -140,6 +141,8 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_router, test_qkv_front, _fp32_decode_attn_ref, test_swa_attention
  - `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` modified +26/-26 (52 lines); hunks: -33,12 +33,8; -76,7 +72,6 @@ def __init__(self, window: int, page_slots: int, query_rows: i...; symbols: padded_tokens, query_groups, unsupported, __init__
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/boundary.py
@@ -20,18 +20,13 @@
-The MoE boundary first finalizes and publishes this rank's routed partial
-itself: per token, the sum over its local routes of
-`weight * bf16(route * rsqrt(mean(route**2) + eps) * expert_norm[slot])`
-(the stock `fused_post_expert_finalize` with `round_routes`; each route's
-sum of squares is the cluster's 32 warp sums exchanged through distributed
-shared memory), multicast into this rank's slot. Its CTAs are the routed
diff -- vllm/models/ergo/nvidia/specialized_decode/decode.py
@@ -1,15 +1,17 @@
-"""The Ergo specialized decode executor over the stock backbone: one request
-verifying q tokens at TP8 with EP8 experts, two fused boundaries per layer.
+"""The Ergo specialized decode executor over the stock backbone: uniform
+decode steps (every request verifying q tokens) at TP8 with EP8 experts, two
+fused boundaries per layer. A captured step of b rows runs here when every
+kernel takes b rows; others run stock.
diff -- vllm/models/ergo/nvidia/specialized_decode/global_attention.py
@@ -2,8 +2,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/boundary.py` modified +138/-149; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +112/-59; `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` modified +125/-40; `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` modified +26/-26; `vllm/models/ergo/nvidia/specialized_decode/__init__.py` modified +29/-10; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` modified +9/-7
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +86/-26; `tests/models/ergo/nvidia/specialized_decode/test_collectives.py` modified +12/-6
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72841 - [Bugfix][Parser] Stream Ergo tool-call arguments as generated

- Link: https://github.com/vllm-project/vllm/pull/72841
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/parser/ergo.py`; associated commits `a86a7c071617`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +123/-80, 322 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_ergo.py` modified +40/-7 (47 lines); hunks: -3,8 +3,6; -93,8 +91,45 @@ def test_reasoning_content_and_tool_call(tokenizer, streaming):; symbols: test_reasoning_content_and_tool_call, test_tool_call_arguments_stream_as_generated, test_schema_coercion_keeps_streamed_arguments_complete, test_forced_tool_call_is_constrained_to_the_native_format, touching `test_reasoning_content_and_tool_call, test_tool_call_arguments_stream_as_generated, test_schema_coercion_keeps_streamed_arguments_complete`; `vllm/parser/ergo.py` modified +5/-7 (12 lines); hunks: -12,7 +12,6; -22,7 +21,7; symbols: _ergo_arg_converter, _drop, ergo_config, touching `_ergo_arg_converter, _drop, ergo_config`.
- Code diff details:
  - `tests/parser/engine/test_ergo.py` modified +40/-7 (47 lines); hunks: -3,8 +3,6; -93,8 +91,45 @@ def test_reasoning_content_and_tool_call(tokenizer, streaming):; symbols: test_reasoning_content_and_tool_call, test_tool_call_arguments_stream_as_generated, test_schema_coercion_keeps_streamed_arguments_complete, test_forced_tool_call_is_constrained_to_the_native_format
  - `vllm/parser/ergo.py` modified +5/-7 (12 lines); hunks: -12,7 +12,6; -22,7 +21,7; symbols: _ergo_arg_converter, _drop, ergo_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_ergo.py
@@ -3,8 +3,6 @@
-import json
@@ -93,8 +91,45 @@ def test_reasoning_content_and_tool_call(tokenizer, streaming):
-    # Arguments are re-serialized with JSON's default separators.
-    assert calls == [{"name": "f", "arguments": json.dumps({"x": 1})}]
+    assert calls == [{"name": "f", "arguments": '{"x":1}'}]
+@pytest.mark.parametrize("content", ["x = 1\\n", "x = 1\\n" * 2000])
diff -- vllm/parser/ergo.py
@@ -12,7 +12,6 @@
-import json
@@ -22,7 +21,7 @@
-from vllm.parser.utils import extract_json_member_object
+from vllm.parser.utils import extract_json_member_object, json_member_value_extender
@@ -40,11 +39,8 @@
-    # Arguments are sent once complete, re-serialized like the reference.
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_ergo.py` modified +40/-7
  - runtime: `vllm/parser/ergo.py` modified +5/-7
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_ergo.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73751 - [Bugfix][Parser] Scan JSON-wrapped tool arguments incrementally

- Link: https://github.com/vllm-project/vllm/pull/73751
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/parser/ergo.py`; associated commits `8498899ac1dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +349/-33, 551 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_ergo.py` modified +50/-0 (50 lines); hunks: -3,6 +3,8; -285,3 +287,51 @@ def test_text_between_calls_rejects_other_control_ids(token...; symbols: test_text_between_calls_rejects_other_control_ids, test_tool_call_argument_scan_grows_linearly, counting_extract, counting_safe_prefix, touching `test_text_between_calls_rejects_other_control_ids, test_tool_call_argument_scan_grows_linearly, counting_extract`; `vllm/parser/ergo.py` modified +1/-0 (1 lines); hunks: -85,6 +85,7 @@ def ergo_config() -> ParserEngineConfig:; symbols: ergo_config, touching `ergo_config`.
- Code diff details:
  - `tests/parser/engine/test_ergo.py` modified +50/-0 (50 lines); hunks: -3,6 +3,8; -285,3 +287,51 @@ def test_text_between_calls_rejects_other_control_ids(token...; symbols: test_text_between_calls_rejects_other_control_ids, test_tool_call_argument_scan_grows_linearly, counting_extract, counting_safe_prefix
  - `vllm/parser/ergo.py` modified +1/-0 (1 lines); hunks: -85,6 +85,7 @@ def ergo_config() -> ParserEngineConfig:; symbols: ergo_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_ergo.py
@@ -3,6 +3,8 @@
+import json
@@ -285,3 +287,51 @@ def test_text_between_calls_rejects_other_control_ids(tokenizer):
+@pytest.mark.parametrize("shape", ["member_before_arguments", "many_members"])
+def test_tool_call_argument_scan_grows_linearly(tokenizer, monkeypatch, shape):
+    import vllm.parser.ergo as ergo_module
+    from vllm.parser.engine.parser_engine import ParserEngine
diff -- vllm/parser/ergo.py
@@ -85,6 +85,7 @@ def ergo_config() -> ParserEngineConfig:
+        arg_member_key="arguments",
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_ergo.py` modified +50/-0
  - runtime: `vllm/parser/ergo.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_ergo.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
