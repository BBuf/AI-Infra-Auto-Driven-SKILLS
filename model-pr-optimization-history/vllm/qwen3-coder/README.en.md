# vLLM Qwen3 Coder Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `examples/tool_chat_template_qwen3coder.jinja` | [#23099](https://github.com/vllm-project/vllm/pull/23099) |
| `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `rust/src/parser/benches/qwen3_coder.rs` | [#46583](https://github.com/vllm-project/vllm/pull/46583), [#48472](https://github.com/vllm-project/vllm/pull/48472), [#62874](https://github.com/vllm-project/vllm/pull/62874), [#71578](https://github.com/vllm-project/vllm/pull/71578), [#72172](https://github.com/vllm-project/vllm/pull/72172), [#72173](https://github.com/vllm-project/vllm/pull/72173) |
| `rust/src/parser/src/tool/qwen_coder.rs` | [#46512](https://github.com/vllm-project/vllm/pull/46512), [#46583](https://github.com/vllm-project/vllm/pull/46583), [#46584](https://github.com/vllm-project/vllm/pull/46584), [#47741](https://github.com/vllm-project/vllm/pull/47741), [#48472](https://github.com/vllm-project/vllm/pull/48472), [#49161](https://github.com/vllm-project/vllm/pull/49161), [#55417](https://github.com/vllm-project/vllm/pull/55417), [#57933](https://github.com/vllm-project/vllm/pull/57933), [#59408](https://github.com/vllm-project/vllm/pull/59408), [#62874](https://github.com/vllm-project/vllm/pull/62874), [#65375](https://github.com/vllm-project/vllm/pull/65375), [#66528](https://github.com/vllm-project/vllm/pull/66528), ... (18 total) |
| `tests/tool_parsers/test_qwen3coder_tool_parser.py` | [#30693](https://github.com/vllm-project/vllm/pull/30693), [#32240](https://github.com/vllm-project/vllm/pull/32240), [#37831](https://github.com/vllm-project/vllm/pull/37831), [#38172](https://github.com/vllm-project/vllm/pull/38172), [#38189](https://github.com/vllm-project/vllm/pull/38189), [#38751](https://github.com/vllm-project/vllm/pull/38751), [#38848](https://github.com/vllm-project/vllm/pull/38848), [#38973](https://github.com/vllm-project/vllm/pull/38973), [#40894](https://github.com/vllm-project/vllm/pull/40894), [#43243](https://github.com/vllm-project/vllm/pull/43243), [#45003](https://github.com/vllm-project/vllm/pull/45003), [#45413](https://github.com/vllm-project/vllm/pull/45413), ... (20 total) |
| `vllm/model_executor/models/qwen3_moe.py` | no retained PR matched this path |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 42
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 43
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2025-08-27 | [#23099](https://github.com/vllm-project/vllm/pull/23099) | merged | [Bugfix]: Qwen3 Coder Tool Parser | `examples/tool_chat_template_qwen3coder.jinja`, `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py` |
| 2025-12-15 | [#30693](https://github.com/vllm-project/vllm/pull/30693) | merged | [Refactor] [3/N] Move tool parser tests and run on CPU | `tests/tool_parsers/test_qwen3coder_tool_parser.py` |
| 2026-01-13 | [#32240](https://github.com/vllm-project/vllm/pull/32240) | merged | [Refactor] [6/N] to simplify the vLLM openai chat_completion serving architecture | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/entrypoints/openai/engine/protocol.py`, `vllm/entrypoints/openai/chat_completion/protocol.py` |
| 2026-03-31 | [#38189](https://github.com/vllm-project/vllm/pull/38189) | merged | [Tool Parser][2/3] Use self.tools instead of request.tools in tool parsers | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/abstract_tool_parser.py`, `vllm/tool_parsers/deepseekv32_tool_parser.py` |
| 2026-04-01 | [#38172](https://github.com/vllm-project/vllm/pull/38172) | merged | [Misc] Add 20 regression tests for 11 tool parser bug fixes | `tests/tool_parsers/test_qwen3coder_tool_parser.py` |
| 2026-04-01 | [#37831](https://github.com/vllm-project/vllm/pull/37831) | merged | [Bugfix] Fix Qwen3CoderToolParser anyOf/oneOf type resolution for nullable params | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3coder_tool_parser.py` |
| 2026-04-01 | [#38751](https://github.com/vllm-project/vllm/pull/38751) | merged | Revert "[Bugfix] Fix Qwen3CoderToolParser anyOf/oneOf type resolution for nullable params (#37831)" | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3coder_tool_parser.py` |
| 2026-04-08 | [#38848](https://github.com/vllm-project/vllm/pull/38848) | merged | [Bugfix] Fix Qwen3 tool parser for Responses API tools | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3xml_tool_parser.py` |
| 2026-05-04 | [#40894](https://github.com/vllm-project/vllm/pull/40894) | merged | feat: update xgrammar==0.2.0 to use structural tags for strict tool calling + reasoning for more models | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/structural_tag_registry.py`, `vllm/tool_parsers/abstract_tool_parser.py` |
| 2026-05-21 | [#38973](https://github.com/vllm-project/vllm/pull/38973) | merged | [ToolParser][Bugfix] Re-land: Fix anyOf/oneOf/$ref type resolution in Qwen3CoderToolParser (#37831) | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3coder_tool_parser.py` |
| 2026-05-28 | [#43243](https://github.com/vllm-project/vllm/pull/43243) | merged | fix: parse Qwen3 XML JSON arguments first | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3xml_tool_parser.py` |
| 2026-06-12 | [#45003](https://github.com/vllm-project/vllm/pull/45003) | merged | [Frontend] Support strict mode for tool calling | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3xml_tool_parser.py`, `vllm/tool_parsers/structural_tag_registry.py` |
| 2026-06-15 | [#45413](https://github.com/vllm-project/vllm/pull/45413) | merged | [Frontend] Add Streaming Parser Engine and new Qwen3 Parser | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/qwen3coder_tool_parser.py`, `vllm/reasoning/qwen3_reasoning_parser.py` |
| 2026-06-15 | [#45600](https://github.com/vllm-project/vllm/pull/45600) | merged | [Frontend] Skip structural tags for auto tool_choice without strict mode | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/structural_tag_registry.py`, `vllm/entrypoints/openai/engine/protocol.py` |
| 2026-06-18 | [#45708](https://github.com/vllm-project/vllm/pull/45708) | merged | [Tests] Add Qwen3 streaming parser delta boundary cases | `tests/tool_parsers/test_qwen3coder_tool_parser.py` |
| 2026-06-25 | [#46583](https://github.com/vllm-project/vllm/pull/46583) | merged | [Rust Frontend] Introduce unified parser interface & combined parser | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/chat/src/output/default/reasoning.rs` |
| 2026-06-25 | [#46584](https://github.com/vllm-project/vllm/pull/46584) | merged | [Rust Frontend] Make `ToolParserOutput` a seq of `ToolParserEvent` to preserve order | `rust/src/parser/src/tool/qwen_coder.rs`, `vllm/tool_parsers/rust_tool_parser.py` |
| 2026-07-01 | [#46512](https://github.com/vllm-project/vllm/pull/46512) | merged | [Rust Frontend] Add error context in tool parser failures | `rust/src/parser/src/tool/qwen_coder.rs` |
| 2026-07-13 | [#48472](https://github.com/vllm-project/vllm/pull/48472) | merged | [CI] Add SPDX license header to Rust/Protobuf sources | `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/chat/src/multimodal.rs` |
| 2026-07-16 | [#47741](https://github.com/vllm-project/vllm/pull/47741) | merged | [Rust Frontend] Add Seed-OSS tool parser | `rust/src/parser/src/tool/qwen_coder.rs` |
| 2026-07-17 | [#48846](https://github.com/vllm-project/vllm/pull/48846) | merged | [Bugfix][Tool Parser] Preserve whitespace in parameter values (MiniMax M2, Qwen3, MiniCPM5 XML) | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/tool_parsers/minicpm5xml_tool_parser.py`, `vllm/parser/qwen3.py` |
| 2026-07-20 | [#49161](https://github.com/vllm-project/vllm/pull/49161) | merged | [Rust Frontend] Bump `xgrammar-structural-tag` and enable local extension | `rust/src/parser/src/tool/qwen_coder.rs` |
| 2026-08-31 | [#54492](https://github.com/vllm-project/vllm/pull/54492) | merged | [Frontend] Move engine/protocol.py out openai folder | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/entrypoints/serve/engine/protocol.py`, `vllm/entrypoints/generate/base/protocol.py` |
| 2026-09-09 | [#55417](https://github.com/vllm-project/vllm/pull/55417) | merged | [Rust Frontend] Correctly parse whitespace framing in model output | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/parser/src/reasoning/delimited.rs`, `rust/src/parser/src/reasoning/tests.rs` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py`, `vllm/model_executor/layers/fused_moe/modular_kernel.py` |
| 2026-09-22 | [#57933](https://github.com/vllm-project/vllm/pull/57933) | merged | [Rust Frontend] Add MiMo V2.6 parser support | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/chat/src/parser/reasoning/mod.rs`, `rust/src/parser/src/reasoning/mod.rs` |
| 2026-09-30 | [#59428](https://github.com/vllm-project/vllm/pull/59428) | merged | Disable mypy `arg-type` and `assignment` checks in tests | `tests/tool_parsers/test_qwen3coder_tool_parser.py` |
| 2026-10-07 | [#59408](https://github.com/vllm-project/vllm/pull/59408) | merged | [Rust Frontend] Share `SchemaRoot` between argument coercion and grammars | `rust/src/parser/src/tool/qwen_coder.rs` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` |
| 2026-10-20 | [#62142](https://github.com/vllm-project/vllm/pull/62142) | merged | [MyPy][5/N] Fix mypy errors in hard tests/ dirs and enforce follow-imports=silent | `tests/tool_parsers/test_qwen3coder_tool_parser.py` |
| 2026-10-22 | [#62874](https://github.com/vllm-project/vllm/pull/62874) | merged | [Rust Frontend] Pass attributed deltas and the tokenizer to tool parsers | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/parser/benches/qwen3_coder.rs` |
| 2026-11-04 | [#65375](https://github.com/vllm-project/vllm/pull/65375) | merged | [Rust Frontend] Drop incomplete tool-call markup at the end of output like Python | `rust/src/parser/src/tool/qwen_coder.rs` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `tests/tool_parsers/test_qwen3coder_tool_parser.py`, `vllm/model_executor/layers/quantization/utils/config_utils.py`, `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-10 | [#66528](https://github.com/vllm-project/vllm/pull/66528) | merged | [Rust Frontend] Write tool-call arguments in the template's JSON style | `rust/src/parser/src/tool/qwen_coder.rs` |
| 2026-11-12 | [#67071](https://github.com/vllm-project/vllm/pull/67071) | merged | [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases | `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`, `vllm/entrypoints/llm.py`, `vllm/config/cache.py` |
| 2026-12-03 | [#71578](https://github.com/vllm-project/vllm/pull/71578) | merged | [Rust Frontend] Match Qwen3 Coder tool-call wrappers by token identity | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/parser/benches/qwen3_coder.rs` |
| 2026-12-04 | [#71798](https://github.com/vllm-project/vllm/pull/71798) | merged | [Rust Frontend] Force Qwen Coder family tool-call markers as tokens in the output grammar | `rust/src/parser/src/tool/qwen_coder.rs` |
| 2026-12-04 | [#71659](https://github.com/vllm-project/vllm/pull/71659) | merged | [Model] Add Qwen4 MoE | `rust/src/parser/src/tool/qwen_coder.rs`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-12-07 | [#72173](https://github.com/vllm-project/vllm/pull/72173) | merged | [Rust Frontend] Select parsers through a `ModelRegistry` | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/chat/src/parser/reasoning/mod.rs` |
| 2026-12-07 | [#72172](https://github.com/vllm-project/vllm/pull/72172) | merged | [Rust Frontend] Drop the smg parser comparison from the `vllm-parser` benches | `rust/src/parser/benches/qwen3_coder.rs` |
| 2026-12-18 | [#74873](https://github.com/vllm-project/vllm/pull/74873) | merged | [Rust Frontend] Carry `DecodedText` through the tool and unified parsers | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/tokenizer/src/incremental/attribution.rs`, `rust/src/tokenizer/src/incremental/attribution/tests.rs` |
| 2026-12-23 | [#76245](https://github.com/vllm-project/vllm/pull/76245) | merged | [Rust Frontend] Label Responses messages with `phase` and round-trip it | `rust/src/parser/src/tool/qwen_coder.rs`, `rust/src/parser/src/reasoning/tests.rs` |

## Per-PR Diff Audit Cards

### PR #23099 - [Bugfix]: Qwen3 Coder Tool Parser

- Link: https://github.com/vllm-project/vllm/pull/23099
- Status/date: merged / 2025-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_qwen3coder.jinja`; associated commits `786835807b49`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 3 files, +576/-248, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/tool_chat_template_qwen3coder.jinja` added +117/-0 (117 lines); `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py` modified +286/-243 (529 lines).
- Code diff details:
  - `examples/tool_chat_template_qwen3coder.jinja` added +117/-0 (117 lines)
  - `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py` modified +286/-243 (529 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `examples/tool_chat_template_qwen3coder.jinja` added +117/-0
  - runtime: `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py` modified +286/-243
- Risk and verification: Runtime changes concentrate in `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30693 - [Refactor] [3/N] Move tool parser tests and run on CPU

- Link: https://github.com/vllm-project/vllm/pull/30693
- Status/date: merged / 2025-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `ed586e7724fd`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 16 files, +14/-53, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` renamed +0/-2 (2 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` renamed +0/-2 (2 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` renamed +0/-2
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #32240 - [Refactor] [6/N] to simplify the vLLM openai chat_completion serving architecture

- Link: https://github.com/vllm-project/vllm/pull/32240
- Status/date: merged / 2026-01-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `fefce49807a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 128 files, +1310/-1097, 3603 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +3/-1 (4 lines); hunks: -6,9 +6,11; `vllm/entrypoints/openai/engine/protocol.py` renamed +89/-847 (936 lines); hunks: -11,10 +11,6; -234,20 +230,6 @@ class FunctionDefinition(OpenAIBaseModel):; symbols: FunctionDefinition, ChatCompletionToolsParam, ChatCompletionNamedFunction, ChatCompletionNamedToolChoiceParam, touching `FunctionDefinition, ChatCompletionToolsParam, ChatCompletionNamedFunction`; `vllm/entrypoints/openai/chat_completion/protocol.py` added +654/-0 (654 lines); hunks: -0,0 +1,654; symbols: ChatMessage, handle_deprecated_reasoning_content, ChatCompletionLogProb, ChatCompletionLogProbsContent, touching `ChatMessage, handle_deprecated_reasoning_content, ChatCompletionLogProb`; `vllm/entrypoints/serve/tokenize/protocol.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TokenizeCompletionRequest, TokenizeChatRequest, check_generation_prompt, TokenizeResponse, touching `TokenizeCompletionRequest, TokenizeChatRequest, check_generation_prompt`.
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +3/-1 (4 lines); hunks: -6,9 +6,11
  - `vllm/entrypoints/openai/engine/protocol.py` renamed +89/-847 (936 lines); hunks: -11,10 +11,6; -234,20 +230,6 @@ class FunctionDefinition(OpenAIBaseModel):; symbols: FunctionDefinition, ChatCompletionToolsParam, ChatCompletionNamedFunction, ChatCompletionNamedToolChoiceParam
  - `vllm/entrypoints/openai/chat_completion/protocol.py` added +654/-0 (654 lines); hunks: -0,0 +1,654; symbols: ChatMessage, handle_deprecated_reasoning_content, ChatCompletionLogProb, ChatCompletionLogProbsContent
  - `vllm/entrypoints/serve/tokenize/protocol.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TokenizeCompletionRequest, TokenizeChatRequest, check_generation_prompt, TokenizeResponse
  - `vllm/entrypoints/openai/chat_completion/api_router.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: chat, create_chat_completion, attach_router
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_qwen3coder_tool_parser.py
@@ -6,9 +6,11 @@
-from vllm.entrypoints.openai.protocol import (
+from vllm.entrypoints.openai.chat_completion.protocol import (
+)
+from vllm.entrypoints.openai.engine.protocol import (
diff -- vllm/entrypoints/openai/engine/protocol.py
@@ -11,10 +11,6 @@
-from openai.types.chat.chat_completion_audio import (
-    ChatCompletionAudio as OpenAIChatCompletionAudio,
-)
-from openai.types.chat.chat_completion_message import Annotation as OpenAIAnnotation
@@ -234,20 +230,6 @@ class FunctionDefinition(OpenAIBaseModel):
-class ChatCompletionToolsParam(OpenAIBaseModel):
diff -- vllm/entrypoints/openai/chat_completion/protocol.py
@@ -0,0 +1,654 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +3/-1
  - runtime: `vllm/entrypoints/openai/engine/protocol.py` renamed +89/-847; `vllm/entrypoints/openai/chat_completion/protocol.py` added +654/-0; `vllm/entrypoints/serve/tokenize/protocol.py` added +139/-0; `vllm/entrypoints/openai/chat_completion/api_router.py` added +77/-0; `vllm/entrypoints/openai/api_server.py` modified +11/-48; `vllm/entrypoints/openai/chat_completion/serving.py` renamed +16/-14
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38189 - [Tool Parser][2/3] Use self.tools instead of request.tools in tool parsers

- Link: https://github.com/vllm-project/vllm/pull/38189
- Status/date: merged / 2026-03-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `d53cb9cb8e9e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 16 files, +113/-105, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +10/-12 (22 lines); `vllm/tool_parsers/abstract_tool_parser.py` modified +10/-1 (11 lines); `vllm/tool_parsers/deepseekv32_tool_parser.py` modified +3/-6 (9 lines); `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +3/-5 (8 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +10/-12 (22 lines)
  - `vllm/tool_parsers/abstract_tool_parser.py` modified +10/-1 (11 lines)
  - `vllm/tool_parsers/deepseekv32_tool_parser.py` modified +3/-6 (9 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +3/-5 (8 lines)
  - `vllm/tool_parsers/minimax_m2_tool_parser.py` modified +2/-4 (6 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +10/-12
  - runtime: `vllm/tool_parsers/abstract_tool_parser.py` modified +10/-1; `vllm/tool_parsers/deepseekv32_tool_parser.py` modified +3/-6; `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +3/-5; `vllm/tool_parsers/minimax_m2_tool_parser.py` modified +2/-4; `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +2/-4; `vllm/tool_parsers/step3_tool_parser.py` modified +2/-4
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38172 - [Misc] Add 20 regression tests for 11 tool parser bug fixes

- Link: https://github.com/vllm-project/vllm/pull/38172
- Status/date: merged / 2026-04-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `cb0b4432746f`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 7 files, +700/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +154/-0 (154 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +154/-0 (154 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +154/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37831 - [Bugfix] Fix Qwen3CoderToolParser anyOf/oneOf type resolution for nullable params

- Link: https://github.com/vllm-project/vllm/pull/37831
- Status/date: merged / 2026-04-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `582340f27366`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +254/-14, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +202/-0 (202 lines); `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +52/-14 (66 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +202/-0 (202 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +52/-14 (66 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +202/-0
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +52/-14
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38751 - Revert "[Bugfix] Fix Qwen3CoderToolParser anyOf/oneOf type resolution for nullable params (#37831)"

- Link: https://github.com/vllm-project/vllm/pull/38751
- Status/date: merged / 2026-04-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `1785dc55014c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +14/-254, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +0/-202 (202 lines); `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-52 (66 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +0/-202 (202 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-52 (66 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +0/-202
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-52
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38848 - [Bugfix] Fix Qwen3 tool parser for Responses API tools

- Link: https://github.com/vllm-project/vllm/pull/38848
- Status/date: merged / 2026-04-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `9ea7d670d85b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +99/-113, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +73/-55 (128 lines); `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +6/-31 (37 lines); `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +6/-27 (33 lines); `vllm/tool_parsers/utils.py` modified +14/-0 (14 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +73/-55 (128 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +6/-31 (37 lines)
  - `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +6/-27 (33 lines)
  - `vllm/tool_parsers/utils.py` modified +14/-0 (14 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +73/-55
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +6/-31; `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +6/-27; `vllm/tool_parsers/utils.py` modified +14/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40894 - feat: update xgrammar==0.2.0 to use structural tags for strict tool calling + reasoning for more models

- Link: https://github.com/vllm-project/vllm/pull/40894
- Status/date: merged / 2026-05-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `844df5426940`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 10 files, +613/-6, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +109/-0 (109 lines); `vllm/tool_parsers/structural_tag_registry.py` added +330/-0 (330 lines); `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-4 (40 lines); `vllm/entrypoints/openai/api_server.py` modified +15/-0 (15 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +109/-0 (109 lines)
  - `vllm/tool_parsers/structural_tag_registry.py` added +330/-0 (330 lines)
  - `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-4 (40 lines)
  - `vllm/entrypoints/openai/api_server.py` modified +15/-0 (15 lines)
  - `vllm/tool_parsers/deepseekv4_tool_parser.py` modified +15/-0 (15 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +109/-0
  - runtime: `vllm/tool_parsers/structural_tag_registry.py` added +330/-0; `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-4; `vllm/entrypoints/openai/api_server.py` modified +15/-0; `vllm/tool_parsers/deepseekv4_tool_parser.py` modified +15/-0; `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-0; `vllm/envs.py` modified +7/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38973 - [ToolParser][Bugfix] Re-land: Fix anyOf/oneOf/$ref type resolution in Qwen3CoderToolParser (#37831)

- Link: https://github.com/vllm-project/vllm/pull/38973
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `d97ba29fdcf2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +193/-108, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +184/-0 (184 lines); `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +9/-108 (117 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +184/-0 (184 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +9/-108 (117 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +184/-0
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +9/-108
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43243 - fix: parse Qwen3 XML JSON arguments first

- Link: https://github.com/vllm-project/vllm/pull/43243
- Status/date: merged / 2026-05-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `05ac82962982`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +66/-2, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +62/-1 (63 lines); `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +4/-1 (5 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +62/-1 (63 lines)
  - `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +4/-1 (5 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +62/-1
  - runtime: `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +4/-1
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45003 - [Frontend] Support strict mode for tool calling

- Link: https://github.com/vllm-project/vllm/pull/45003
- Status/date: merged / 2026-06-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `2043258decb0`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 29 files, +672/-1936, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +13/-190 (203 lines); `vllm/tool_parsers/qwen3xml_tool_parser.py` deleted +0/-1300 (1300 lines); `vllm/tool_parsers/structural_tag_registry.py` modified +174/-240 (414 lines); `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-28 (64 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +13/-190 (203 lines)
  - `vllm/tool_parsers/qwen3xml_tool_parser.py` deleted +0/-1300 (1300 lines)
  - `vllm/tool_parsers/structural_tag_registry.py` modified +174/-240 (414 lines)
  - `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-28 (64 lines)
  - `vllm/entrypoints/serve/render/serving.py` modified +24/-28 (52 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +13/-190
  - runtime: `vllm/tool_parsers/qwen3xml_tool_parser.py` deleted +0/-1300; `vllm/tool_parsers/structural_tag_registry.py` modified +174/-240; `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-28; `vllm/entrypoints/serve/render/serving.py` modified +24/-28; `vllm/tool_parsers/deepseekv4_tool_parser.py` modified +1/-15; `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +1/-14
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45413 - [Frontend] Add Streaming Parser Engine and new Qwen3 Parser

- Link: https://github.com/vllm-project/vllm/pull/45413
- Status/date: merged / 2026-06-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `c4a3f9d13709`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 33 files, +8492/-902, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +115/-43 (158 lines); `vllm/tool_parsers/qwen3coder_tool_parser.py` deleted +0/-586 (586 lines); `vllm/reasoning/qwen3_reasoning_parser.py` deleted +0/-231 (231 lines); `vllm/reasoning/abs_reasoning_parsers.py` modified +15/-2 (17 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +115/-43 (158 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` deleted +0/-586 (586 lines)
  - `vllm/reasoning/qwen3_reasoning_parser.py` deleted +0/-231 (231 lines)
  - `vllm/reasoning/abs_reasoning_parsers.py` modified +15/-2 (17 lines)
  - `vllm/reasoning/__init__.py` modified +6/-6 (12 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +115/-43
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` deleted +0/-586; `vllm/reasoning/qwen3_reasoning_parser.py` deleted +0/-231; `vllm/reasoning/abs_reasoning_parsers.py` modified +15/-2; `vllm/reasoning/__init__.py` modified +6/-6; `vllm/tool_parsers/__init__.py` modified +6/-6; `vllm/tool_parsers/qwen3_engine_tool_parser.py` added +8/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45600 - [Frontend] Skip structural tags for auto tool_choice without strict mode

- Link: https://github.com/vllm-project/vllm/pull/45600
- Status/date: merged / 2026-06-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `cd9078fe5911`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 8 files, +111/-24, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +22/-2 (24 lines); `vllm/tool_parsers/structural_tag_registry.py` modified +14/-0 (14 lines); `vllm/entrypoints/openai/engine/protocol.py` modified +3/-0 (3 lines); `vllm/entrypoints/anthropic/protocol.py` modified +1/-0 (1 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +22/-2 (24 lines)
  - `vllm/tool_parsers/structural_tag_registry.py` modified +14/-0 (14 lines)
  - `vllm/entrypoints/openai/engine/protocol.py` modified +3/-0 (3 lines)
  - `vllm/entrypoints/anthropic/protocol.py` modified +1/-0 (1 lines)
  - `vllm/entrypoints/anthropic/serving.py` modified +1/-0 (1 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +22/-2
  - runtime: `vllm/tool_parsers/structural_tag_registry.py` modified +14/-0; `vllm/entrypoints/openai/engine/protocol.py` modified +3/-0; `vllm/entrypoints/anthropic/protocol.py` modified +1/-0; `vllm/entrypoints/anthropic/serving.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45708 - [Tests] Add Qwen3 streaming parser delta boundary cases

- Link: https://github.com/vllm-project/vllm/pull/45708
- Status/date: merged / 2026-06-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `a0df04e4775e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +67/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +67/-0 (67 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +67/-0 (67 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +67/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46583 - [Rust Frontend] Introduce unified parser interface & combined parser

- Link: https://github.com/vllm-project/vllm/pull/46583
- Status/date: merged / 2026-06-25
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `76c3c4ff63d6`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 74 files, +1204/-1745, 3662 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` renamed +3/-3 (6 lines); hunks: -7,7 +7,7 @@ use winnow::token::{literal, take_until};; -241,8 +241,8 @@ mod tests {; `rust/src/parser/benches/qwen3_coder.rs` renamed +2/-2 (4 lines); hunks: -2,8 +2,8 @@ use std::time::Duration;; `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509 (509 lines); hunks: -1,509 +0,0; `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12 (12 lines); hunks: -1,12 +0,0.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` renamed +3/-3 (6 lines); hunks: -7,7 +7,7 @@ use winnow::token::{literal, take_until};; -241,8 +241,8 @@ mod tests {
  - `rust/src/parser/benches/qwen3_coder.rs` renamed +2/-2 (4 lines); hunks: -2,8 +2,8 @@ use std::time::Duration;
  - `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509 (509 lines); hunks: -1,509 +0,0
  - `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12 (12 lines); hunks: -1,12 +0,0
  - `rust/src/chat/src/parser/reasoning/mod.rs` modified +2/-2 (4 lines); hunks: -2,7 +2,7; -34,7 +34,7 @@ pub mod names {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -7,7 +7,7 @@ use winnow::token::{literal, take_until};
-use crate::Tool;
+use crate::tool::Tool;
@@ -241,8 +241,8 @@ mod tests {
-    use crate::test_utils::{collect_stream, split_by_chars, test_tools};
-    use crate::{ToolParserOutput, ToolParserTestExt as _};
+    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tools};
diff -- rust/src/parser/benches/qwen3_coder.rs
@@ -2,8 +2,8 @@ use std::time::Duration;
-use vllm_tool_parser::test_utils::{split_by_chars, test_tools};
-use vllm_tool_parser::{Qwen3CoderToolParser, Tool, ToolParser};
+use vllm_parser::tool::test_utils::{split_by_chars, test_tools};
+use vllm_parser::tool::{Qwen3CoderToolParser, Tool, ToolParser};
diff -- rust/src/chat/src/output/default/reasoning.rs
@@ -1,509 +0,0 @@
-//! Adapts decoded text updates into reasoning-aware assistant deltas.
-//!
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` renamed +3/-3; `rust/src/parser/benches/qwen3_coder.rs` renamed +2/-2
  - runtime: `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509; `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12; `rust/src/chat/src/parser/reasoning/mod.rs` modified +2/-2; `rust/src/parser/src/reasoning/gemma4.rs` renamed +1/-1; `rust/src/parser/src/reasoning/seed_oss.rs` renamed +1/-1; `rust/src/parser/src/reasoning/step3p5.rs` renamed +1/-1
- Risk and verification: Runtime changes concentrate in `rust/src/chat/src/output/default/reasoning.rs`, `rust/src/reasoning-parser/Cargo.toml`, `rust/src/chat/src/parser/reasoning/mod.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46584 - [Rust Frontend] Make `ToolParserOutput` a seq of `ToolParserEvent` to preserve order

- Link: https://github.com/vllm-project/vllm/pull/46584
- Status/date: merged / 2026-06-25
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `4d3b4b9b01ef`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 32 files, +1153/-818, 4000 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +65/-65 (130 lines); hunks: -74,7 +74,7 @@ impl Qwen3CoderToolParser {; -87,7 +87,7 @@ impl Qwen3CoderToolParser {; `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1 (2 lines); hunks: -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, d...; symbols: _parse_complete, extract_tool_calls, touching `_parse_complete, extract_tool_calls`.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +65/-65 (130 lines); hunks: -74,7 +74,7 @@ impl Qwen3CoderToolParser {; -87,7 +87,7 @@ impl Qwen3CoderToolParser {
  - `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1 (2 lines); hunks: -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, d...; symbols: _parse_complete, extract_tool_calls
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -74,7 +74,7 @@ impl Qwen3CoderToolParser {
-                output.normal_text.push_str(&self.buffer[..consumed_len]);
+                output.push_text(&self.buffer[..consumed_len]);
@@ -87,7 +87,7 @@ impl Qwen3CoderToolParser {
-                output.calls.push(ToolCallDelta {
+                output.push_call(ToolCallDelta {
@@ -138,7 +138,7 @@ impl ToolParser for Qwen3CoderToolParser {
diff -- vllm/tool_parsers/rust_tool_parser.py
@@ -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, dict[int, str]] | Non
-        return output.coalesce_calls(), tool_call_ids
+        return output.coalesce(), tool_call_ids
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +65/-65
  - runtime: `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/rust_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46512 - [Rust Frontend] Add error context in tool parser failures

- Link: https://github.com/vllm-project/vllm/pull/46512
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `aeb35b90f0b6`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +57/-19, 190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-2 (5 lines); hunks: -685,7 +685,8 @@ mod tests {; -697,7 +698,7 @@ mod tests {.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-2 (5 lines); hunks: -685,7 +685,8 @@ mod tests {; -697,7 +698,7 @@ mod tests {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -685,7 +685,8 @@ mod tests {
-        expect!["tool parser parsing failed: "].assert_eq(&error.to_report_string());
+        expect![[r#"tool parser parsing failed: near "\n<bad>\n</tool_call>": "#]]
+            .assert_eq(&error.to_report_string());
@@ -697,7 +698,7 @@ mod tests {
-        expect!["tool parser parsing failed: "].assert_eq(&error.to_report_string());
+        expect![[r#"tool parser parsing failed: near "\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>": "#]].assert_eq(&error.to_report_string());
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-2
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #48472 - [CI] Add SPDX license header to Rust/Protobuf sources

- Link: https://github.com/vllm-project/vllm/pull/48472
- Status/date: merged / 2026-07-13
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `487dfb34185e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 253 files, +813/-30, 1921 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/benches/qwen3_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6; `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6; `rust/src/chat/src/multimodal.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6; `rust/src/chat/src/multimodal/expand.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6.
- Code diff details:
  - `rust/src/parser/benches/qwen3_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal/expand.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal/image.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
- Key code excerpts:

```diff
diff -- rust/src/parser/benches/qwen3_coder.rs
@@ -1,3 +1,6 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -1,3 +1,6 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- rust/src/chat/src/multimodal.rs
@@ -1,3 +1,6 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- rust/src/chat/src/multimodal/expand.rs
@@ -1,3 +1,6 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- rust/src/chat/src/multimodal/image.rs
@@ -1,3 +1,6 @@
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/benches/qwen3_coder.rs` modified +3/-0; `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-0
  - runtime: `rust/src/chat/src/multimodal.rs` modified +3/-0; `rust/src/chat/src/multimodal/expand.rs` modified +3/-0; `rust/src/chat/src/multimodal/image.rs` modified +3/-0; `rust/src/chat/src/multimodal/tensor.rs` modified +3/-0; `rust/src/chat/src/multimodal/video.rs` modified +3/-0; `rust/src/chat/src/parser/reasoning/mod.rs` modified +3/-0
- Risk and verification: Runtime changes concentrate in `rust/src/chat/src/multimodal.rs`, `rust/src/chat/src/multimodal/expand.rs`, `rust/src/chat/src/multimodal/image.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47741 - [Rust Frontend] Add Seed-OSS tool parser

- Link: https://github.com/vllm-project/vllm/pull/47741
- Status/date: merged / 2026-07-16
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `ea1d65fe6df2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 7 files, +332/-18, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +64/-13 (77 lines).
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +64/-13 (77 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +64/-13
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #48846 - [Bugfix][Tool Parser] Preserve whitespace in parameter values (MiniMax M2, Qwen3, MiniCPM5 XML)

- Link: https://github.com/vllm-project/vllm/pull/48846
- Status/date: merged / 2026-07-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `11d291511a35`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +164/-9, 249 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +55/-0 (55 lines); hunks: -1482,3 +1482,58 @@ class TestParser(DelegatingParser):; symbols: TestParser, foo, TestParameterWhitespace, test_whitespace_preserved, touching `TestParser, foo, TestParameterWhitespace`; `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3 (8 lines); hunks: -360,7 +360,7 @@ def _parse_function_block(; -392,7 +392,8 @@ def _parse_function_block(; symbols: _parse_function_block, _parse_partial_params, touching `_parse_function_block, _parse_partial_params`; `vllm/parser/qwen3.py` modified +11/-2 (13 lines); hunks: -56,13 +56,22; -71,7 +80,7 @@ def _qwen3_arg_converter(raw_args: str, partial: bool) -> str:; symbols: _trim_wrapping_newlines, _qwen3_arg_converter, touching `_trim_wrapping_newlines, _qwen3_arg_converter`; `vllm/parser/minimax_m2.py` modified +5/-2 (7 lines); hunks: -69,7 +69,9 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; -82,7 +84,8 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; symbols: _minimax_m2_arg_converter, touching `_minimax_m2_arg_converter`.
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +55/-0 (55 lines); hunks: -1482,3 +1482,58 @@ class TestParser(DelegatingParser):; symbols: TestParser, foo, TestParameterWhitespace, test_whitespace_preserved
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3 (8 lines); hunks: -360,7 +360,7 @@ def _parse_function_block(; -392,7 +392,8 @@ def _parse_function_block(; symbols: _parse_function_block, _parse_partial_params
  - `vllm/parser/qwen3.py` modified +11/-2 (13 lines); hunks: -56,13 +56,22; -71,7 +80,7 @@ def _qwen3_arg_converter(raw_args: str, partial: bool) -> str:; symbols: _trim_wrapping_newlines, _qwen3_arg_converter
  - `vllm/parser/minimax_m2.py` modified +5/-2 (7 lines); hunks: -69,7 +69,9 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; -82,7 +84,8 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; symbols: _minimax_m2_arg_converter
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_qwen3coder_tool_parser.py
@@ -1482,3 +1482,58 @@ class TestParser(DelegatingParser):
+WRITE_FILE_TOOLS = [
+    ChatCompletionToolsParam(
+        type="function",
+        function={
+            "name": "write_file",
+            "parameters": {
diff -- vllm/tool_parsers/minicpm5xml_tool_parser.py
@@ -360,7 +360,7 @@ def _parse_function_block(
-                val_text = (param.text or "").strip()
+                val_text = param.text or ""
@@ -392,7 +392,8 @@ def _parse_function_block(
-                val_text = val_text.strip()
+                else:
+                    val_text = val_text.strip()
diff -- vllm/parser/qwen3.py
@@ -56,13 +56,22 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +55/-0
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3; `vllm/parser/qwen3.py` modified +11/-2; `vllm/parser/minimax_m2.py` modified +5/-2
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49161 - [Rust Frontend] Bump `xgrammar-structural-tag` and enable local extension

- Link: https://github.com/vllm-project/vllm/pull/49161
- Status/date: merged / 2026-07-20
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `e2d7adeb642b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 20 files, +84/-85, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +7/-10 (17 lines).
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +7/-10 (17 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +7/-10
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #54492 - [Frontend] Move engine/protocol.py out openai folder

- Link: https://github.com/vllm-project/vllm/pull/54492
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `eeb549a74dbf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 194 files, +550/-585, 3199 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-5 (10 lines); hunks: -9,18 +9,18; `vllm/entrypoints/serve/engine/protocol.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo, touching `OpenAIBaseModel, field, __log_extra_fields__`; `vllm/entrypoints/generate/base/protocol.py` renamed +3/-110 (113 lines); hunks: -4,26 +4,23; -33,102 +30,6; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo, touching `OpenAIBaseModel, field, __log_extra_fields__`; `vllm/entrypoints/generate/base/serving.py` modified +8/-10 (18 lines); hunks: -5,27 +5,28; -38,9 +39,6.
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-5 (10 lines); hunks: -9,18 +9,18
  - `vllm/entrypoints/serve/engine/protocol.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo
  - `vllm/entrypoints/generate/base/protocol.py` renamed +3/-110 (113 lines); hunks: -4,26 +4,23; -33,102 +30,6; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo
  - `vllm/entrypoints/generate/base/serving.py` modified +8/-10 (18 lines); hunks: -5,27 +5,28; -38,9 +39,6
  - `vllm/entrypoints/openai/chat_completion/serving.py` modified +10/-8 (18 lines); hunks: -16,9 +16,15; -36,23 +42,19
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_qwen3coder_tool_parser.py
@@ -9,18 +9,18 @@
+from vllm.entrypoints.generate.base.protocol import (
+    DeltaMessage,
+    FunctionCall,
+    ToolCall,
+)
-from vllm.entrypoints.openai.engine.protocol import (
diff -- vllm/entrypoints/serve/engine/protocol.py
@@ -0,0 +1,115 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from
+# https://github.com/lm-sys/FastChat/blob/168ccc29d3f7edc50823016105c024fe2282732a/fastchat/protocol/openai_api_protocol.py
+import time
+from typing import ClassVar
diff -- vllm/entrypoints/generate/base/protocol.py
@@ -4,26 +4,23 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-5
  - runtime: `vllm/entrypoints/serve/engine/protocol.py` added +115/-0; `vllm/entrypoints/generate/base/protocol.py` renamed +3/-110; `vllm/entrypoints/generate/base/serving.py` modified +8/-10; `vllm/entrypoints/openai/chat_completion/serving.py` modified +10/-8; `vllm/entrypoints/anthropic/serving.py` modified +6/-7; `vllm/entrypoints/cohere/serving.py` modified +6/-7
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55417 - [Rust Frontend] Correctly parse whitespace framing in model output

- Link: https://github.com/vllm-project/vllm/pull/55417
- Status/date: merged / 2026-09-09
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `fc6b6e1feb26`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 36 files, +781/-316, 1881 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +29/-21 (50 lines); hunks: -8,7 +8,7 @@ use winnow::stream::Partial;; -31,6 +31,8 @@ pub(crate) struct QwenCoderConfig {; `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99 (273 lines); hunks: -4,6 +4,90; -18,54 +102,45 @@ use super::{ReasoningDelta, ReasoningError, Result};; `rust/src/parser/src/reasoning/tests.rs` modified +190/-10 (200 lines); hunks: -8,8 +8,9 @@ use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, Tok...; -57,7 +58,9 @@ pub(crate) fn content_str(delta: &ReasoningDelta) -> Option {; `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94 (109 lines); hunks: -3,89 +3,27; -97,32 +35,15 @@ impl ReasoningParser for Step3p5ReasoningParser {.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +29/-21 (50 lines); hunks: -8,7 +8,7 @@ use winnow::stream::Partial;; -31,6 +31,8 @@ pub(crate) struct QwenCoderConfig {
  - `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99 (273 lines); hunks: -4,6 +4,90; -18,54 +102,45 @@ use super::{ReasoningDelta, ReasoningError, Result};
  - `rust/src/parser/src/reasoning/tests.rs` modified +190/-10 (200 lines); hunks: -8,8 +8,9 @@ use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, Tok...; -57,7 +58,9 @@ pub(crate) fn content_str(delta: &ReasoningDelta) -> Option {
  - `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94 (109 lines); hunks: -3,89 +3,27; -97,32 +35,15 @@ impl ReasoningParser for Step3p5ReasoningParser {
  - `rust/src/parser/src/reasoning/glm45.rs` added +48/-0 (48 lines); hunks: -0,0 +1,48
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -8,7 +8,7 @@ use winnow::stream::Partial;
-use super::utils::{MarkerScanState, parse_buffered_event, safe_text_len, take_until_marker};
+use super::utils::{MarkerScanState, parse_buffered_event, safe_text_len_mul, take_until_marker};
@@ -31,6 +31,8 @@ pub(crate) struct QwenCoderConfig {
+    pub(crate) first_tool_call_start: &'static str,
+    pub(crate) next_tool_call_start: &'static str,
@@ -38,6 +40,8 @@ pub(crate) struct QwenCoderConfig {
diff -- rust/src/parser/src/reasoning/delimited.rs
@@ -4,6 +4,90 @@
+use crate::utils::partial_prefix_len;
+/// Build a delimited reasoning parser with fixed text at each boundary.
+pub(crate) struct DelimitedReasoningParserBuilder {
+    tokenizer: DynTokenizer,
+    start_token: String,
+    end_token: String,
diff -- rust/src/parser/src/reasoning/tests.rs
@@ -8,8 +8,9 @@ use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, TokenAttribution};
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +29/-21
  - runtime: `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99; `rust/src/parser/src/reasoning/tests.rs` modified +190/-10; `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94; `rust/src/parser/src/reasoning/glm45.rs` added +48/-0; `rust/src/parser/src/reasoning/deepseek_v3.rs` added +45/-0; `rust/src/parser/src/reasoning/mod.rs` modified +21/-14
- Risk and verification: Runtime changes concentrate in `rust/src/parser/src/reasoning/delimited.rs`, `rust/src/parser/src/reasoning/tests.rs`, `rust/src/parser/src/reasoning/step3p5.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- Link: https://github.com/vllm-project/vllm/pull/52136
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `8c1557a79c53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2002 files, +15050/-14295, 84301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +7/-7 (14 lines); hunks: -423,7 +423,7 @@ def test_extract_tool_calls(; -444,7 +444,7 @@ def test_extract_tool_calls_fallback_no_tags(; symbols: test_extract_tool_calls, test_extract_tool_calls_fallback_no_tags, test_extract_tool_calls_type_conversion, test_extract_tool_calls_streaming, touching `test_extract_tool_calls, test_extract_tool_calls_fallback_no_tags, test_extract_tool_calls_type_conversion`; `vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py` modified +201/-99 (300 lines); hunks: -23,18 +23,20; -57,8 +59,7 @@ def chunk_kda_fwd_kernel_inter_solve_fused(; symbols: chunk_kda_fwd_kernel_inter_solve_fused, touching `chunk_kda_fwd_kernel_inter_solve_fused`; `vllm/model_executor/layers/fused_moe/modular_kernel.py` modified +116/-157 (273 lines); hunks: -84,9 +84,7; -97,9 +95,7 @@ class FusedMoEActivationFormat(Enum):; symbols: FusedMoEActivationFormat, ExpertTokensMetadata, make_from_list, TopKWeightAndReduce, touching `FusedMoEActivationFormat, ExpertTokensMetadata, make_from_list`; `vllm/model_executor/models/deepencoder.py` modified +62/-60 (122 lines); hunks: -248,23 +248,23 @@ def __init__(; -363,7 +363,8 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: __init__, forward, Block, touching `__init__, forward, Block`.
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +7/-7 (14 lines); hunks: -423,7 +423,7 @@ def test_extract_tool_calls(; -444,7 +444,7 @@ def test_extract_tool_calls_fallback_no_tags(; symbols: test_extract_tool_calls, test_extract_tool_calls_fallback_no_tags, test_extract_tool_calls_type_conversion, test_extract_tool_calls_streaming
  - `vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py` modified +201/-99 (300 lines); hunks: -23,18 +23,20; -57,8 +59,7 @@ def chunk_kda_fwd_kernel_inter_solve_fused(; symbols: chunk_kda_fwd_kernel_inter_solve_fused
  - `vllm/model_executor/layers/fused_moe/modular_kernel.py` modified +116/-157 (273 lines); hunks: -84,9 +84,7; -97,9 +95,7 @@ class FusedMoEActivationFormat(Enum):; symbols: FusedMoEActivationFormat, ExpertTokensMetadata, make_from_list, TopKWeightAndReduce
  - `vllm/model_executor/models/deepencoder.py` modified +62/-60 (122 lines); hunks: -248,23 +248,23 @@ def __init__(; -363,7 +363,8 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: __init__, forward, Block
  - `vllm/model_executor/models/interfaces.py` modified +51/-56 (107 lines); hunks: -112,8 +112,7 @@ def process_delta(self, text_delta: str, finished: bool) ->...; -225,20 +224,18 @@ class SupportsMultiModal(SupportsMultiModalEmbeddings, Pro...; symbols: process_delta, _require_is_multimodal, SupportsMultiModal, get_placeholder_str
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_qwen3coder_tool_parser.py
@@ -423,7 +423,7 @@ def test_extract_tool_calls(
-    """Test fallback parsing when XML tags are missing"""
+    """Test fallback parsing when XML tags are missing."""
@@ -444,7 +444,7 @@ def test_extract_tool_calls_fallback_no_tags(
-    """Test parameter type conversion based on tool schema"""
+    """Test parameter type conversion based on tool schema."""
@@ -862,7 +862,7 @@ def test_extract_tool_calls_streaming(
diff -- vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py
@@ -23,18 +23,20 @@
-@triton.heuristics({
-    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
-})
+@triton.heuristics(
+    {
+        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
diff -- vllm/model_executor/layers/fused_moe/modular_kernel.py
@@ -84,9 +84,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +7/-7
  - runtime: `vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py` modified +201/-99; `vllm/model_executor/layers/fused_moe/modular_kernel.py` modified +116/-157; `vllm/model_executor/models/deepencoder.py` modified +62/-60; `vllm/model_executor/models/interfaces.py` modified +51/-56; `vllm/model_executor/layers/fused_moe/config.py` modified +26/-62; `vllm/multimodal/processing/processor.py` modified +29/-56
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57933 - [Rust Frontend] Add MiMo V2.6 parser support

- Link: https://github.com/vllm-project/vllm/pull/57933
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `ff3c9cba3f45`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 13 files, +251/-36, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +27/-14 (41 lines); `rust/src/chat/src/parser/reasoning/mod.rs` modified +7/-4 (11 lines); `rust/src/parser/src/reasoning/mod.rs` modified +2/-0 (2 lines).
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +27/-14 (41 lines)
  - `rust/src/chat/src/parser/reasoning/mod.rs` modified +7/-4 (11 lines)
  - `rust/src/parser/src/reasoning/mod.rs` modified +2/-0 (2 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +27/-14
  - runtime: `rust/src/chat/src/parser/reasoning/mod.rs` modified +7/-4; `rust/src/parser/src/reasoning/mod.rs` modified +2/-0
- Risk and verification: Runtime changes concentrate in `rust/src/chat/src/parser/reasoning/mod.rs`, `rust/src/parser/src/reasoning/mod.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59428 - Disable mypy `arg-type` and `assignment` checks in tests

- Link: https://github.com/vllm-project/vllm/pull/59428
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `fc2c801ad93b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 131 files, +402/-409, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +1/-1 (2 lines).
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +1/-1 (2 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59408 - [Rust Frontend] Share `SchemaRoot` between argument coercion and grammars

- Link: https://github.com/vllm-project/vllm/pull/59408
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `bc8dd4ad275c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 6 files, +857/-441, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +34/-1 (35 lines).
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +34/-1 (35 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +34/-1
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206.
- Code diff details:
  - `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206
- Key code excerpts:

```diff
diff -- recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml
@@ -0,0 +1,206 @@
+meta:
+  title: "Qwen3-Coder-480B-A35B-Instruct"
+  slug: "qwen3-coder-480b-a35b-instruct"
+  provider: "Qwen"
+  description: "Large coder MoE with 480B total / 35B active parameters, strong tool-use and code generation capabilities."
+  date_added: 2025-07-23
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` added +206/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62142 - [MyPy][5/N] Fix mypy errors in hard tests/ dirs and enforce follow-imports=silent

- Link: https://github.com/vllm-project/vllm/pull/62142
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `1e330b1019b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 118 files, +1110/-524, 5170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +6/-4 (10 lines); hunks: -9,6 +9,7; -653,7 +654,7 @@ def test_extract_tool_calls_anyof_type_conversion_streaming(...; symbols: test_extract_tool_calls_anyof_type_conversion_streaming, test_extract_tool_calls_streaming, test_extract_tool_calls_streaming_missing_closing_tag, test_extract_tool_calls_streaming_incremental, touching `test_extract_tool_calls_anyof_type_conversion_streaming, test_extract_tool_calls_streaming, test_extract_tool_calls_streaming_missing_closing_tag`.
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +6/-4 (10 lines); hunks: -9,6 +9,7; -653,7 +654,7 @@ def test_extract_tool_calls_anyof_type_conversion_streaming(...; symbols: test_extract_tool_calls_anyof_type_conversion_streaming, test_extract_tool_calls_streaming, test_extract_tool_calls_streaming_missing_closing_tag, test_extract_tool_calls_streaming_incremental
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_qwen3coder_tool_parser.py
@@ -9,6 +9,7 @@
+from tests.tool_parsers.utils import ToolState, ToolStateWithHeader
@@ -653,7 +654,7 @@ def test_extract_tool_calls_anyof_type_conversion_streaming(qwen3_tokenizer):
-    tool_states = {}
+    tool_states: dict[int, ToolState] = {}
@@ -866,7 +867,7 @@ def test_extract_tool_calls_streaming(
-    tool_states = {}  # Track state per tool index
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +6/-4
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62874 - [Rust Frontend] Pass attributed deltas and the tokenizer to tool parsers

- Link: https://github.com/vllm-project/vllm/pull/62874
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `6968d8313164`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 47 files, +272/-155, 1618 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-3 (7 lines); hunks: -1,6 +1,7; -146,7 +147,7 @@ impl Qwen3CoderToolParser {; `rust/src/parser/benches/qwen3_coder.rs` modified +3/-2 (5 lines); hunks: -9,7 +9,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};; -55,7 +55,8 @@ fn long_tool_call_fixture() -> String {.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-3 (7 lines); hunks: -1,6 +1,7; -146,7 +147,7 @@ impl Qwen3CoderToolParser {
  - `rust/src/parser/benches/qwen3_coder.rs` modified +3/-2 (5 lines); hunks: -9,7 +9,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};; -55,7 +55,8 @@ fn long_tool_call_fixture() -> String {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -1,6 +1,7 @@
+use vllm_tokenizer::{DecodedText, DynTokenizer};
@@ -146,7 +147,7 @@ impl Qwen3CoderToolParser {
-    fn create(tools: &[Tool]) -> Result<Box<dyn ToolParser>>
+    fn create(tools: &[Tool], _tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>>
@@ -157,8 +158,8 @@ impl ToolParser for Qwen3CoderToolParser {
-    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
diff -- rust/src/parser/benches/qwen3_coder.rs
@@ -9,7 +9,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};
-use utils::{feed_external_parser, feed_parser, openai_tools};
+use utils::{feed_external_parser, feed_parser, openai_tools, test_tokenizer};
@@ -55,7 +55,8 @@ fn long_tool_call_fixture() -> String {
-    Qwen3CoderToolParser::create(tools).expect("Qwen Coder parser should initialize")
+    Qwen3CoderToolParser::create(tools, test_tokenizer())
+        .expect("Qwen Coder parser should initialize")
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-3; `rust/src/parser/benches/qwen3_coder.rs` modified +3/-2
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #65375 - [Rust Frontend] Drop incomplete tool-call markup at the end of output like Python

- Link: https://github.com/vllm-project/vllm/pull/65375
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `db92777662b2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 25 files, +167/-114, 618 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-5 (9 lines); hunks: -10,7 +10,7 @@ use winnow::token::{literal, take_until};; -178,10 +178,9 @@ impl ToolParser for Qwen3CoderToolParser {.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-5 (9 lines); hunks: -10,7 +10,7 @@ use winnow::token::{literal, take_until};; -178,10 +178,9 @@ impl ToolParser for Qwen3CoderToolParser {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -10,7 +10,7 @@ use winnow::token::{literal, take_until};
-use super::{Result, ToolCallDelta, ToolParser, ToolParserOutput};
+use super::{Result, ToolCallDelta, ToolParser, ToolParserError, ToolParserOutput};
@@ -178,10 +178,9 @@ impl ToolParser for Qwen3CoderToolParser {
-                return Err(parsing_failed!(
-                    "incomplete {} tool call",
-                    self.config.parser_name
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-5
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- Link: https://github.com/vllm-project/vllm/pull/64528
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_qwen3coder_tool_parser.py`; associated commits `690364833e80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 286 files, +1345/-954, 5976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-3 (8 lines); hunks: -1277,9 +1277,11 @@ def test_streaming_multi_param_single_chunk(qwen3_tool_pa...; symbols: test_streaming_multi_param_single_chunk, touching `test_streaming_multi_param_single_chunk`; `vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21 (60 lines); hunks: -217,18 +217,22 @@ def is_shared_expert_quant_fse_compatible(; -351,17 +355,21 @@ def get_projection_quant_configs(layer_name: str) -> list[...; symbols: is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored, touching `is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored`; `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19 (54 lines); hunks: -54,9 +54,11 @@ def is_supported(; -136,9 +138,11 @@ def is_supported(; symbols: is_supported, can_implement, touching `is_supported, can_implement`; `vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15 (42 lines); hunks: -61,12 +61,16 @@ def _make_top16_bf16_finalize_asm() -> str:; -80,11 +84,15 @@ def _make_top16_bf16_finalize_asm() -> str:; symbols: _make_top16_bf16_finalize_asm, touching `_make_top16_bf16_finalize_asm`.
- Code diff details:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-3 (8 lines); hunks: -1277,9 +1277,11 @@ def test_streaming_multi_param_single_chunk(qwen3_tool_pa...; symbols: test_streaming_multi_param_single_chunk
  - `vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21 (60 lines); hunks: -217,18 +217,22 @@ def is_shared_expert_quant_fse_compatible(; -351,17 +355,21 @@ def get_projection_quant_configs(layer_name: str) -> list[...; symbols: is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored
  - `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19 (54 lines); hunks: -54,9 +54,11 @@ def is_supported(; -136,9 +138,11 @@ def is_supported(; symbols: is_supported, can_implement
  - `vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15 (42 lines); hunks: -61,12 +61,16 @@ def _make_top16_bf16_finalize_asm() -> str:; -80,11 +84,15 @@ def _make_top16_bf16_finalize_asm() -> str:; symbols: _make_top16_bf16_finalize_asm
  - `vllm/model_executor/kernels/mhc/__init__.py` modified +16/-17 (33 lines); hunks: -1,36 +1,35
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_qwen3coder_tool_parser.py
@@ -1277,9 +1277,11 @@ def test_streaming_multi_param_single_chunk(qwen3_tool_parser, qwen3_tokenizer):
-        "<parameter=city>\nDallas\n</parameter>"
-        "\n<parameter=state>\nTX\n</parameter>"
-        "\n<parameter=unit>\nfahrenheit\n</parameter>",
+        (
+            "<parameter=city>\nDallas\n</parameter>"
+            "\n<parameter=state>\nTX\n</parameter>"
diff -- vllm/model_executor/layers/quantization/utils/config_utils.py
@@ -217,18 +217,22 @@ def is_shared_expert_quant_fse_compatible(
-                    f"shared expert (weight, activation) keys {shared_keys} at "
-                    f"{shared_expert_prefix} do not match the routed expert keys "
-                    f"{routed_keys}",
+                    (
+                        f"shared expert (weight, activation) keys {shared_keys} at "
+                        f"{shared_expert_prefix} do not match the routed expert keys "
diff -- vllm/model_executor/kernels/linear/scaled_mm/aiter.py
@@ -54,9 +54,11 @@ def is_supported(
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-3
  - runtime: `vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21; `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19; `vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15; `vllm/model_executor/kernels/mhc/__init__.py` modified +16/-17; `vllm/model_executor/kernels/linear/mixed_precision/exllama.py` modified +19/-11; `vllm/model_executor/kernels/linear/mixed_precision/cpu.py` modified +17/-9
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_qwen3coder_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_qwen3coder.jinja`, `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`, `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`, `tests/tool_parsers/test_qwen3coder_tool_parser.py` and 6 files; associated commits `1bd28e713bb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +78/-100, 268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \; `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm; `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:; `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \.
- Code diff details:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- Key code excerpts:

```diff
diff -- docker/Dockerfile.efa
@@ -1,100 +1,33 @@
-# AWS EFA variant of a vllm-openai image. Adds the EFA userspace stack
-# (libfabric, aws-ofi-nccl, hwloc), the EFA Mooncake wheel (x86_64 only),
-# and DeepEP rebuilt from the amazon-contributing fork for NCCL GIN over EFA.
+# DeepEP for AWS EFA on top of a vllm-openai image: rebuilds DeepEP from the
+# amazon-contributing fork, whose deepep_v2 backend carries EP traffic over EFA
+# through NCCL GIN, and routes NCCL over aws-ofi-nccl. Published as *-efa.
diff -- docker/Dockerfile
@@ -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=
+# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
+ARG EFA_INSTALLER_VERSION=1.51.0
+ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c
@@ -1210,6 +1213,8 @@ RUN mv vllm src/vllm
+ARG EFA_INSTALLER_VERSION
+ARG EFA_INSTALLER_SHA256
diff -- docs/contributing/dockerfile/dockerfile.md
@@ -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional source-built Triton
```

- Extracted files (not manually reviewed):
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- Risk and verification: The selected diff files include tests in `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66528 - [Rust Frontend] Write tool-call arguments in the template's JSON style

- Link: https://github.com/vllm-project/vllm/pull/66528
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `5219c4336d2a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 17 files, +189/-60, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-2 (6 lines).
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-2 (6 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-2
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- Link: https://github.com/vllm-project/vllm/pull/67071
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`; associated commits `3b95523ed904`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 153 files, +199/-462, 2952 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` modified +1/-1 (2 lines); hunks: -183,7 +183,7 @@ guide: |; `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM, touching `LLM`; `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization, touching `CacheConfig, device_memory_utilization`; `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len, touching `_auto_fit_max_model_len`.
- Code diff details:
  - `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` modified +1/-1 (2 lines); hunks: -183,7 +183,7 @@ guide: |
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
  - `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2 (3 lines); hunks: -202,8 +202,7 @@ def _dummy_pooler_run_task(; symbols: _dummy_pooler_run_task, dummy_pooler_run
- Key code excerpts:

```diff
diff -- recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml
@@ -183,7 +183,7 @@ guide: |
-  - **Context-length OOM**: A single H20 node cannot serve the native 262144 context. Reduce `--max-model-len` or raise `--gpu-memory-utilization`.
+  - **Context-length OOM**: A single H20 node cannot serve the native 262144 context. Reduce `--max-model-len`.
diff -- vllm/entrypoints/llm.py
@@ -110,6 +110,10 @@ class LLM(
+            With the extensible KV cache (the default on CUDA and ROCm), leave
+            it unset unless the GPU is shared with other processes or
+            something else needs memory that vLLM does not measure; see the
+            "GPU Memory Utilization" section of the optimization guide.
diff -- vllm/config/cache.py
@@ -224,7 +224,14 @@ class CacheConfig:
-    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`."""
+    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`.
+    With the extensible KV cache (the default on CUDA and ROCm), leave this
+    unset unless something needs memory that vLLM does not measure: other
+    processes sharing the GPU (including ones that allocate after vLLM has
+    started), unified-memory devices whose memory the CPU also uses, weight
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` modified +1/-1
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71578 - [Rust Frontend] Match Qwen3 Coder tool-call wrappers by token identity

- Link: https://github.com/vllm-project/vllm/pull/71578
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `4b1b112cdd65`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +347/-113, 961 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +293/-73 (366 lines); hunks: -1,15 +1,17; -32,8 +34,10 @@ pub(crate) struct QwenCoderConfig {; `rust/src/parser/benches/qwen3_coder.rs` modified +30/-16 (46 lines); hunks: -1,15 +1,17; -54,8 +56,16 @@ fn long_tool_call_fixture() -> String {.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +293/-73 (366 lines); hunks: -1,15 +1,17; -32,8 +34,10 @@ pub(crate) struct QwenCoderConfig {
  - `rust/src/parser/benches/qwen3_coder.rs` modified +30/-16 (46 lines); hunks: -1,15 +1,17; -54,8 +56,16 @@ fn long_tool_call_fixture() -> String {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -1,15 +1,17 @@
-use vllm_tokenizer::{DecodedText, DynTokenizer};
+use vllm_tokenizer::{DecodedText, DynTokenizer, Tokenizer};
-use winnow::stream::Partial;
-use super::utils::{MarkerScanState, parse_buffered_event, safe_text_len_mul, take_until_marker};
+use super::utils::{
+    Attributed, AttributedExt as _, Marker, MarkerScanState, MarkerToken,
diff -- rust/src/parser/benches/qwen3_coder.rs
@@ -1,15 +1,17 @@
+use std::sync::Arc;
+use vllm_tokenizer::test_utils::TestTokenizer;
-use utils::{feed_external_parser, feed_parser, openai_tools, test_tokenizer};
+use utils::{attributed_chunks, feed_attributed_parser, feed_external_parser, openai_tools};
@@ -54,8 +56,16 @@ fn long_tool_call_fixture() -> String {
-fn native_parser(tools: &[Tool]) -> Box<dyn ToolParser> {
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +293/-73; `rust/src/parser/benches/qwen3_coder.rs` modified +30/-16
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #71798 - [Rust Frontend] Force Qwen Coder family tool-call markers as tokens in the output grammar

- Link: https://github.com/vllm-project/vllm/pull/71798
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `2c21c021a1d5`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 16 files, +1168/-702, 2393 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +82/-2 (84 lines); hunks: -6,6 +6,8 @@ use winnow::ascii::multispace0 as ws0;; -13,6 +15,7 @@ use super::utils::{.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +82/-2 (84 lines); hunks: -6,6 +6,8 @@ use winnow::ascii::multispace0 as ws0;; -13,6 +15,7 @@ use super::utils::{
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -6,6 +6,8 @@ use winnow::ascii::multispace0 as ws0;
+use xgrammar_structural_tag::Model;
+use xgrammar_structural_tag::format::Format;
@@ -13,6 +15,7 @@ use super::utils::{
+use crate::output_grammar::{self, OutputGrammarContext};
@@ -28,7 +31,7 @@ const PARAMETER_END: &str = "</parameter>";
-#[derive(Debug, Clone, Copy)]
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +82/-2
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #71659 - [Model] Add Qwen4 MoE

- Link: https://github.com/vllm-project/vllm/pull/71659
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `937ab3837e9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +5437/-836, 9526 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/qwen_coder.rs` modified +24/-0 (24 lines); hunks: -142,6 +142,9 @@ pub struct Qwen3CoderToolParser {; -172,6 +175,10 @@ impl Qwen3CoderToolParser {; `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0 (561 lines); hunks: -0,0 +1,561; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, QSAPrimTSMetadata, touching `_store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache`; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192 (432 lines); hunks: -1,6 +1,6; -38,9 +38,11; symbols: Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear, remap_shards, touching `Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear`; `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +357/-33 (390 lines); hunks: -6,6 +6,7; -85,6 +86,7; symbols: _aiter_gdn_fused_prefill_fn, _aiter_gdn_fused_prefill, _unit_stride, _flydsl_causal_conv1d_prefill, touching `_aiter_gdn_fused_prefill_fn, _aiter_gdn_fused_prefill, _unit_stride`.
- Code diff details:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +24/-0 (24 lines); hunks: -142,6 +142,9 @@ pub struct Qwen3CoderToolParser {; -172,6 +175,10 @@ impl Qwen3CoderToolParser {
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0 (561 lines); hunks: -0,0 +1,561; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, QSAPrimTSMetadata
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192 (432 lines); hunks: -1,6 +1,6; -38,9 +38,11; symbols: Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear, remap_shards
  - `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +357/-33 (390 lines); hunks: -6,6 +6,7; -85,6 +86,7; symbols: _aiter_gdn_fused_prefill_fn, _aiter_gdn_fused_prefill, _unit_stride, _flydsl_causal_conv1d_prefill
  - `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: _expand_qsa_indices_kernel, expand_qsa_block_indices, build_qsa_hisparse_index_group, Qwen4ExpQSAHiSparsePrefillMetadata
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -142,6 +142,9 @@ pub struct Qwen3CoderToolParser {
+    /// The tokenizer marks a tool-call wrapper special, so decoding must keep
+    /// special tokens or the wrapper never reaches the parser.
+    preserve_special_tokens: bool,
@@ -172,6 +175,10 @@ impl Qwen3CoderToolParser {
+            preserve_special_tokens: [config.tool_call_start, config.tool_call_end]
+                .into_iter()
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py
@@ -0,0 +1,561 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""NVFP4 KV cache store and FlashInfer PrimTS attention for Qwen4Exp QSA."""
+from collections import OrderedDict
+from dataclasses import dataclass
+from functools import lru_cache
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -1,6 +1,6 @@
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +24/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192; `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +357/-33; `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` added +303/-0; `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +176/-12; `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +76/-85
- Risk and verification: Runtime changes concentrate in `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72173 - [Rust Frontend] Select parsers through a `ModelRegistry`

- Status/date: merged / 2026-12-07T11:10:20Z

The Rust frontend resolves the model's parser selection through a shared registry instead of duplicating model-to-parser decisions at the call sites. Check explicit overrides, default resolution and the exposed support of each API route. A family listed inside a registry test is not itself a new model implementation.

`use crate::registry::ModelRegistry;` · [Changed source: `rust/src/chat/src/backend/hf.rs`](https://github.com/vllm-project/vllm/blob/515a23cd7596df71dd6549451fc83a01e0dd39f3/rust/src/chat/src/backend/hf.rs) · [Full patch, 6,560 lines, 92 files, +1882/−1357](https://github.com/vllm-project/vllm/pull/72173/files)

### PR #72172 - [Rust Frontend] Drop the smg parser comparison from the `vllm-parser` benches

- Status/date: merged / 2026-12-07T12:49:30Z

The Rust parser microbenchmarks drop the external SMG comparison and retain the local parser/tokenizer harness. This changes what a benchmark table compares, not the production protocol for the referenced model. Run the same harness revision on both sides of any timing comparison.

`use utils::{feed_parser, test_tokenizer};` · [Changed source: `rust/src/parser/benches/deepseek_v3.rs`](https://github.com/vllm-project/vllm/blob/ce248ab7797df100d6208b0f72c4b8649c63b63b/rust/src/parser/benches/deepseek_v3.rs) · [Full patch, 1,116 lines, 12 files, +9/−665](https://github.com/vllm-project/vllm/pull/72172/files)

### PR #74873 - [Rust Frontend] Carry `DecodedText` through the tool and unified parsers

- Link: https://github.com/vllm-project/vllm/pull/74873
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `6fb37ae06061`
- Generated inventory (not a manual audit): GitHub files API, 59 files, +652/-418, 3194 patch lines available.

- `rust/src/parser/src/tool/qwen_coder.rs` modified +6/-6 (12 lines); hunks: -191,7 +191,7 @@ impl Qwen3CoderToolParser {; -217,10 +217,10 @@ impl Qwen3CoderToolParser {
- `rust/src/tokenizer/src/incremental/attribution.rs` modified +71/-9 (80 lines); hunks: -21,6 +21,16 @@ impl TokenAnchor {; -68,7 +78,10 @@ impl DecodedText {
- `rust/src/tokenizer/src/incremental/attribution/tests.rs` modified +37/-1 (38 lines); hunks: -286,6 +286,42 @@ fn decoded_text_drain_prefix_preserves_order_across_anchor_...; -312,7 +348,7 @@ fn decoded_text_drain_prefix_then_append_reconstructs_origin...
- `rust/src/parser/src/reasoning/delimited.rs` modified +2/-2 (4 lines); hunks: -283,7 +283,7 @@ impl DelimitedReasoningParser {; -322,7 +322,7 @@ impl DelimitedReasoningParser {
- `rust/src/parser/src/reasoning/minimax_m3.rs` modified +2/-2 (4 lines); hunks: -56,7 +56,7 @@ impl MiniMaxM3ReasoningParser {; -104,7 +104,7 @@ impl ReasoningParser for MiniMaxM3ReasoningParser {
- `rust/src/parser/src/reasoning/mod.rs` modified +2/-2 (4 lines); hunks: -95,7 +95,7 @@ impl ReasoningDelta {; -109,7 +109,7 @@ impl ReasoningDelta {
- `rust/src/tokenizer/src/incremental/tests.rs` modified +1/-1 (2 lines); hunks: -169,7 +169,7 @@ fn flush_without_push_token_does_not_leak_prompt() {

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -191,7 +191,7 @@ impl Qwen3CoderToolParser {
-                output.push_text(&self.buffer.text[..consumed_len]);
+                output.push_text_prefix(&self.buffer, consumed_len);
@@ -217,10 +217,10 @@ impl Qwen3CoderToolParser {
-    fn reset(&mut self) -> String {
+    fn reset(&mut self) -> DecodedText {
-        std::mem::take(&mut self.buffer).text
diff -- rust/src/tokenizer/src/incremental/attribution.rs
@@ -21,6 +21,16 @@ impl TokenAnchor {
+    /// Whether the token belongs to the prefix `[0, len)`: a visible token
+    /// whose first byte lies inside it, or a zero-width token at or before
+    /// `len`.
+    fn is_before(self, len: u32) -> bool {
+        match self {
+            Self::Visible { byte_offset } => byte_offset < len,
diff -- rust/src/tokenizer/src/incremental/attribution/tests.rs
@@ -286,6 +286,42 @@ fn decoded_text_drain_prefix_preserves_order_across_anchor_kinds() {
```

### PR #76245 - [Rust Frontend] Label Responses messages with `phase` and round-trip it

- Link: https://github.com/vllm-project/vllm/pull/76245
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/qwen_coder.rs`; associated commits `dcb577143245`
- Generated inventory (not a manual audit): GitHub files API, 66 files, +1158/-291, 3582 patch lines available.

- `rust/src/parser/src/tool/qwen_coder.rs` modified +1/-0 (1 lines); hunks: -523,6 +523,7 @@ mod tests {
- `rust/src/parser/src/reasoning/tests.rs` modified +1/-0 (1 lines); hunks: -766,6 +766,7 @@ fn grammar_excludes_opener_tokens_from_reasoning() {

```diff
diff -- rust/src/parser/src/tool/qwen_coder.rs
@@ -523,6 +523,7 @@ mod tests {
+            commentary: None,
diff -- rust/src/parser/src/reasoning/tests.rs
@@ -766,6 +766,7 @@ fn grammar_excludes_opener_tokens_from_reasoning() {
+        commentary: None,
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
