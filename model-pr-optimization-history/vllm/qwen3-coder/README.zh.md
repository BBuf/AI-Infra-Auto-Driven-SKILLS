# vLLM Qwen3 Coder 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `examples/tool_chat_template_qwen3coder.jinja` | [#23099](https://github.com/vllm-project/vllm/pull/23099) |
| `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `rust/src/parser/benches/qwen3_coder.rs` | [#46583](https://github.com/vllm-project/vllm/pull/46583), [#48472](https://github.com/vllm-project/vllm/pull/48472), [#62874](https://github.com/vllm-project/vllm/pull/62874), [#71578](https://github.com/vllm-project/vllm/pull/71578), [#72172](https://github.com/vllm-project/vllm/pull/72172), [#72173](https://github.com/vllm-project/vllm/pull/72173) |
| `rust/src/parser/src/tool/qwen_coder.rs` | [#46512](https://github.com/vllm-project/vllm/pull/46512), [#46583](https://github.com/vllm-project/vllm/pull/46583), [#46584](https://github.com/vllm-project/vllm/pull/46584), [#47741](https://github.com/vllm-project/vllm/pull/47741), [#48472](https://github.com/vllm-project/vllm/pull/48472), [#49161](https://github.com/vllm-project/vllm/pull/49161), [#55417](https://github.com/vllm-project/vllm/pull/55417), [#57933](https://github.com/vllm-project/vllm/pull/57933), [#59408](https://github.com/vllm-project/vllm/pull/59408), [#62874](https://github.com/vllm-project/vllm/pull/62874), [#65375](https://github.com/vllm-project/vllm/pull/65375), [#66528](https://github.com/vllm-project/vllm/pull/66528), ... (18 total) |
| `tests/tool_parsers/test_qwen3coder_tool_parser.py` | [#30693](https://github.com/vllm-project/vllm/pull/30693), [#32240](https://github.com/vllm-project/vllm/pull/32240), [#37831](https://github.com/vllm-project/vllm/pull/37831), [#38172](https://github.com/vllm-project/vllm/pull/38172), [#38189](https://github.com/vllm-project/vllm/pull/38189), [#38751](https://github.com/vllm-project/vllm/pull/38751), [#38848](https://github.com/vllm-project/vllm/pull/38848), [#38973](https://github.com/vllm-project/vllm/pull/38973), [#40894](https://github.com/vllm-project/vllm/pull/40894), [#43243](https://github.com/vllm-project/vllm/pull/43243), [#45003](https://github.com/vllm-project/vllm/pull/45003), [#45413](https://github.com/vllm-project/vllm/pull/45413), ... (20 total) |
| `vllm/model_executor/models/qwen3_moe.py` | 未匹配到收录的 PR |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 42
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 43
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #23099 - [Bugfix]: Qwen3 Coder Tool Parser

- 链接: https://github.com/vllm-project/vllm/pull/23099
- 状态/时间: merged / 2025-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/tool_chat_template_qwen3coder.jinja`；关联提交 `786835807b49`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+576/-248，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/tool_chat_template_qwen3coder.jinja` added +117/-0 (117 lines)；`vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py` modified +286/-243 (529 lines)。
- 代码 diff 细节:
  - `examples/tool_chat_template_qwen3coder.jinja` added +117/-0 (117 lines)
  - `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py` modified +286/-243 (529 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `examples/tool_chat_template_qwen3coder.jinja` added +117/-0
  - runtime: `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py` modified +286/-243
- 验证与风险: runtime 路径改动集中在 `vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30693 - [Refactor] [3/N] Move tool parser tests and run on CPU

- 链接: https://github.com/vllm-project/vllm/pull/30693
- 状态/时间: merged / 2025-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `ed586e7724fd`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 16 个文件，+14/-53，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` renamed +0/-2 (2 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` renamed +0/-2 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` renamed +0/-2
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #32240 - [Refactor] [6/N] to simplify the vLLM openai chat_completion serving architecture

- 链接: https://github.com/vllm-project/vllm/pull/32240
- 状态/时间: merged / 2026-01-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `fefce49807a5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 128 个文件，+1310/-1097，可读 patch 3603 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +3/-1 (4 lines); hunks: -6,9 +6,11；`vllm/entrypoints/openai/engine/protocol.py` renamed +89/-847 (936 lines); hunks: -11,10 +11,6; -234,20 +230,6 @@ class FunctionDefinition(OpenAIBaseModel):; symbols: FunctionDefinition, ChatCompletionToolsParam, ChatCompletionNamedFunction, ChatCompletionNamedToolChoiceParam，涉及 `FunctionDefinition, ChatCompletionToolsParam, ChatCompletionNamedFunction`；`vllm/entrypoints/openai/chat_completion/protocol.py` added +654/-0 (654 lines); hunks: -0,0 +1,654; symbols: ChatMessage, handle_deprecated_reasoning_content, ChatCompletionLogProb, ChatCompletionLogProbsContent，涉及 `ChatMessage, handle_deprecated_reasoning_content, ChatCompletionLogProb`；`vllm/entrypoints/serve/tokenize/protocol.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TokenizeCompletionRequest, TokenizeChatRequest, check_generation_prompt, TokenizeResponse，涉及 `TokenizeCompletionRequest, TokenizeChatRequest, check_generation_prompt`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +3/-1 (4 lines); hunks: -6,9 +6,11
  - `vllm/entrypoints/openai/engine/protocol.py` renamed +89/-847 (936 lines); hunks: -11,10 +11,6; -234,20 +230,6 @@ class FunctionDefinition(OpenAIBaseModel):; symbols: FunctionDefinition, ChatCompletionToolsParam, ChatCompletionNamedFunction, ChatCompletionNamedToolChoiceParam
  - `vllm/entrypoints/openai/chat_completion/protocol.py` added +654/-0 (654 lines); hunks: -0,0 +1,654; symbols: ChatMessage, handle_deprecated_reasoning_content, ChatCompletionLogProb, ChatCompletionLogProbsContent
  - `vllm/entrypoints/serve/tokenize/protocol.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TokenizeCompletionRequest, TokenizeChatRequest, check_generation_prompt, TokenizeResponse
  - `vllm/entrypoints/openai/chat_completion/api_router.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: chat, create_chat_completion, attach_router
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +3/-1
  - runtime: `vllm/entrypoints/openai/engine/protocol.py` renamed +89/-847; `vllm/entrypoints/openai/chat_completion/protocol.py` added +654/-0; `vllm/entrypoints/serve/tokenize/protocol.py` added +139/-0; `vllm/entrypoints/openai/chat_completion/api_router.py` added +77/-0; `vllm/entrypoints/openai/api_server.py` modified +11/-48; `vllm/entrypoints/openai/chat_completion/serving.py` renamed +16/-14
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38189 - [Tool Parser][2/3] Use self.tools instead of request.tools in tool parsers

- 链接: https://github.com/vllm-project/vllm/pull/38189
- 状态/时间: merged / 2026-03-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `d53cb9cb8e9e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 16 个文件，+113/-105，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +10/-12 (22 lines)；`vllm/tool_parsers/abstract_tool_parser.py` modified +10/-1 (11 lines)；`vllm/tool_parsers/deepseekv32_tool_parser.py` modified +3/-6 (9 lines)；`vllm/tool_parsers/qwen3coder_tool_parser.py` modified +3/-5 (8 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +10/-12 (22 lines)
  - `vllm/tool_parsers/abstract_tool_parser.py` modified +10/-1 (11 lines)
  - `vllm/tool_parsers/deepseekv32_tool_parser.py` modified +3/-6 (9 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +3/-5 (8 lines)
  - `vllm/tool_parsers/minimax_m2_tool_parser.py` modified +2/-4 (6 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +10/-12
  - runtime: `vllm/tool_parsers/abstract_tool_parser.py` modified +10/-1; `vllm/tool_parsers/deepseekv32_tool_parser.py` modified +3/-6; `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +3/-5; `vllm/tool_parsers/minimax_m2_tool_parser.py` modified +2/-4; `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +2/-4; `vllm/tool_parsers/step3_tool_parser.py` modified +2/-4
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38172 - [Misc] Add 20 regression tests for 11 tool parser bug fixes

- 链接: https://github.com/vllm-project/vllm/pull/38172
- 状态/时间: merged / 2026-04-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `cb0b4432746f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 7 个文件，+700/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +154/-0 (154 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +154/-0 (154 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +154/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37831 - [Bugfix] Fix Qwen3CoderToolParser anyOf/oneOf type resolution for nullable params

- 链接: https://github.com/vllm-project/vllm/pull/37831
- 状态/时间: merged / 2026-04-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `582340f27366`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+254/-14，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +202/-0 (202 lines)；`vllm/tool_parsers/qwen3coder_tool_parser.py` modified +52/-14 (66 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +202/-0 (202 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +52/-14 (66 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +202/-0
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +52/-14
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38751 - Revert "[Bugfix] Fix Qwen3CoderToolParser anyOf/oneOf type resolution for nullable params (#37831)"

- 链接: https://github.com/vllm-project/vllm/pull/38751
- 状态/时间: merged / 2026-04-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `1785dc55014c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+14/-254，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +0/-202 (202 lines)；`vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-52 (66 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +0/-202 (202 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-52 (66 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +0/-202
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-52
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38848 - [Bugfix] Fix Qwen3 tool parser for Responses API tools

- 链接: https://github.com/vllm-project/vllm/pull/38848
- 状态/时间: merged / 2026-04-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `9ea7d670d85b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+99/-113，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +73/-55 (128 lines)；`vllm/tool_parsers/qwen3coder_tool_parser.py` modified +6/-31 (37 lines)；`vllm/tool_parsers/qwen3xml_tool_parser.py` modified +6/-27 (33 lines)；`vllm/tool_parsers/utils.py` modified +14/-0 (14 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +73/-55 (128 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +6/-31 (37 lines)
  - `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +6/-27 (33 lines)
  - `vllm/tool_parsers/utils.py` modified +14/-0 (14 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +73/-55
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +6/-31; `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +6/-27; `vllm/tool_parsers/utils.py` modified +14/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40894 - feat: update xgrammar==0.2.0 to use structural tags for strict tool calling + reasoning for more models

- 链接: https://github.com/vllm-project/vllm/pull/40894
- 状态/时间: merged / 2026-05-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `844df5426940`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 10 个文件，+613/-6，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +109/-0 (109 lines)；`vllm/tool_parsers/structural_tag_registry.py` added +330/-0 (330 lines)；`vllm/tool_parsers/abstract_tool_parser.py` modified +36/-4 (40 lines)；`vllm/entrypoints/openai/api_server.py` modified +15/-0 (15 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +109/-0 (109 lines)
  - `vllm/tool_parsers/structural_tag_registry.py` added +330/-0 (330 lines)
  - `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-4 (40 lines)
  - `vllm/entrypoints/openai/api_server.py` modified +15/-0 (15 lines)
  - `vllm/tool_parsers/deepseekv4_tool_parser.py` modified +15/-0 (15 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +109/-0
  - runtime: `vllm/tool_parsers/structural_tag_registry.py` added +330/-0; `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-4; `vllm/entrypoints/openai/api_server.py` modified +15/-0; `vllm/tool_parsers/deepseekv4_tool_parser.py` modified +15/-0; `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +14/-0; `vllm/envs.py` modified +7/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38973 - [ToolParser][Bugfix] Re-land: Fix anyOf/oneOf/$ref type resolution in Qwen3CoderToolParser (#37831)

- 链接: https://github.com/vllm-project/vllm/pull/38973
- 状态/时间: merged / 2026-05-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `d97ba29fdcf2`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+193/-108，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +184/-0 (184 lines)；`vllm/tool_parsers/qwen3coder_tool_parser.py` modified +9/-108 (117 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +184/-0 (184 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +9/-108 (117 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +184/-0
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +9/-108
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43243 - fix: parse Qwen3 XML JSON arguments first

- 链接: https://github.com/vllm-project/vllm/pull/43243
- 状态/时间: merged / 2026-05-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `05ac82962982`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+66/-2，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +62/-1 (63 lines)；`vllm/tool_parsers/qwen3xml_tool_parser.py` modified +4/-1 (5 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +62/-1 (63 lines)
  - `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +4/-1 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +62/-1
  - runtime: `vllm/tool_parsers/qwen3xml_tool_parser.py` modified +4/-1
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45003 - [Frontend] Support strict mode for tool calling

- 链接: https://github.com/vllm-project/vllm/pull/45003
- 状态/时间: merged / 2026-06-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `2043258decb0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 29 个文件，+672/-1936，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +13/-190 (203 lines)；`vllm/tool_parsers/qwen3xml_tool_parser.py` deleted +0/-1300 (1300 lines)；`vllm/tool_parsers/structural_tag_registry.py` modified +174/-240 (414 lines)；`vllm/tool_parsers/abstract_tool_parser.py` modified +36/-28 (64 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +13/-190 (203 lines)
  - `vllm/tool_parsers/qwen3xml_tool_parser.py` deleted +0/-1300 (1300 lines)
  - `vllm/tool_parsers/structural_tag_registry.py` modified +174/-240 (414 lines)
  - `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-28 (64 lines)
  - `vllm/entrypoints/serve/render/serving.py` modified +24/-28 (52 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +13/-190
  - runtime: `vllm/tool_parsers/qwen3xml_tool_parser.py` deleted +0/-1300; `vllm/tool_parsers/structural_tag_registry.py` modified +174/-240; `vllm/tool_parsers/abstract_tool_parser.py` modified +36/-28; `vllm/entrypoints/serve/render/serving.py` modified +24/-28; `vllm/tool_parsers/deepseekv4_tool_parser.py` modified +1/-15; `vllm/tool_parsers/qwen3coder_tool_parser.py` modified +1/-14
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45413 - [Frontend] Add Streaming Parser Engine and new Qwen3 Parser

- 链接: https://github.com/vllm-project/vllm/pull/45413
- 状态/时间: merged / 2026-06-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `c4a3f9d13709`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 33 个文件，+8492/-902，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +115/-43 (158 lines)；`vllm/tool_parsers/qwen3coder_tool_parser.py` deleted +0/-586 (586 lines)；`vllm/reasoning/qwen3_reasoning_parser.py` deleted +0/-231 (231 lines)；`vllm/reasoning/abs_reasoning_parsers.py` modified +15/-2 (17 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +115/-43 (158 lines)
  - `vllm/tool_parsers/qwen3coder_tool_parser.py` deleted +0/-586 (586 lines)
  - `vllm/reasoning/qwen3_reasoning_parser.py` deleted +0/-231 (231 lines)
  - `vllm/reasoning/abs_reasoning_parsers.py` modified +15/-2 (17 lines)
  - `vllm/reasoning/__init__.py` modified +6/-6 (12 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +115/-43
  - runtime: `vllm/tool_parsers/qwen3coder_tool_parser.py` deleted +0/-586; `vllm/reasoning/qwen3_reasoning_parser.py` deleted +0/-231; `vllm/reasoning/abs_reasoning_parsers.py` modified +15/-2; `vllm/reasoning/__init__.py` modified +6/-6; `vllm/tool_parsers/__init__.py` modified +6/-6; `vllm/tool_parsers/qwen3_engine_tool_parser.py` added +8/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45600 - [Frontend] Skip structural tags for auto tool_choice without strict mode

- 链接: https://github.com/vllm-project/vllm/pull/45600
- 状态/时间: merged / 2026-06-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `cd9078fe5911`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 8 个文件，+111/-24，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +22/-2 (24 lines)；`vllm/tool_parsers/structural_tag_registry.py` modified +14/-0 (14 lines)；`vllm/entrypoints/openai/engine/protocol.py` modified +3/-0 (3 lines)；`vllm/entrypoints/anthropic/protocol.py` modified +1/-0 (1 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +22/-2 (24 lines)
  - `vllm/tool_parsers/structural_tag_registry.py` modified +14/-0 (14 lines)
  - `vllm/entrypoints/openai/engine/protocol.py` modified +3/-0 (3 lines)
  - `vllm/entrypoints/anthropic/protocol.py` modified +1/-0 (1 lines)
  - `vllm/entrypoints/anthropic/serving.py` modified +1/-0 (1 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +22/-2
  - runtime: `vllm/tool_parsers/structural_tag_registry.py` modified +14/-0; `vllm/entrypoints/openai/engine/protocol.py` modified +3/-0; `vllm/entrypoints/anthropic/protocol.py` modified +1/-0; `vllm/entrypoints/anthropic/serving.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45708 - [Tests] Add Qwen3 streaming parser delta boundary cases

- 链接: https://github.com/vllm-project/vllm/pull/45708
- 状态/时间: merged / 2026-06-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `a0df04e4775e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+67/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +67/-0 (67 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +67/-0 (67 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +67/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46583 - [Rust Frontend] Introduce unified parser interface & combined parser

- 链接: https://github.com/vllm-project/vllm/pull/46583
- 状态/时间: merged / 2026-06-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `76c3c4ff63d6`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 74 个文件，+1204/-1745，可读 patch 3662 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` renamed +3/-3 (6 lines); hunks: -7,7 +7,7 @@ use winnow::token::{literal, take_until};; -241,8 +241,8 @@ mod tests {；`rust/src/parser/benches/qwen3_coder.rs` renamed +2/-2 (4 lines); hunks: -2,8 +2,8 @@ use std::time::Duration;；`rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509 (509 lines); hunks: -1,509 +0,0；`rust/src/reasoning-parser/Cargo.toml` deleted +0/-12 (12 lines); hunks: -1,12 +0,0。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` renamed +3/-3 (6 lines); hunks: -7,7 +7,7 @@ use winnow::token::{literal, take_until};; -241,8 +241,8 @@ mod tests {
  - `rust/src/parser/benches/qwen3_coder.rs` renamed +2/-2 (4 lines); hunks: -2,8 +2,8 @@ use std::time::Duration;
  - `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509 (509 lines); hunks: -1,509 +0,0
  - `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12 (12 lines); hunks: -1,12 +0,0
  - `rust/src/chat/src/parser/reasoning/mod.rs` modified +2/-2 (4 lines); hunks: -2,7 +2,7; -34,7 +34,7 @@ pub mod names {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` renamed +3/-3; `rust/src/parser/benches/qwen3_coder.rs` renamed +2/-2
  - runtime: `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509; `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12; `rust/src/chat/src/parser/reasoning/mod.rs` modified +2/-2; `rust/src/parser/src/reasoning/gemma4.rs` renamed +1/-1; `rust/src/parser/src/reasoning/seed_oss.rs` renamed +1/-1; `rust/src/parser/src/reasoning/step3p5.rs` renamed +1/-1
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/output/default/reasoning.rs`, `rust/src/reasoning-parser/Cargo.toml`, `rust/src/chat/src/parser/reasoning/mod.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46584 - [Rust Frontend] Make `ToolParserOutput` a seq of `ToolParserEvent` to preserve order

- 链接: https://github.com/vllm-project/vllm/pull/46584
- 状态/时间: merged / 2026-06-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `4d3b4b9b01ef`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 32 个文件，+1153/-818，可读 patch 4000 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +65/-65 (130 lines); hunks: -74,7 +74,7 @@ impl Qwen3CoderToolParser {; -87,7 +87,7 @@ impl Qwen3CoderToolParser {；`vllm/tool_parsers/rust_tool_parser.py` modified +1/-1 (2 lines); hunks: -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, d...; symbols: _parse_complete, extract_tool_calls，涉及 `_parse_complete, extract_tool_calls`。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +65/-65 (130 lines); hunks: -74,7 +74,7 @@ impl Qwen3CoderToolParser {; -87,7 +87,7 @@ impl Qwen3CoderToolParser {
  - `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1 (2 lines); hunks: -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, d...; symbols: _parse_complete, extract_tool_calls
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +65/-65
  - runtime: `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/tool_parsers/rust_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46512 - [Rust Frontend] Add error context in tool parser failures

- 链接: https://github.com/vllm-project/vllm/pull/46512
- 状态/时间: merged / 2026-07-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `aeb35b90f0b6`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 12 个文件，+57/-19，可读 patch 190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-2 (5 lines); hunks: -685,7 +685,8 @@ mod tests {; -697,7 +698,7 @@ mod tests {。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-2 (5 lines); hunks: -685,7 +685,8 @@ mod tests {; -697,7 +698,7 @@ mod tests {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-2
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #48472 - [CI] Add SPDX license header to Rust/Protobuf sources

- 链接: https://github.com/vllm-project/vllm/pull/48472
- 状态/时间: merged / 2026-07-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `487dfb34185e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 253 个文件，+813/-30，可读 patch 1921 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/benches/qwen3_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6；`rust/src/parser/src/tool/qwen_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6；`rust/src/chat/src/multimodal.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6；`rust/src/chat/src/multimodal/expand.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6。
- 代码 diff 细节:
  - `rust/src/parser/benches/qwen3_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal/expand.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal/image.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/benches/qwen3_coder.rs` modified +3/-0; `rust/src/parser/src/tool/qwen_coder.rs` modified +3/-0
  - runtime: `rust/src/chat/src/multimodal.rs` modified +3/-0; `rust/src/chat/src/multimodal/expand.rs` modified +3/-0; `rust/src/chat/src/multimodal/image.rs` modified +3/-0; `rust/src/chat/src/multimodal/tensor.rs` modified +3/-0; `rust/src/chat/src/multimodal/video.rs` modified +3/-0; `rust/src/chat/src/parser/reasoning/mod.rs` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/multimodal.rs`, `rust/src/chat/src/multimodal/expand.rs`, `rust/src/chat/src/multimodal/image.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47741 - [Rust Frontend] Add Seed-OSS tool parser

- 链接: https://github.com/vllm-project/vllm/pull/47741
- 状态/时间: merged / 2026-07-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `ea1d65fe6df2`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 7 个文件，+332/-18，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +64/-13 (77 lines)。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +64/-13 (77 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +64/-13
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #48846 - [Bugfix][Tool Parser] Preserve whitespace in parameter values (MiniMax M2, Qwen3, MiniCPM5 XML)

- 链接: https://github.com/vllm-project/vllm/pull/48846
- 状态/时间: merged / 2026-07-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `11d291511a35`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+164/-9，可读 patch 249 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +55/-0 (55 lines); hunks: -1482,3 +1482,58 @@ class TestParser(DelegatingParser):; symbols: TestParser, foo, TestParameterWhitespace, test_whitespace_preserved，涉及 `TestParser, foo, TestParameterWhitespace`；`vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3 (8 lines); hunks: -360,7 +360,7 @@ def _parse_function_block(; -392,7 +392,8 @@ def _parse_function_block(; symbols: _parse_function_block, _parse_partial_params，涉及 `_parse_function_block, _parse_partial_params`；`vllm/parser/qwen3.py` modified +11/-2 (13 lines); hunks: -56,13 +56,22; -71,7 +80,7 @@ def _qwen3_arg_converter(raw_args: str, partial: bool) -> str:; symbols: _trim_wrapping_newlines, _qwen3_arg_converter，涉及 `_trim_wrapping_newlines, _qwen3_arg_converter`；`vllm/parser/minimax_m2.py` modified +5/-2 (7 lines); hunks: -69,7 +69,9 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; -82,7 +84,8 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; symbols: _minimax_m2_arg_converter，涉及 `_minimax_m2_arg_converter`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +55/-0 (55 lines); hunks: -1482,3 +1482,58 @@ class TestParser(DelegatingParser):; symbols: TestParser, foo, TestParameterWhitespace, test_whitespace_preserved
  - `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3 (8 lines); hunks: -360,7 +360,7 @@ def _parse_function_block(; -392,7 +392,8 @@ def _parse_function_block(; symbols: _parse_function_block, _parse_partial_params
  - `vllm/parser/qwen3.py` modified +11/-2 (13 lines); hunks: -56,13 +56,22; -71,7 +80,7 @@ def _qwen3_arg_converter(raw_args: str, partial: bool) -> str:; symbols: _trim_wrapping_newlines, _qwen3_arg_converter
  - `vllm/parser/minimax_m2.py` modified +5/-2 (7 lines); hunks: -69,7 +69,9 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; -82,7 +84,8 @@ def _minimax_m2_arg_converter(raw_args: str, partial: bool) ->...; symbols: _minimax_m2_arg_converter
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +55/-0
  - runtime: `vllm/tool_parsers/minicpm5xml_tool_parser.py` modified +5/-3; `vllm/parser/qwen3.py` modified +11/-2; `vllm/parser/minimax_m2.py` modified +5/-2
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49161 - [Rust Frontend] Bump `xgrammar-structural-tag` and enable local extension

- 链接: https://github.com/vllm-project/vllm/pull/49161
- 状态/时间: merged / 2026-07-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `e2d7adeb642b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 20 个文件，+84/-85，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +7/-10 (17 lines)。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +7/-10 (17 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +7/-10
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #54492 - [Frontend] Move engine/protocol.py out openai folder

- 链接: https://github.com/vllm-project/vllm/pull/54492
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `eeb549a74dbf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 194 个文件，+550/-585，可读 patch 3199 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-5 (10 lines); hunks: -9,18 +9,18；`vllm/entrypoints/serve/engine/protocol.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo，涉及 `OpenAIBaseModel, field, __log_extra_fields__`；`vllm/entrypoints/generate/base/protocol.py` renamed +3/-110 (113 lines); hunks: -4,26 +4,23; -33,102 +30,6; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo，涉及 `OpenAIBaseModel, field, __log_extra_fields__`；`vllm/entrypoints/generate/base/serving.py` modified +8/-10 (18 lines); hunks: -5,27 +5,28; -38,9 +39,6。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-5 (10 lines); hunks: -9,18 +9,18
  - `vllm/entrypoints/serve/engine/protocol.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo
  - `vllm/entrypoints/generate/base/protocol.py` renamed +3/-110 (113 lines); hunks: -4,26 +4,23; -33,102 +30,6; symbols: OpenAIBaseModel, field, __log_extra_fields__, ErrorInfo
  - `vllm/entrypoints/generate/base/serving.py` modified +8/-10 (18 lines); hunks: -5,27 +5,28; -38,9 +39,6
  - `vllm/entrypoints/openai/chat_completion/serving.py` modified +10/-8 (18 lines); hunks: -16,9 +16,15; -36,23 +42,19
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-5
  - runtime: `vllm/entrypoints/serve/engine/protocol.py` added +115/-0; `vllm/entrypoints/generate/base/protocol.py` renamed +3/-110; `vllm/entrypoints/generate/base/serving.py` modified +8/-10; `vllm/entrypoints/openai/chat_completion/serving.py` modified +10/-8; `vllm/entrypoints/anthropic/serving.py` modified +6/-7; `vllm/entrypoints/cohere/serving.py` modified +6/-7
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55417 - [Rust Frontend] Correctly parse whitespace framing in model output

- 链接: https://github.com/vllm-project/vllm/pull/55417
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `fc6b6e1feb26`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 36 个文件，+781/-316，可读 patch 1881 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +29/-21 (50 lines); hunks: -8,7 +8,7 @@ use winnow::stream::Partial;; -31,6 +31,8 @@ pub(crate) struct QwenCoderConfig {；`rust/src/parser/src/reasoning/delimited.rs` modified +174/-99 (273 lines); hunks: -4,6 +4,90; -18,54 +102,45 @@ use super::{ReasoningDelta, ReasoningError, Result};；`rust/src/parser/src/reasoning/tests.rs` modified +190/-10 (200 lines); hunks: -8,8 +8,9 @@ use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, Tok...; -57,7 +58,9 @@ pub(crate) fn content_str(delta: &ReasoningDelta) -> Option {；`rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94 (109 lines); hunks: -3,89 +3,27; -97,32 +35,15 @@ impl ReasoningParser for Step3p5ReasoningParser {。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +29/-21 (50 lines); hunks: -8,7 +8,7 @@ use winnow::stream::Partial;; -31,6 +31,8 @@ pub(crate) struct QwenCoderConfig {
  - `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99 (273 lines); hunks: -4,6 +4,90; -18,54 +102,45 @@ use super::{ReasoningDelta, ReasoningError, Result};
  - `rust/src/parser/src/reasoning/tests.rs` modified +190/-10 (200 lines); hunks: -8,8 +8,9 @@ use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, Tok...; -57,7 +58,9 @@ pub(crate) fn content_str(delta: &ReasoningDelta) -> Option {
  - `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94 (109 lines); hunks: -3,89 +3,27; -97,32 +35,15 @@ impl ReasoningParser for Step3p5ReasoningParser {
  - `rust/src/parser/src/reasoning/glm45.rs` added +48/-0 (48 lines); hunks: -0,0 +1,48
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +29/-21
  - runtime: `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99; `rust/src/parser/src/reasoning/tests.rs` modified +190/-10; `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94; `rust/src/parser/src/reasoning/glm45.rs` added +48/-0; `rust/src/parser/src/reasoning/deepseek_v3.rs` added +45/-0; `rust/src/parser/src/reasoning/mod.rs` modified +21/-14
- 验证与风险: runtime 路径改动集中在 `rust/src/parser/src/reasoning/delimited.rs`, `rust/src/parser/src/reasoning/tests.rs`, `rust/src/parser/src/reasoning/step3p5.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- 链接: https://github.com/vllm-project/vllm/pull/52136
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `8c1557a79c53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2002 个文件，+15050/-14295，可读 patch 84301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +7/-7 (14 lines); hunks: -423,7 +423,7 @@ def test_extract_tool_calls(; -444,7 +444,7 @@ def test_extract_tool_calls_fallback_no_tags(; symbols: test_extract_tool_calls, test_extract_tool_calls_fallback_no_tags, test_extract_tool_calls_type_conversion, test_extract_tool_calls_streaming，涉及 `test_extract_tool_calls, test_extract_tool_calls_fallback_no_tags, test_extract_tool_calls_type_conversion`；`vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py` modified +201/-99 (300 lines); hunks: -23,18 +23,20; -57,8 +59,7 @@ def chunk_kda_fwd_kernel_inter_solve_fused(; symbols: chunk_kda_fwd_kernel_inter_solve_fused，涉及 `chunk_kda_fwd_kernel_inter_solve_fused`；`vllm/model_executor/layers/fused_moe/modular_kernel.py` modified +116/-157 (273 lines); hunks: -84,9 +84,7; -97,9 +95,7 @@ class FusedMoEActivationFormat(Enum):; symbols: FusedMoEActivationFormat, ExpertTokensMetadata, make_from_list, TopKWeightAndReduce，涉及 `FusedMoEActivationFormat, ExpertTokensMetadata, make_from_list`；`vllm/model_executor/models/deepencoder.py` modified +62/-60 (122 lines); hunks: -248,23 +248,23 @@ def __init__(; -363,7 +363,8 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: __init__, forward, Block，涉及 `__init__, forward, Block`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +7/-7 (14 lines); hunks: -423,7 +423,7 @@ def test_extract_tool_calls(; -444,7 +444,7 @@ def test_extract_tool_calls_fallback_no_tags(; symbols: test_extract_tool_calls, test_extract_tool_calls_fallback_no_tags, test_extract_tool_calls_type_conversion, test_extract_tool_calls_streaming
  - `vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py` modified +201/-99 (300 lines); hunks: -23,18 +23,20; -57,8 +59,7 @@ def chunk_kda_fwd_kernel_inter_solve_fused(; symbols: chunk_kda_fwd_kernel_inter_solve_fused
  - `vllm/model_executor/layers/fused_moe/modular_kernel.py` modified +116/-157 (273 lines); hunks: -84,9 +84,7; -97,9 +95,7 @@ class FusedMoEActivationFormat(Enum):; symbols: FusedMoEActivationFormat, ExpertTokensMetadata, make_from_list, TopKWeightAndReduce
  - `vllm/model_executor/models/deepencoder.py` modified +62/-60 (122 lines); hunks: -248,23 +248,23 @@ def __init__(; -363,7 +363,8 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: __init__, forward, Block
  - `vllm/model_executor/models/interfaces.py` modified +51/-56 (107 lines); hunks: -112,8 +112,7 @@ def process_delta(self, text_delta: str, finished: bool) ->...; -225,20 +224,18 @@ class SupportsMultiModal(SupportsMultiModalEmbeddings, Pro...; symbols: process_delta, _require_is_multimodal, SupportsMultiModal, get_placeholder_str
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +7/-7
  - runtime: `vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py` modified +201/-99; `vllm/model_executor/layers/fused_moe/modular_kernel.py` modified +116/-157; `vllm/model_executor/models/deepencoder.py` modified +62/-60; `vllm/model_executor/models/interfaces.py` modified +51/-56; `vllm/model_executor/layers/fused_moe/config.py` modified +26/-62; `vllm/multimodal/processing/processor.py` modified +29/-56
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57933 - [Rust Frontend] Add MiMo V2.6 parser support

- 链接: https://github.com/vllm-project/vllm/pull/57933
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `ff3c9cba3f45`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 13 个文件，+251/-36，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +27/-14 (41 lines)；`rust/src/chat/src/parser/reasoning/mod.rs` modified +7/-4 (11 lines)；`rust/src/parser/src/reasoning/mod.rs` modified +2/-0 (2 lines)。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +27/-14 (41 lines)
  - `rust/src/chat/src/parser/reasoning/mod.rs` modified +7/-4 (11 lines)
  - `rust/src/parser/src/reasoning/mod.rs` modified +2/-0 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +27/-14
  - runtime: `rust/src/chat/src/parser/reasoning/mod.rs` modified +7/-4; `rust/src/parser/src/reasoning/mod.rs` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/parser/reasoning/mod.rs`, `rust/src/parser/src/reasoning/mod.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #59428 - Disable mypy `arg-type` and `assignment` checks in tests

- 链接: https://github.com/vllm-project/vllm/pull/59428
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `fc2c801ad93b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 131 个文件，+402/-409，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #59408 - [Rust Frontend] Share `SchemaRoot` between argument coercion and grammars

- 链接: https://github.com/vllm-project/vllm/pull/59408
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `bc8dd4ad275c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+857/-441，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +34/-1 (35 lines)。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +34/-1 (35 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +34/-1
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #61302 - [Doc] Host model recipes in recipes/

- 链接: https://github.com/vllm-project/vllm/pull/61302
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`；关联提交 `b51564864122`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 193 个文件，+44859/-6，可读 patch 45089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206。
- 代码 diff 细节:
  - `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` added +206/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #62142 - [MyPy][5/N] Fix mypy errors in hard tests/ dirs and enforce follow-imports=silent

- 链接: https://github.com/vllm-project/vllm/pull/62142
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `1e330b1019b8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 118 个文件，+1110/-524，可读 patch 5170 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +6/-4 (10 lines); hunks: -9,6 +9,7; -653,7 +654,7 @@ def test_extract_tool_calls_anyof_type_conversion_streaming(...; symbols: test_extract_tool_calls_anyof_type_conversion_streaming, test_extract_tool_calls_streaming, test_extract_tool_calls_streaming_missing_closing_tag, test_extract_tool_calls_streaming_incremental，涉及 `test_extract_tool_calls_anyof_type_conversion_streaming, test_extract_tool_calls_streaming, test_extract_tool_calls_streaming_missing_closing_tag`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +6/-4 (10 lines); hunks: -9,6 +9,7; -653,7 +654,7 @@ def test_extract_tool_calls_anyof_type_conversion_streaming(...; symbols: test_extract_tool_calls_anyof_type_conversion_streaming, test_extract_tool_calls_streaming, test_extract_tool_calls_streaming_missing_closing_tag, test_extract_tool_calls_streaming_incremental
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +6/-4
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #62874 - [Rust Frontend] Pass attributed deltas and the tokenizer to tool parsers

- 链接: https://github.com/vllm-project/vllm/pull/62874
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `6968d8313164`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 47 个文件，+272/-155，可读 patch 1618 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-3 (7 lines); hunks: -1,6 +1,7; -146,7 +147,7 @@ impl Qwen3CoderToolParser {；`rust/src/parser/benches/qwen3_coder.rs` modified +3/-2 (5 lines); hunks: -9,7 +9,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};; -55,7 +55,8 @@ fn long_tool_call_fixture() -> String {。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-3 (7 lines); hunks: -1,6 +1,7; -146,7 +147,7 @@ impl Qwen3CoderToolParser {
  - `rust/src/parser/benches/qwen3_coder.rs` modified +3/-2 (5 lines); hunks: -9,7 +9,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};; -55,7 +55,8 @@ fn long_tool_call_fixture() -> String {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-3; `rust/src/parser/benches/qwen3_coder.rs` modified +3/-2
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #65375 - [Rust Frontend] Drop incomplete tool-call markup at the end of output like Python

- 链接: https://github.com/vllm-project/vllm/pull/65375
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `db92777662b2`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 25 个文件，+167/-114，可读 patch 618 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-5 (9 lines); hunks: -10,7 +10,7 @@ use winnow::token::{literal, take_until};; -178,10 +178,9 @@ impl ToolParser for Qwen3CoderToolParser {。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-5 (9 lines); hunks: -10,7 +10,7 @@ use winnow::token::{literal, take_until};; -178,10 +178,9 @@ impl ToolParser for Qwen3CoderToolParser {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-5
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- 链接: https://github.com/vllm-project/vllm/pull/64528
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；关联提交 `690364833e80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 286 个文件，+1345/-954，可读 patch 5976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-3 (8 lines); hunks: -1277,9 +1277,11 @@ def test_streaming_multi_param_single_chunk(qwen3_tool_pa...; symbols: test_streaming_multi_param_single_chunk，涉及 `test_streaming_multi_param_single_chunk`；`vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21 (60 lines); hunks: -217,18 +217,22 @@ def is_shared_expert_quant_fse_compatible(; -351,17 +355,21 @@ def get_projection_quant_configs(layer_name: str) -> list[...; symbols: is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored，涉及 `is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored`；`vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19 (54 lines); hunks: -54,9 +54,11 @@ def is_supported(; -136,9 +138,11 @@ def is_supported(; symbols: is_supported, can_implement，涉及 `is_supported, can_implement`；`vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15 (42 lines); hunks: -61,12 +61,16 @@ def _make_top16_bf16_finalize_asm() -> str:; -80,11 +84,15 @@ def _make_top16_bf16_finalize_asm() -> str:; symbols: _make_top16_bf16_finalize_asm，涉及 `_make_top16_bf16_finalize_asm`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-3 (8 lines); hunks: -1277,9 +1277,11 @@ def test_streaming_multi_param_single_chunk(qwen3_tool_pa...; symbols: test_streaming_multi_param_single_chunk
  - `vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21 (60 lines); hunks: -217,18 +217,22 @@ def is_shared_expert_quant_fse_compatible(; -351,17 +355,21 @@ def get_projection_quant_configs(layer_name: str) -> list[...; symbols: is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored
  - `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19 (54 lines); hunks: -54,9 +54,11 @@ def is_supported(; -136,9 +138,11 @@ def is_supported(; symbols: is_supported, can_implement
  - `vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15 (42 lines); hunks: -61,12 +61,16 @@ def _make_top16_bf16_finalize_asm() -> str:; -80,11 +84,15 @@ def _make_top16_bf16_finalize_asm() -> str:; symbols: _make_top16_bf16_finalize_asm
  - `vllm/model_executor/kernels/mhc/__init__.py` modified +16/-17 (33 lines); hunks: -1,36 +1,35
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_qwen3coder_tool_parser.py` modified +5/-3
  - runtime: `vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21; `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19; `vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15; `vllm/model_executor/kernels/mhc/__init__.py` modified +16/-17; `vllm/model_executor/kernels/linear/mixed_precision/exllama.py` modified +19/-11; `vllm/model_executor/kernels/linear/mixed_precision/cpu.py` modified +17/-9
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_qwen3coder_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/tool_chat_template_qwen3coder.jinja`, `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`, `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`, `tests/tool_parsers/test_qwen3coder_tool_parser.py` 等 6 个文件；关联提交 `1bd28e713bb9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+78/-100，可读 patch 268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \；`docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm；`docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:；`requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \。
- 代码 diff 细节:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66528 - [Rust Frontend] Write tool-call arguments in the template's JSON style

- 链接: https://github.com/vllm-project/vllm/pull/66528
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `5219c4336d2a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 17 个文件，+189/-60，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-2 (6 lines)。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-2 (6 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +4/-2
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- 链接: https://github.com/vllm-project/vllm/pull/67071
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml`；关联提交 `3b95523ed904`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 153 个文件，+199/-462，可读 patch 2952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` modified +1/-1 (2 lines); hunks: -183,7 +183,7 @@ guide: |；`vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM，涉及 `LLM`；`vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization，涉及 `CacheConfig, device_memory_utilization`；`vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len，涉及 `_auto_fit_max_model_len`。
- 代码 diff 细节:
  - `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` modified +1/-1 (2 lines); hunks: -183,7 +183,7 @@ guide: |
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
  - `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2 (3 lines); hunks: -202,8 +202,7 @@ def _dummy_pooler_run_task(; symbols: _dummy_pooler_run_task, dummy_pooler_run
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `recipes/models/Qwen/Qwen3-Coder-480B-A35B-Instruct.yaml` modified +1/-1
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71578 - [Rust Frontend] Match Qwen3 Coder tool-call wrappers by token identity

- 链接: https://github.com/vllm-project/vllm/pull/71578
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/benches/qwen3_coder.rs`, `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `4b1b112cdd65`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+347/-113，可读 patch 961 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +293/-73 (366 lines); hunks: -1,15 +1,17; -32,8 +34,10 @@ pub(crate) struct QwenCoderConfig {；`rust/src/parser/benches/qwen3_coder.rs` modified +30/-16 (46 lines); hunks: -1,15 +1,17; -54,8 +56,16 @@ fn long_tool_call_fixture() -> String {。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +293/-73 (366 lines); hunks: -1,15 +1,17; -32,8 +34,10 @@ pub(crate) struct QwenCoderConfig {
  - `rust/src/parser/benches/qwen3_coder.rs` modified +30/-16 (46 lines); hunks: -1,15 +1,17; -54,8 +56,16 @@ fn long_tool_call_fixture() -> String {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +293/-73; `rust/src/parser/benches/qwen3_coder.rs` modified +30/-16
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #71798 - [Rust Frontend] Force Qwen Coder family tool-call markers as tokens in the output grammar

- 链接: https://github.com/vllm-project/vllm/pull/71798
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `2c21c021a1d5`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 16 个文件，+1168/-702，可读 patch 2393 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +82/-2 (84 lines); hunks: -6,6 +6,8 @@ use winnow::ascii::multispace0 as ws0;; -13,6 +15,7 @@ use super::utils::{。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +82/-2 (84 lines); hunks: -6,6 +6,8 @@ use winnow::ascii::multispace0 as ws0;; -13,6 +15,7 @@ use super::utils::{
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +82/-2
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #71659 - [Model] Add Qwen4 MoE

- 链接: https://github.com/vllm-project/vllm/pull/71659
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `937ab3837e9b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+5437/-836，可读 patch 9526 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/parser/src/tool/qwen_coder.rs` modified +24/-0 (24 lines); hunks: -142,6 +142,9 @@ pub struct Qwen3CoderToolParser {; -172,6 +175,10 @@ impl Qwen3CoderToolParser {；`vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0 (561 lines); hunks: -0,0 +1,561; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, QSAPrimTSMetadata，涉及 `_store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache`；`vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192 (432 lines); hunks: -1,6 +1,6; -38,9 +38,11; symbols: Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear, remap_shards，涉及 `Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear`；`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +357/-33 (390 lines); hunks: -6,6 +6,7; -85,6 +86,7; symbols: _aiter_gdn_fused_prefill_fn, _aiter_gdn_fused_prefill, _unit_stride, _flydsl_causal_conv1d_prefill，涉及 `_aiter_gdn_fused_prefill_fn, _aiter_gdn_fused_prefill, _unit_stride`。
- 代码 diff 细节:
  - `rust/src/parser/src/tool/qwen_coder.rs` modified +24/-0 (24 lines); hunks: -142,6 +142,9 @@ pub struct Qwen3CoderToolParser {; -172,6 +175,10 @@ impl Qwen3CoderToolParser {
  - `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0 (561 lines); hunks: -0,0 +1,561; symbols: _store_qat_row, _store_nvfp4_kernel, qsa_store_nvfp4_cache, QSAPrimTSMetadata
  - `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192 (432 lines); hunks: -1,6 +1,6; -38,9 +38,11; symbols: Qwen4ExpQSAHiSparsePrefillMetadata, Qwen4ExpQSAHiSparseMetadata, Qwen4ExpQSAQKVIndexerLinear, remap_shards
  - `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +357/-33 (390 lines); hunks: -6,6 +6,7; -85,6 +86,7; symbols: _aiter_gdn_fused_prefill_fn, _aiter_gdn_fused_prefill, _unit_stride, _flydsl_causal_conv1d_prefill
  - `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: _expand_qsa_indices_kernel, expand_qsa_block_indices, build_qsa_hisparse_index_group, Qwen4ExpQSAHiSparsePrefillMetadata
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `rust/src/parser/src/tool/qwen_coder.rs` modified +24/-0
  - runtime: `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` added +561/-0; `vllm/models/qwen4_exp/nvidia/qsa.py` modified +240/-192; `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +357/-33; `vllm/models/qwen4_exp/nvidia/qsa_hisparse.py` added +303/-0; `vllm/models/qwen4_exp/amd/ops/qsa.py` modified +176/-12; `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` modified +76/-85
- 验证与风险: runtime 路径改动集中在 `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72173 - [Rust Frontend] Select parsers through a `ModelRegistry`

- 状态/时间: merged / 2026-12-07T11:10:20Z

Rust 前端通过共享 ModelRegistry 解析模型所需的 parser，减少各调用处重复的模型映射。应核验显式覆盖、默认解析以及各 API 路由的选择。出现在注册表测试中的模型不因此获得新的执行实现。

`use crate::registry::ModelRegistry;` · [改动源码: `rust/src/chat/src/backend/hf.rs`](https://github.com/vllm-project/vllm/blob/515a23cd7596df71dd6549451fc83a01e0dd39f3/rust/src/chat/src/backend/hf.rs) · [完整补丁 6,560 行，92 个文件，+1882/−1357](https://github.com/vllm-project/vllm/pull/72173/files)

### PR #72172 - [Rust Frontend] Drop the smg parser comparison from the `vllm-parser` benches

- 状态/时间: merged / 2026-12-07T12:49:30Z

Rust 解析器微基准去掉外部 SMG 对照，保留本地 parser/tokenizer 测试工具。变化影响基准表的对比对象，所列模型的线上协议不能据此推断。做时间对照时应固定相同版本的测试工具。

`use utils::{feed_parser, test_tokenizer};` · [改动源码: `rust/src/parser/benches/deepseek_v3.rs`](https://github.com/vllm-project/vllm/blob/ce248ab7797df100d6208b0f72c4b8649c63b63b/rust/src/parser/benches/deepseek_v3.rs) · [完整补丁 1,116 行，12 个文件，+9/−665](https://github.com/vllm-project/vllm/pull/72172/files)

### PR #74873 - [Rust Frontend] Carry `DecodedText` through the tool and unified parsers

- 链接: https://github.com/vllm-project/vllm/pull/74873
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `6fb37ae06061`
- 自动提取（不是人工审计）: GitHub files API，59 个文件，+652/-418，可读补丁 3194 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/76245
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/parser/src/tool/qwen_coder.rs`；关联提交 `dcb577143245`
- 自动提取（不是人工审计）: GitHub files API，66 个文件，+1158/-291，可读补丁 3582 行。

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
