# vLLM IBM Granite Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `examples/generate/multimodal/granite_docling_density_router_online.py` | [#66581](https://github.com/vllm-project/vllm/pull/66581), [#72824](https://github.com/vllm-project/vllm/pull/72824) |
| `examples/tool_chat_template_granite.jinja` | [#9027](https://github.com/vllm-project/vllm/pull/9027), [#10452](https://github.com/vllm-project/vllm/pull/10452), [#43017](https://github.com/vllm-project/vllm/pull/43017) |
| `examples/tool_chat_template_granite_20b_fc.jinja` | [#8339](https://github.com/vllm-project/vllm/pull/8339), [#66348](https://github.com/vllm-project/vllm/pull/66348) |
| `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `rust/src/parser/benches/granite4.rs` | [#46507](https://github.com/vllm-project/vllm/pull/46507), [#48472](https://github.com/vllm-project/vllm/pull/48472), [#62874](https://github.com/vllm-project/vllm/pull/62874), [#72173](https://github.com/vllm-project/vllm/pull/72173) |
| `rust/src/parser/src/tool/json/granite4.rs` | [#46507](https://github.com/vllm-project/vllm/pull/46507), [#46512](https://github.com/vllm-project/vllm/pull/46512), [#46583](https://github.com/vllm-project/vllm/pull/46583), [#46584](https://github.com/vllm-project/vllm/pull/46584), [#48472](https://github.com/vllm-project/vllm/pull/48472), [#55417](https://github.com/vllm-project/vllm/pull/55417), [#62874](https://github.com/vllm-project/vllm/pull/62874), [#65375](https://github.com/vllm-project/vllm/pull/65375), [#72173](https://github.com/vllm-project/vllm/pull/72173), [#74873](https://github.com/vllm-project/vllm/pull/74873) |
| `tests/entrypoints/e2e/tool_parsers/test_granite4_tool_parser.py` | [#73017](https://github.com/vllm-project/vllm/pull/73017) |
| `tests/evals/gsm8k/configs/humming/granite-3.1-3b-a800m-instruct-experts-int8-ROCm.yaml` | [#71856](https://github.com/vllm-project/vllm/pull/71856) |
| `tests/models/language/generation/test_granite.py` | [#17459](https://github.com/vllm-project/vllm/pull/17459), [#17521](https://github.com/vllm-project/vllm/pull/17521), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#26247](https://github.com/vllm-project/vllm/pull/26247), [#39966](https://github.com/vllm-project/vllm/pull/39966), [#52706](https://github.com/vllm-project/vllm/pull/52706), [#59762](https://github.com/vllm-project/vllm/pull/59762) |
| `tests/models/multimodal/generation/test_granite4_vision.py` | [#65412](https://github.com/vllm-project/vllm/pull/65412), [#66029](https://github.com/vllm-project/vllm/pull/66029) |
| `tests/models/multimodal/generation/test_granite_speech.py` | [#17459](https://github.com/vllm-project/vllm/pull/17459), [#17575](https://github.com/vllm-project/vllm/pull/17575), [#18678](https://github.com/vllm-project/vllm/pull/18678), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#21470](https://github.com/vllm-project/vllm/pull/21470), [#25332](https://github.com/vllm-project/vllm/pull/25332), [#26247](https://github.com/vllm-project/vllm/pull/26247), [#26633](https://github.com/vllm-project/vllm/pull/26633), [#30013](https://github.com/vllm-project/vllm/pull/30013), [#30270](https://github.com/vllm-project/vllm/pull/30270), [#30563](https://github.com/vllm-project/vllm/pull/30563), [#37611](https://github.com/vllm-project/vllm/pull/37611), ... (15 total) |
| `tests/parser/engine/test_granite.py` | [#49648](https://github.com/vllm-project/vllm/pull/49648), [#63569](https://github.com/vllm-project/vllm/pull/63569), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `tests/reasoning/test_granite_reasoning_parser.py` | [#14428](https://github.com/vllm-project/vllm/pull/14428), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#26247](https://github.com/vllm-project/vllm/pull/26247), [#27752](https://github.com/vllm-project/vllm/pull/27752), [#50303](https://github.com/vllm-project/vllm/pull/50303) |
| `tests/reasoning/test_granite_thinking_reasoning_parser.py` | [#55939](https://github.com/vllm-project/vllm/pull/55939), [#55957](https://github.com/vllm-project/vllm/pull/55957) |
| `tests/tool_parsers/test_granite4_tool_parser.py` | [#37834](https://github.com/vllm-project/vllm/pull/37834), [#54492](https://github.com/vllm-project/vllm/pull/54492) |
| `tests/tool_parsers/test_granite_20b_fc_tool_parser.py` | [#27599](https://github.com/vllm-project/vllm/pull/27599) |
| `tests/tool_parsers/test_granite_tool_parser.py` | [#27599](https://github.com/vllm-project/vllm/pull/27599), [#47550](https://github.com/vllm-project/vllm/pull/47550), [#49648](https://github.com/vllm-project/vllm/pull/49648) |
| `tests/tool_parsers/test_granite_toolcall_parser.py` | [#65216](https://github.com/vllm-project/vllm/pull/65216) |
| `vllm/model_executor/models/granite.py` | [#7168](https://github.com/vllm-project/vllm/pull/7168), [#7436](https://github.com/vllm-project/vllm/pull/7436), [#8206](https://github.com/vllm-project/vllm/pull/8206), [#8464](https://github.com/vllm-project/vllm/pull/8464), [#8544](https://github.com/vllm-project/vllm/pull/8544), [#8837](https://github.com/vllm-project/vllm/pull/8837), [#9637](https://github.com/vllm-project/vllm/pull/9637), [#9642](https://github.com/vllm-project/vllm/pull/9642), [#9888](https://github.com/vllm-project/vllm/pull/9888), [#9983](https://github.com/vllm-project/vllm/pull/9983), [#10205](https://github.com/vllm-project/vllm/pull/10205), [#10327](https://github.com/vllm-project/vllm/pull/10327), ... (56 total) |
| `vllm/model_executor/models/granite4_vision.py` | [#40282](https://github.com/vllm-project/vllm/pull/40282), [#40917](https://github.com/vllm-project/vllm/pull/40917), [#42280](https://github.com/vllm-project/vllm/pull/42280), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#52147](https://github.com/vllm-project/vllm/pull/52147), [#52827](https://github.com/vllm-project/vllm/pull/52827), [#53616](https://github.com/vllm-project/vllm/pull/53616), [#60623](https://github.com/vllm-project/vllm/pull/60623), [#65412](https://github.com/vllm-project/vllm/pull/65412), [#65818](https://github.com/vllm-project/vllm/pull/65818), [#70083](https://github.com/vllm-project/vllm/pull/70083), [#70858](https://github.com/vllm-project/vllm/pull/70858), ... (14 total) |
| `vllm/model_executor/models/granite_speech.py` | [#16229](https://github.com/vllm-project/vllm/pull/16229), [#16246](https://github.com/vllm-project/vllm/pull/16246), [#18132](https://github.com/vllm-project/vllm/pull/18132), [#18151](https://github.com/vllm-project/vllm/pull/18151), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#19446](https://github.com/vllm-project/vllm/pull/19446), [#19715](https://github.com/vllm-project/vllm/pull/19715), [#20058](https://github.com/vllm-project/vllm/pull/20058), [#20355](https://github.com/vllm-project/vllm/pull/20355), [#21059](https://github.com/vllm-project/vllm/pull/21059), [#21682](https://github.com/vllm-project/vllm/pull/21682), [#21762](https://github.com/vllm-project/vllm/pull/21762), ... (57 total) |
| `vllm/model_executor/models/granite_speech_plus.py` | [#43519](https://github.com/vllm-project/vllm/pull/43519), [#53610](https://github.com/vllm-project/vllm/pull/53610), [#58550](https://github.com/vllm-project/vllm/pull/58550) |
| `vllm/model_executor/models/granitemoe.py` | [#7168](https://github.com/vllm-project/vllm/pull/7168), [#8206](https://github.com/vllm-project/vllm/pull/8206), [#8464](https://github.com/vllm-project/vllm/pull/8464), [#9632](https://github.com/vllm-project/vllm/pull/9632), [#9673](https://github.com/vllm-project/vllm/pull/9673), [#9888](https://github.com/vllm-project/vllm/pull/9888), [#9983](https://github.com/vllm-project/vllm/pull/9983), [#10205](https://github.com/vllm-project/vllm/pull/10205), [#10327](https://github.com/vllm-project/vllm/pull/10327), [#10374](https://github.com/vllm-project/vllm/pull/10374), [#10558](https://github.com/vllm-project/vllm/pull/10558), [#12446](https://github.com/vllm-project/vllm/pull/12446), ... (50 total) |
| `vllm/model_executor/models/granitemoehybrid.py` | [#17146](https://github.com/vllm-project/vllm/pull/17146), [#17497](https://github.com/vllm-project/vllm/pull/17497), [#18132](https://github.com/vllm-project/vllm/pull/18132), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#19497](https://github.com/vllm-project/vllm/pull/19497), [#19652](https://github.com/vllm-project/vllm/pull/19652), [#20016](https://github.com/vllm-project/vllm/pull/20016), [#20137](https://github.com/vllm-project/vllm/pull/20137), [#20660](https://github.com/vllm-project/vllm/pull/20660), [#20840](https://github.com/vllm-project/vllm/pull/20840), [#21194](https://github.com/vllm-project/vllm/pull/21194), [#21249](https://github.com/vllm-project/vllm/pull/21249), ... (48 total) |
| `vllm/model_executor/models/granitemoeshared.py` | [#13313](https://github.com/vllm-project/vllm/pull/13313), [#16325](https://github.com/vllm-project/vllm/pull/16325), [#17084](https://github.com/vllm-project/vllm/pull/17084), [#18132](https://github.com/vllm-project/vllm/pull/18132), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#19497](https://github.com/vllm-project/vllm/pull/19497), [#20893](https://github.com/vllm-project/vllm/pull/20893), [#21174](https://github.com/vllm-project/vllm/pull/21174), [#25271](https://github.com/vllm-project/vllm/pull/25271), [#25345](https://github.com/vllm-project/vllm/pull/25345), [#25496](https://github.com/vllm-project/vllm/pull/25496), [#26247](https://github.com/vllm-project/vllm/pull/26247), ... (25 total) |
| `vllm/parser/granite.py` | [#49648](https://github.com/vllm-project/vllm/pull/49648), [#63569](https://github.com/vllm-project/vllm/pull/63569), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/parser/granite_thinking.py` | [#55957](https://github.com/vllm-project/vllm/pull/55957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/parser/granite_toolcall.py` | [#65158](https://github.com/vllm-project/vllm/pull/65158), [#65216](https://github.com/vllm-project/vllm/pull/65216) |
| `vllm/reasoning/granite_reasoning_parser.py` | [#14428](https://github.com/vllm-project/vllm/pull/14428), [#16314](https://github.com/vllm-project/vllm/pull/16314), [#18454](https://github.com/vllm-project/vllm/pull/18454), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#25554](https://github.com/vllm-project/vllm/pull/25554), [#25580](https://github.com/vllm-project/vllm/pull/25580), [#26247](https://github.com/vllm-project/vllm/pull/26247), [#26633](https://github.com/vllm-project/vllm/pull/26633), [#27752](https://github.com/vllm-project/vllm/pull/27752), [#28092](https://github.com/vllm-project/vllm/pull/28092), [#32240](https://github.com/vllm-project/vllm/pull/32240), [#35742](https://github.com/vllm-project/vllm/pull/35742), ... (16 total) |
| `vllm/reasoning/granite_thinking_engine_reasoning_parser.py` | [#55957](https://github.com/vllm-project/vllm/pull/55957) |
| `vllm/tool_parsers/granite4_tool_parser.py` | [#36827](https://github.com/vllm-project/vllm/pull/36827), [#38029](https://github.com/vllm-project/vllm/pull/38029), [#38264](https://github.com/vllm-project/vllm/pull/38264), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#60522](https://github.com/vllm-project/vllm/pull/60522) |
| `vllm/tool_parsers/granite_20b_fc_tool_parser.py` | [#30675](https://github.com/vllm-project/vllm/pull/30675), [#32240](https://github.com/vllm-project/vllm/pull/32240), [#38029](https://github.com/vllm-project/vllm/pull/38029), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#60522](https://github.com/vllm-project/vllm/pull/60522) |
| `vllm/tool_parsers/granite_engine_tool_parser.py` | [#49648](https://github.com/vllm-project/vllm/pull/49648) |
| `vllm/tool_parsers/granite_toolcall_parser.py` | [#65216](https://github.com/vllm-project/vllm/pull/65216) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 218
- Extra PRs preserved from existing docs: 3
- Total PRs in this document: 221
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2024-09-02 | [#7436](https://github.com/vllm-project/vllm/pull/7436) | merged | [Model] Adding Granite model. | `vllm/model_executor/models/granite.py`, `vllm/transformers_utils/configs/granite.py`, `tests/models/test_granite.py` |
| 2024-09-17 | [#8544](https://github.com/vllm-project/vllm/pull/8544) | merged | [Bugfix] Fix TP > 1 for new granite | `vllm/model_executor/models/granite.py` |
| 2024-09-26 | [#8837](https://github.com/vllm-project/vllm/pull/8837) | merged | [Misc] Update config loading for Qwen2-VL and remove Granite | `vllm/transformers_utils/configs/granite.py`, `vllm/model_executor/models/granite.py` |
| 2024-10-03 | [#8206](https://github.com/vllm-project/vllm/pull/8206) | merged | [Model] Adding Granite MoE. | `vllm/model_executor/models/granitemoe.py`, `tests/models/decoder_only/language/test_granitemoe.py`, `vllm/model_executor/models/granite.py` |
| 2024-10-04 | [#7168](https://github.com/vllm-project/vllm/pull/7168) | merged | [Models] Add remaining model PP support | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2024-10-24 | [#9637](https://github.com/vllm-project/vllm/pull/9637) | merged | [torch.compile] expanding support and fix allgather compilation | `vllm/model_executor/models/granite.py` |
| 2024-10-25 | [#9673](https://github.com/vllm-project/vllm/pull/9673) | merged | [Model] add a lora module for granite 3.0 MoE models | `vllm/model_executor/models/granitemoe.py` |
| 2024-10-28 | [#9642](https://github.com/vllm-project/vllm/pull/9642) | merged | [Hardware][ROCM] using current_platform.is_rocm | `vllm/model_executor/models/granite.py` |
| 2024-10-28 | [#9632](https://github.com/vllm-project/vllm/pull/9632) | merged | [torch.compile] support moe models | `vllm/model_executor/models/granitemoe.py` |
| 2024-10-29 | [#8339](https://github.com/vllm-project/vllm/pull/8339) | merged | [Model] tool calling support for ibm-granite/granite-20b-functioncalling | `examples/tool_chat_template_granite_20b_fc.jinja`, `vllm/entrypoints/openai/tool_parsers/granite_20b_fc_tool_parser.py`, `vllm/entrypoints/openai/tool_parsers/utils.py` |
| 2024-11-06 | [#8464](https://github.com/vllm-project/vllm/pull/8464) | merged | [CI/Build] drop support for Python 3.8 EOL | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2024-11-06 | [#9888](https://github.com/vllm-project/vllm/pull/9888) | merged | [V1] Make v1 more testable | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2024-11-07 | [#9027](https://github.com/vllm-project/vllm/pull/9027) | merged | [Frontend] Tool calling parser for Granite 3.0 models | `examples/tool_chat_template_granite.jinja`, `vllm/entrypoints/openai/tool_parsers/granite_tool_parser.py`, `vllm/entrypoints/openai/tool_parsers/__init__.py` |
| 2024-11-09 | [#9983](https://github.com/vllm-project/vllm/pull/9983) | merged | [5/N] pass the whole config to model | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2024-11-11 | [#10205](https://github.com/vllm-project/vllm/pull/10205) | merged | [6/N] pass whole config to inner model | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2024-11-17 | [#10374](https://github.com/vllm-project/vllm/pull/10374) | merged | [V1] Refactor model executable interface for all text-only language models | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granite.py` |
| 2024-11-18 | [#10327](https://github.com/vllm-project/vllm/pull/10327) | merged | [Misc] Add uninitialized params tracking for `AutoWeightsLoader` | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2024-11-20 | [#10452](https://github.com/vllm-project/vllm/pull/10452) | merged | Change granite chat template to keep json list formatting for tool calls | `examples/tool_chat_template_granite.jinja` |
| 2024-11-22 | [#10558](https://github.com/vllm-project/vllm/pull/10558) | merged | [torch.compile] support all attention backends | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2024-12-07 | [#10975](https://github.com/vllm-project/vllm/pull/10975) | merged | [Doc] Explicitly state that PP isn't compatible with speculative decoding yet | `vllm/model_executor/models/granite.py` |
| 2025-01-02 | [#11688](https://github.com/vllm-project/vllm/pull/11688) | merged | [Bugfix] Change kv scaling factor by param json on nvidia gpu | `vllm/model_executor/models/granite.py` |
| 2025-01-14 | [#11924](https://github.com/vllm-project/vllm/pull/11924) | merged | [Misc] Merge bitsandbytes_stacked_params_mapping and packed_modules_mapping | `vllm/model_executor/models/granite.py` |
| 2025-01-15 | [#10765](https://github.com/vllm-project/vllm/pull/10765) | merged | [Misc][Quark] Upstream Quark format to VLLM | `vllm/model_executor/models/granite.py` |
| 2025-01-16 | [#12089](https://github.com/vllm-project/vllm/pull/12089) | merged | Various cosmetic/comment fixes | `vllm/model_executor/models/granite.py` |
| 2025-01-23 | [#11906](https://github.com/vllm-project/vllm/pull/11906) | merged | [FP8][Kernel] Dynamic kv cache scaling factors computation | `vllm/model_executor/models/granite.py` |
| 2025-01-27 | [#12446](https://github.com/vllm-project/vllm/pull/12446) | merged | [Bugfix] Fix Granite 3.0 MoE model loading | `vllm/model_executor/models/granitemoe.py` |
| 2025-01-28 | [#12475](https://github.com/vllm-project/vllm/pull/12475) | merged | Update `pre-commit` hooks | `vllm/model_executor/models/granitemoe.py` |
| 2025-02-02 | [#12628](https://github.com/vllm-project/vllm/pull/12628) | merged | [Misc] Add SPDX-License-Identifier headers to python source files | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `tests/models/decoder_only/language/test_granite.py` |
| 2025-02-22 | [#13166](https://github.com/vllm-project/vllm/pull/13166) | merged | [Misc] Reduce LoRA-related static variable | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granite.py` |
| 2025-02-25 | [#13555](https://github.com/vllm-project/vllm/pull/13555) | merged | Remove unused kwargs from model definitions | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2025-03-04 | [#13313](https://github.com/vllm-project/vllm/pull/13313) | merged | [Model] Add support for GraniteMoeShared models | `vllm/model_executor/models/granitemoeshared.py` |
| 2025-03-04 | [#13240](https://github.com/vllm-project/vllm/pull/13240) | merged | Clean up unused padding_idx variables across many model definitions | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2025-03-28 | [#14428](https://github.com/vllm-project/vllm/pull/14428) | merged | [Refactor][Frontend] Keep all logic about reasoning into one class | `tests/reasoning/test_granite_reasoning_parser.py`, `vllm/reasoning/granite_reasoning_parser.py` |
| 2025-04-09 | [#16314](https://github.com/vllm-project/vllm/pull/16314) | merged | [BugFix] fix some typos found by typos. | `vllm/reasoning/granite_reasoning_parser.py` |
| 2025-04-10 | [#16325](https://github.com/vllm-project/vllm/pull/16325) | merged | [Model] use AutoWeightsLoader for granite, granitemoe, granitemoeshared, grok1, mixtral | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-04-24 | [#17084](https://github.com/vllm-project/vllm/pull/17084) | merged | [Chore] Remove Sampler from Model Code | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-04-28 | [#16246](https://github.com/vllm-project/vllm/pull/16246) | merged | [Model] Add Granite Speech Support | `vllm/model_executor/models/granite_speech.py`, `tests/models/decoder_only/audio_language/test_granite_speech.py` |
| 2025-05-01 | [#17459](https://github.com/vllm-project/vllm/pull/17459) | merged | [CI/Build] Reorganize models tests | `tests/models/language/generation/test_granite.py`, `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/llama.py` |
| 2025-05-01 | [#17521](https://github.com/vllm-project/vllm/pull/17521) | merged | [Misc] Clean up test docstrings and names | `tests/models/language/generation/test_granite.py` |
| 2025-05-02 | [#17575](https://github.com/vllm-project/vllm/pull/17575) | merged | [Misc] Rename assets for testing | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/assets/video.py`, `vllm/assets/audio.py` |
| 2025-05-06 | [#17497](https://github.com/vllm-project/vllm/pull/17497) | merged | [Model] Add GraniteMoeHybrid 4.0 model | `vllm/model_executor/models/granitemoehybrid.py`, `tests/models/language/generation/test_granitemoehybrid.py` |
| 2025-05-07 | [#17146](https://github.com/vllm-project/vllm/pull/17146) | merged | [Model] Mamba2 causal conv1d Refactor to Split Prefill and Decode Requests for Corresponding Kernels | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-05-15 | [#18132](https://github.com/vllm-project/vllm/pull/18132) | merged | Update deprecated type hinting in `models` | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoe.py` |
| 2025-05-15 | [#18151](https://github.com/vllm-project/vllm/pull/18151) | merged | fix: typos | `vllm/model_executor/models/granite_speech.py` |
| 2025-05-20 | [#18358](https://github.com/vllm-project/vllm/pull/18358) | merged | [Misc] Allow `AutoWeightsLoader` to skip loading weights with specific substr in name | `vllm/model_executor/models/granite.py` |
| 2025-05-21 | [#18432](https://github.com/vllm-project/vllm/pull/18432) | merged | [Bugfix] config.head_dim is now explicitly set to None | `vllm/model_executor/models/granite.py` |
| 2025-05-23 | [#18454](https://github.com/vllm-project/vllm/pull/18454) | merged | [Bugfix] Migrate to REGEX Library to prevent catastrophic backtracking | `vllm/reasoning/granite_reasoning_parser.py` |
| 2025-06-03 | [#19100](https://github.com/vllm-project/vllm/pull/19100) | merged | [Misc] Add SPDX-FileCopyrightText | `tests/models/language/generation/test_granite.py`, `tests/models/language/generation/test_granitemoehybrid.py`, `tests/models/multimodal/generation/test_granite_speech.py` |
| 2025-06-04 | [#18678](https://github.com/vllm-project/vllm/pull/18678) | merged | [CI/Build][Bugfix] Ensure compatibility with transformers 4.52 | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/idefics3.py`, `vllm/model_executor/models/aya_vision.py` |
| 2025-06-16 | [#19652](https://github.com/vllm-project/vllm/pull/19652) | merged | [Feature]:Allow for Granite MoE Hybrid models with _only_ shared experts. | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-06-16 | [#19446](https://github.com/vllm-project/vllm/pull/19446) | merged | [V1] Change return type on get_multimodal_embeddings() | `vllm/model_executor/models/granite_speech.py` |
| 2025-06-18 | [#19715](https://github.com/vllm-project/vllm/pull/19715) | merged | [Core] More fixes to MultiModalEmbeddings type handling | `vllm/model_executor/models/granite_speech.py` |
| 2025-06-28 | [#20137](https://github.com/vllm-project/vllm/pull/20137) | merged | [Bugfix] Correct behavior of GraniteMoeHybrid for TensorParallel execution | `vllm/model_executor/models/granitemoehybrid.py`, `tests/models/language/generation/test_granitemoehybrid.py` |
| 2025-06-30 | [#20058](https://github.com/vllm-project/vllm/pull/20058) | merged | [Core] [Bugfix] [Multimodal] Fix multimodal profiling and generation for SFT/PTQed models | `vllm/model_executor/models/granite_speech.py` |
| 2025-07-03 | [#20355](https://github.com/vllm-project/vllm/pull/20355) | merged | [Core] Move multimodal placeholder from chat utils to model definition | `vllm/model_executor/models/granite_speech.py` |
| 2025-07-04 | [#20016](https://github.com/vllm-project/vllm/pull/20016) | merged | Enable V1 for Hybrid SSM/Attention Models | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-07-11 | [#20660](https://github.com/vllm-project/vllm/pull/20660) | merged | [V1] Enable Mamba2 layers other than MambaMixer2 in the v1 engine | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-07-12 | [#20843](https://github.com/vllm-project/vllm/pull/20843) | merged | [Bugfix] Fix Tensor Parallelism Padding Consistency in Granite Models | `vllm/model_executor/models/granite.py` |
| 2025-07-14 | [#20893](https://github.com/vllm-project/vllm/pull/20893) | merged | [Quantization] add BNB for MixtralForCausalLM | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-07-15 | [#20840](https://github.com/vllm-project/vllm/pull/20840) | merged | [V1] [Hybrid] Refactor mamba state shape calculation; enable V1 via cli | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-07-16 | [#21059](https://github.com/vllm-project/vllm/pull/21059) | merged | [Model] Remove model sampler | `vllm/model_executor/models/granite_speech.py` |
| 2025-07-18 | [#21174](https://github.com/vllm-project/vllm/pull/21174) | merged | Let GraniteMoeAttention use YaRN | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-07-19 | [#21194](https://github.com/vllm-project/vllm/pull/21194) | merged | [V1] [Hybrid] Enable piecewise CUDA Graph for mamba layers | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-07-28 | [#21470](https://github.com/vllm-project/vllm/pull/21470) | merged | [Deprecation][2/N] Replace `--task` with `--runner` and `--convert` | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/registry.py`, `vllm/model_executor/model_loader/utils.py` |
| 2025-07-28 | [#21682](https://github.com/vllm-project/vllm/pull/21682) | merged | Migrate GraniteSpeechAudioInputs to TensorSchema | `vllm/model_executor/models/granite_speech.py` |
| 2025-07-28 | [#21762](https://github.com/vllm-project/vllm/pull/21762) | merged | [Bugfix] Fix granite speech shape validation | `vllm/model_executor/models/granite_speech.py` |
| 2025-08-07 | [#21249](https://github.com/vllm-project/vllm/pull/21249) | merged | [v1] - Mamba1 Attention Metadata | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-08-15 | [#22928](https://github.com/vllm-project/vllm/pull/22928) | merged | [V1] [Hybrid] Support using float32 for state in Hybrid Models (Mamba2, Mamba1, Minimax) | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-08-15 | [#22925](https://github.com/vllm-project/vllm/pull/22925) | merged | [Model] Granite-4 support loading quantized checkpoint | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-08-18 | [#23053](https://github.com/vllm-project/vllm/pull/23053) | merged | [Refactor] Define MultiModalKwargsItems separate from MultiModalKwargs | `vllm/model_executor/models/granite_speech.py` |
| 2025-08-29 | [#19497](https://github.com/vllm-project/vllm/pull/19497) | merged | [Models] Improve iteration over layers | `vllm/model_executor/models/granitemoeshared.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2025-09-01 | [#23357](https://github.com/vllm-project/vllm/pull/23357) | merged | [CI/Build] Improve Tensor Schema tests speed by avoid engine core initialization | `vllm/model_executor/models/granite_speech.py` |
| 2025-09-17 | [#24862](https://github.com/vllm-project/vllm/pull/24862) | merged | [Model] Pass param prefix to LLMHead | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2025-09-21 | [#25332](https://github.com/vllm-project/vllm/pull/25332) | merged | [V0 Deprecation] Remove V0 Sequence class & Sampler | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/layers/sampler.py`, `vllm/model_executor/sampling_metadata.py` |
| 2025-09-21 | [#25345](https://github.com/vllm-project/vllm/pull/25345) | merged | [V0 Deprecation] Remove V0 sampling metadata | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-09-23 | [#25400](https://github.com/vllm-project/vllm/pull/25400) | merged | [V1] Remove V0 code paths for Hybrid models | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-09-23 | [#25496](https://github.com/vllm-project/vllm/pull/25496) | merged | [CI/Build] Fix and re-enable v1 PP test on CI | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-09-24 | [#25580](https://github.com/vllm-project/vllm/pull/25580) | merged | [Docs] Enable `fail_on_warning` for the docs build in CI | `vllm/reasoning/granite_reasoning_parser.py` |
| 2025-09-25 | [#25554](https://github.com/vllm-project/vllm/pull/25554) | merged | [Model] Add optional parameter to reasoning parser constructor | `vllm/reasoning/granite_reasoning_parser.py` |
| 2025-09-27 | [#16229](https://github.com/vllm-project/vllm/pull/16229) | merged | [Bugfix] Merge MM embeddings by index instead of token IDs | `vllm/model_executor/models/granite_speech.py` |
| 2025-09-27 | [#24982](https://github.com/vllm-project/vllm/pull/24982) | merged | [Bugfix][WideEP] Apply TP Attn + EP MoE fix to other models | `vllm/model_executor/models/granitemoe.py` |
| 2025-09-29 | [#25331](https://github.com/vllm-project/vllm/pull/25331) | merged | [V0 Deprecation][Models] Remove all V0 condition for mm embeddings merge | `vllm/model_executor/models/granite_speech.py` |
| 2025-09-30 | [#25271](https://github.com/vllm-project/vllm/pull/25271) | merged | Move`VllmConfig` from `config/__init__.py` to `config/vllm.py` | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-10-03 | [#26117](https://github.com/vllm-project/vllm/pull/26117) | merged | [Model] Use `merge_by_field_config` for MM models (G) | `vllm/model_executor/models/granite_speech.py` |
| 2025-10-03 | [#25631](https://github.com/vllm-project/vllm/pull/25631) | merged | [Multi Modal] Configurable MM Profiling | `vllm/model_executor/models/granite_speech.py` |
| 2025-10-04 | [#25752](https://github.com/vllm-project/vllm/pull/25752) | merged | [V1] [Hybrid] Mamba2 Automatic Prefix Caching | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-10-05 | [#26247](https://github.com/vllm-project/vllm/pull/26247) | merged | Convert formatting to use `ruff` instead of `yapf` + `isort` | `vllm/reasoning/granite_reasoning_parser.py`, `tests/models/multimodal/generation/test_granite_speech.py`, `tests/reasoning/test_granite_reasoning_parser.py` |
| 2025-10-12 | [#26633](https://github.com/vllm-project/vllm/pull/26633) | merged | Update `Optional[x]` -> `x \| None` and `Union[x, y]` to `x \| y` | `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py` |
| 2025-10-24 | [#26944](https://github.com/vllm-project/vllm/pull/26944) | merged | Granite 4.0 quark quantization support | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-10-27 | [#27339](https://github.com/vllm-project/vllm/pull/27339) | merged | [Hybrid] Added supports_mamba_prefix_caching Protocol | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-11-05 | [#24455](https://github.com/vllm-project/vllm/pull/24455) | merged | [Model, Core] Support Granite Speech & LoRA for STT | `vllm/model_executor/models/granite_speech.py` |
| 2025-11-05 | [#28092](https://github.com/vllm-project/vllm/pull/28092) | merged | [Refactor] Lazy-loaded reasoning_parser | `vllm/reasoning/granite_reasoning_parser.py` |
| 2025-11-08 | [#27752](https://github.com/vllm-project/vllm/pull/27752) | merged | `reasoning_content` -> `reasoning` | `vllm/reasoning/granite_reasoning_parser.py`, `tests/reasoning/test_granite_reasoning_parser.py` |
| 2025-11-11 | [#28382](https://github.com/vllm-project/vllm/pull/28382) | merged | [LoRA][1/N]Remove LoRA extra vocab | `vllm/model_executor/models/granitemoeshared.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-11-12 | [#27733](https://github.com/vllm-project/vllm/pull/27733) | merged | [BugFix]: --enable-lora with model granite-4.0-micro crash | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-11-13 | [#27583](https://github.com/vllm-project/vllm/pull/27583) | merged | Rename clashing method names for vLLM model protocol | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoe.py` |
| 2025-11-19 | [#28587](https://github.com/vllm-project/vllm/pull/28587) | merged | [Hybrid][torch.compile] Refactor mamba2 forward to avoid obscuring linear projections under custom op | `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-11-19 | [#28542](https://github.com/vllm-project/vllm/pull/28542) | merged | Update `rope_scaling` to `rope_parameters` in preparation for Transformers v5 | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2025-11-21 | [#28545](https://github.com/vllm-project/vllm/pull/28545) | merged | [LoRA][2/2]Remove LoRA extra vocab | `vllm/model_executor/models/granite.py` |
| 2025-11-26 | [#29342](https://github.com/vllm-project/vllm/pull/29342) | merged | [Attention] Remove imports from `vllm/attention/__init__.py` | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py` |
| 2025-11-29 | [#29611](https://github.com/vllm-project/vllm/pull/29611) | merged | [LoRA] Cleanup LoRA unused code | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-12-02 | [#29793](https://github.com/vllm-project/vllm/pull/29793) | merged | [Chore] Move tokenizer initialization methods | `vllm/model_executor/models/granite_speech.py` |
| 2025-12-04 | [#30013](https://github.com/vllm-project/vllm/pull/30013) | merged | [ROCm][CI][Bugfix] Fixing the `Multi-Modal Models Test (Extended) 1` group | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/v1/attention/backends/flex_attention.py` |
| 2025-12-06 | [#30170](https://github.com/vllm-project/vllm/pull/30170) | merged | [Chore] Deprecate `SupportsMultiModal.merge_by_field_config` | `vllm/model_executor/models/granite_speech.py` |
| 2025-12-07 | [#30145](https://github.com/vllm-project/vllm/pull/30145) | merged | [Renderer] Separate out `RendererConfig` from `ModelConfig` | `vllm/model_executor/models/granite_speech.py` |
| 2025-12-07 | [#30199](https://github.com/vllm-project/vllm/pull/30199) | merged | Revert "[Renderer] Separate out `RendererConfig` from `ModelConfig` (#30145)" | `vllm/model_executor/models/granite_speech.py` |
| 2025-12-11 | [#30389](https://github.com/vllm-project/vllm/pull/30389) | merged | Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim` | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py` |
| 2025-12-15 | [#30675](https://github.com/vllm-project/vllm/pull/30675) | merged | [Refactor] [2/N] Move tool parsers into the vLLM main directory | `vllm/tool_parsers/granite_20b_fc_tool_parser.py` |
| 2025-12-17 | [#30563](https://github.com/vllm-project/vllm/pull/30563) | merged | [Attention] Update tests to remove deprecated env vars | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/v1/attention/backends/rocm_attn.py` |
| 2025-12-19 | [#30270](https://github.com/vllm-project/vllm/pull/30270) | merged | [ROCm][CI][Bugfix] Multi-Modal Model Support Fixes and Attention Backend Improvements | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/transformers/multimodal.py`, `vllm/platforms/rocm.py` |
| 2026-01-07 | [#31104](https://github.com/vllm-project/vllm/pull/31104) | merged | [BugFix] LoRA: Support loading base_layer of experts | `vllm/model_executor/models/granitemoe.py` |
| 2026-01-07 | [#30593](https://github.com/vllm-project/vllm/pull/30593) | merged | [Misc] Improve error messages for unsupported types and parameters | `vllm/model_executor/models/granite_speech.py` |
| 2026-01-09 | [#31906](https://github.com/vllm-project/vllm/pull/31906) | merged | [Bugfix] Fix Var Length Batched Padding in Granite Speech | `vllm/model_executor/models/granite_speech.py` |
| 2026-01-13 | [#32240](https://github.com/vllm-project/vllm/pull/32240) | merged | [Refactor] [6/N] to simplify the vLLM openai chat_completion serving architecture | `vllm/reasoning/granite_reasoning_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py` |
| 2026-01-14 | [#32327](https://github.com/vllm-project/vllm/pull/32327) | merged | [1/N] Reorganize multimodal processing code | `vllm/model_executor/models/granite_speech.py` |
| 2026-01-20 | [#32641](https://github.com/vllm-project/vllm/pull/32641) | merged | [2/N] Initialize MM components in context managers (E-H) | `vllm/model_executor/models/granite_speech.py` |
| 2026-01-23 | [#30877](https://github.com/vllm-project/vllm/pull/30877) | merged | [V1][Hybrid] Mamba Prefix Caching with align mode | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-01-29 | [#33260](https://github.com/vllm-project/vllm/pull/33260) | merged | [Refactor] Define MM data parser in processing info instead of processor itself | `vllm/model_executor/models/granite_speech.py` |
| 2026-02-02 | [#33551](https://github.com/vllm-project/vllm/pull/33551) | merged | [Model] Use explicit types in `get_generation_prompt` | `vllm/model_executor/models/granite_speech.py` |
| 2026-02-11 | [#34330](https://github.com/vllm-project/vllm/pull/34330) | merged | [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder` | `vllm/model_executor/models/granite_speech.py` |
| 2026-02-23 | [#35025](https://github.com/vllm-project/vllm/pull/35025) | merged | [Refactor] Simplify dummy data generation | `vllm/model_executor/models/granite_speech.py` |
| 2026-02-23 | [#34813](https://github.com/vllm-project/vllm/pull/34813) | merged | fix: Apply embedding_multiplier to inputs_embeds | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-02-24 | [#35189](https://github.com/vllm-project/vllm/pull/35189) | merged | Remove `padding_index` from models that don't use it for better Transformers v5 compatibility | `vllm/model_executor/models/granitemoeshared.py` |
| 2026-03-09 | [#34858](https://github.com/vllm-project/vllm/pull/34858) | merged | Increase Flexibility for OOV Multimodal Token Handling | `vllm/model_executor/models/granite_speech.py` |
| 2026-03-12 | [#35742](https://github.com/vllm-project/vllm/pull/35742) | merged | [CI] Fix mypy for vllm/reasoning | `vllm/reasoning/granite_reasoning_parser.py` |
| 2026-03-16 | [#36827](https://github.com/vllm-project/vllm/pull/36827) | merged | Add simple granite4 tool parser | `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py`, `vllm/tool_parsers/granite4_tool_parser.py` |
| 2026-03-16 | [#27599](https://github.com/vllm-project/vllm/pull/27599) | merged | [CI/Build] Add common tool call parser test suite | `tests/tool_parsers/test_granite_tool_parser.py`, `tests/tool_parsers/test_granite_20b_fc_tool_parser.py` |
| 2026-03-20 | [#37611](https://github.com/vllm-project/vllm/pull/37611) | merged | [ROCm][CI] Fix granite_speech test for gfx90a by selecting compatible attention backend | `tests/models/multimodal/generation/test_granite_speech.py` |
| 2026-03-23 | [#37834](https://github.com/vllm-project/vllm/pull/37834) | merged | [Test] Consolidate tool parser unit tests to tests/tool_parsers | `tests/tool_parsers/test_granite4_tool_parser.py`, `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py` |
| 2026-03-24 | [#38019](https://github.com/vllm-project/vllm/pull/38019) | merged | [Model] Add Granite 4.0 1B speech to supported models | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/granite_speech.py` |
| 2026-03-25 | [#35182](https://github.com/vllm-project/vllm/pull/35182) | merged | [Misc] Reorganize inputs | `vllm/model_executor/models/granite_speech.py` |
| 2026-03-26 | [#38029](https://github.com/vllm-project/vllm/pull/38029) | merged | [Tool Parser][1/3] Pass tools to ToolParser constructor | `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py` |
| 2026-03-31 | [#38264](https://github.com/vllm-project/vllm/pull/38264) | merged | [Mypy] Fix adjust_request typing | `vllm/tool_parsers/granite4_tool_parser.py` |
| 2026-04-16 | [#39966](https://github.com/vllm-project/vllm/pull/39966) | merged | [CI/Build] Improve stability of CPU tests | `tests/models/language/generation/test_granite.py`, `vllm/platforms/cpu.py` |
| 2026-04-20 | [#35949](https://github.com/vllm-project/vllm/pull/35949) | merged | [MoE Refactor] Move the shared/fused expert output sum into MoERunnerBase | `vllm/model_executor/models/granitemoe.py` |
| 2026-04-21 | [#40282](https://github.com/vllm-project/vllm/pull/40282) | merged | Add Granite 4.1 Vision as built-in multimodal model | `vllm/model_executor/models/granite4_vision.py`, `vllm/transformers_utils/configs/granite4_vision.py`, `vllm/transformers_utils/processors/granite4_vision.py` |
| 2026-04-22 | [#36268](https://github.com/vllm-project/vllm/pull/36268) | merged | [Audio] Bundle `get_generation_prompt()` params into `SpeechToTextParams` | `vllm/model_executor/models/granite_speech.py` |
| 2026-04-23 | [#40671](https://github.com/vllm-project/vllm/pull/40671) | merged | [MoE Refactor] Rename FusedMoE.make_expert_params_mapping to fused_moe_make_expert_params_mapping | `vllm/model_executor/models/granitemoe.py` |
| 2026-04-28 | [#40917](https://github.com/vllm-project/vllm/pull/40917) | merged | [Bugfix][Granite4Vision] Fix deepstack buffer causing decode slowdown in compiled mode | `vllm/model_executor/models/granite4_vision.py` |
| 2026-05-11 | [#42280](https://github.com/vllm-project/vllm/pull/42280) | merged | [Model] Fix missing `maybe_prefix` | `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite4_vision.py` |
| 2026-05-19 | [#42347](https://github.com/vllm-project/vllm/pull/42347) | merged | [Perf][4/n] Eliminate various GPU CPU syncs | `vllm/model_executor/models/granite_speech.py` |
| 2026-05-23 | [#43017](https://github.com/vllm-project/vllm/pull/43017) | merged | [ROCm][CI] Stabilize Granite tool-use and test URL construction | `examples/tool_chat_template_granite.jinja` |
| 2026-05-25 | [#42933](https://github.com/vllm-project/vllm/pull/42933) | merged | Reduce memory usage for granite_speech. | `vllm/model_executor/models/granite_speech.py` |
| 2026-06-04 | [#43519](https://github.com/vllm-project/vllm/pull/43519) | merged | Add model support for granite speech plus | `vllm/model_executor/models/granite_speech_plus.py`, `vllm/model_executor/models/granite_speech.py`, `tests/models/multimodal/generation/test_granite_speech.py` |
| 2026-06-05 | [#43167](https://github.com/vllm-project/vllm/pull/43167) | merged | Remove KV cache scale boilerplate from model weight loading methods | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-06-08 | [#41184](https://github.com/vllm-project/vllm/pull/41184) | merged | [MoE Refactor] FusedMoE/MoERunner inversion refactor | `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2026-06-09 | [#44947](https://github.com/vllm-project/vllm/pull/44947) | merged | [CI] Reorganize entrypoints CI | `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py`, `.buildkite/test_areas/entrypoints.yaml` |
| 2026-06-11 | [#45128](https://github.com/vllm-project/vllm/pull/45128) | merged | [Model] Remove InternLMForCausalLM registry alias | `vllm/model_executor/models/granite.py` |
| 2026-06-18 | [#45988](https://github.com/vllm-project/vllm/pull/45988) | merged | [Perf] Remove unused loggers in `reasoning/` | `vllm/reasoning/granite_reasoning_parser.py` |
| 2026-06-25 | [#46583](https://github.com/vllm-project/vllm/pull/46583) | merged | [Rust Frontend] Introduce unified parser interface & combined parser | `rust/src/parser/src/tool/json/granite4.rs`, `rust/src/chat/src/output/default/reasoning.rs`, `rust/src/reasoning-parser/Cargo.toml` |
| 2026-06-25 | [#46584](https://github.com/vllm-project/vllm/pull/46584) | merged | [Rust Frontend] Make `ToolParserOutput` a seq of `ToolParserEvent` to preserve order | `rust/src/parser/src/tool/json/granite4.rs`, `vllm/tool_parsers/rust_tool_parser.py` |
| 2026-06-26 | [#46507](https://github.com/vllm-project/vllm/pull/46507) | merged | [Rust Frontend] [Perf] Make Granite4 string argument scanning incremental | `rust/src/parser/benches/granite4.rs`, `rust/src/parser/src/tool/json/granite4.rs` |
| 2026-06-29 | [#44589](https://github.com/vllm-project/vllm/pull/44589) | merged | Remove unnecessary `load_weights` methods | `vllm/model_executor/models/granite.py` |
| 2026-07-01 | [#46512](https://github.com/vllm-project/vllm/pull/46512) | merged | [Rust Frontend] Add error context in tool parser failures | `rust/src/parser/src/tool/json/granite4.rs` |
| 2026-07-01 | [#47031](https://github.com/vllm-project/vllm/pull/47031) | merged | [Bugfix] Fix GraniteMoeShared weight loading broken by #41184 | `vllm/model_executor/models/granitemoeshared.py` |
| 2026-07-06 | [#47550](https://github.com/vllm-project/vllm/pull/47550) | merged | [ROCm][CI][Bugfix] Fix flaky parallel tool-call streaming (test assertion + Mistral/Granite parsers) | `tests/tool_parsers/test_granite_tool_parser.py`, `vllm/tool_parsers/mistral_tool_parser.py`, `vllm/tool_parsers/granite_tool_parser.py` |
| 2026-07-11 | [#47867](https://github.com/vllm-project/vllm/pull/47867) | merged | Bump Transformers version to 5.13.1 | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-07-13 | [#48472](https://github.com/vllm-project/vllm/pull/48472) | merged | [CI] Add SPDX license header to Rust/Protobuf sources | `rust/src/parser/benches/granite4.rs`, `rust/src/parser/src/tool/json/granite4.rs`, `rust/src/chat/src/multimodal.rs` |
| 2026-07-31 | [#46516](https://github.com/vllm-project/vllm/pull/46516) | merged | Enable gfx1250 ROCm architecture | `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py`, `vllm/model_executor/layers/quantization/utils/fp8_utils.py` |
| 2026-07-31 | [#44941](https://github.com/vllm-project/vllm/pull/44941) | merged | [MoE Refactor] Rename FusedMoE to FusedMoEFactory | `vllm/model_executor/models/granitemoe.py` |
| 2026-08-13 | [#52092](https://github.com/vllm-project/vllm/pull/52092) | merged | [CPU] Ship triton-cpu wheel and fix several hardcoded pin_memory=True | `vllm/model_executor/models/granite_speech.py` |
| 2026-08-13 | [#52147](https://github.com/vllm-project/vllm/pull/52147) | merged | Standardise weight tying on `ParallelLMHead.tie_weights` | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite4_vision.py`, `vllm/model_executor/models/granitemoe.py` |
| 2026-08-15 | [#43107](https://github.com/vllm-project/vllm/pull/43107) | merged | [Core] Check for GPU CPU syncs during CI | `vllm/model_executor/models/granite_speech.py` |
| 2026-08-19 | [#52827](https://github.com/vllm-project/vllm/pull/52827) | merged | [MM] Keep more metadata tensors on CPU | `vllm/model_executor/models/granite4_vision.py` |
| 2026-08-19 | [#52706](https://github.com/vllm-project/vllm/pull/52706) | merged | [Model] Add GraniteSWA and GraniteMoeSWA via existing Granite | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2026-08-20 | [#51665](https://github.com/vllm-project/vllm/pull/51665) | merged | Fix weight tying | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2026-08-21 | [#53093](https://github.com/vllm-project/vllm/pull/53093) | merged | [MM] Remove text components from ProcessorInputs | `vllm/model_executor/models/granite_speech.py` |
| 2026-08-22 | [#53275](https://github.com/vllm-project/vllm/pull/53275) | merged | [MM] Simplify _apply_hf_processor_main | `vllm/model_executor/models/granite_speech.py` |
| 2026-08-25 | [#53616](https://github.com/vllm-project/vllm/pull/53616) | merged | [Mypy Fix] Mypy fix for "vllm/model_executor/models/[gG]" | `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granite4_vision.py` |
| 2026-08-28 | [#54079](https://github.com/vllm-project/vllm/pull/54079) | merged | [Mypy] Fix mypy typing for model interfaces and H/I models | `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-08-31 | [#54492](https://github.com/vllm-project/vllm/pull/54492) | merged | [Frontend] Move engine/protocol.py out openai folder | `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`, `tests/tool_parsers/test_granite4_tool_parser.py` |
| 2026-09-01 | [#54052](https://github.com/vllm-project/vllm/pull/54052) | merged | [Bugfix][Model] Fix GraniteMoeHybrid per-expert quantized weight loading | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-09-09 | [#55417](https://github.com/vllm-project/vllm/pull/55417) | merged | [Rust Frontend] Correctly parse whitespace framing in model output | `rust/src/parser/src/tool/json/granite4.rs`, `rust/src/parser/src/reasoning/delimited.rs`, `rust/src/parser/src/reasoning/tests.rs` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/granite_speech.py`, `vllm/reasoning/granite_reasoning_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py` |
| 2026-09-16 | [#53610](https://github.com/vllm-project/vllm/pull/53610) | merged | [MM] Further cleanup _apply_hf_processor_main | `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite_speech_plus.py` |
| 2026-09-16 | [#57212](https://github.com/vllm-project/vllm/pull/57212) | merged | [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings | `vllm/model_executor/models/granite_speech.py` |
| 2026-09-18 | [#57576](https://github.com/vllm-project/vllm/pull/57576) | merged | [Multimodal] Type dummy options per modality | `vllm/model_executor/models/granite_speech.py` |
| 2026-09-23 | [#58234](https://github.com/vllm-project/vllm/pull/58234) | merged | [MoE] Use GateLinear for all MoE models | `vllm/model_executor/models/granitemoe.py` |
| 2026-09-23 | [#49648](https://github.com/vllm-project/vllm/pull/49648) | merged | [Bugfix][Tool Parser] Migrate Granite to the streaming Parser Engine | `tests/tool_parsers/test_granite_tool_parser.py`, `vllm/tool_parsers/granite_engine_tool_parser.py`, `tests/parser/engine/test_granite.py` |
| 2026-09-24 | [#58550](https://github.com/vllm-project/vllm/pull/58550) | merged | [Chore] Use Transformers v5 names and drop redundant processor `use_fast` | `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech_plus.py` |
| 2026-09-25 | [#55957](https://github.com/vllm-project/vllm/pull/55957) | merged | [Feature][Frontend] Add granite_thinking_parser reasoning parser for Granite 4.2 | `tests/reasoning/test_granite_thinking_reasoning_parser.py`, `vllm/reasoning/granite_thinking_engine_reasoning_parser.py`, `vllm/parser/granite_thinking.py` |
| 2026-09-30 | [#55939](https://github.com/vllm-project/vllm/pull/55939) | merged | [MyPy][3/N] Fix MyPy errors in test groups (part 3) | `tests/reasoning/test_granite_thinking_reasoning_parser.py` |
| 2026-10-02 | [#59762](https://github.com/vllm-project/vllm/pull/59762) | merged | [Misc] Remove code paths for Transformers < 5.16.1 | `tests/models/language/generation/test_granite.py`, `vllm/model_executor/models/transformers/multimodal.py`, `vllm/tokenizers/registry.py` |
| 2026-10-05 | [#59975](https://github.com/vllm-project/vllm/pull/59975) | merged | [Bugfix] Fix Mamba page size AssertionError with spec decoding on GraniteMoeHybrid, FalconH1 and Zamba2 | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-10-06 | [#57329](https://github.com/vllm-project/vllm/pull/57329) | merged | [Feat][Mamba2] Enable internal prefill checkpoints | `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py`, `vllm/model_executor/layers/mamba/ops/ssd_checkpoint.py`, `vllm/model_executor/layers/mamba/mamba_mixer2.py` |
| 2026-10-09 | [#60623](https://github.com/vllm-project/vllm/pull/60623) | merged | [Chore] Remove vendored code made redundant by Transformers 5.16.1 | `vllm/model_executor/models/granite4_vision.py`, `vllm/transformers_utils/configs/granite4_vision.py`, `vllm/transformers_utils/processors/granite4_vision.py` |
| 2026-10-10 | [#60855](https://github.com/vllm-project/vllm/pull/60855) | merged | [Model] Support EAGLE3/DFlash aux hidden states for Granite | `vllm/model_executor/models/granite.py` |
| 2026-10-10 | [#60522](https://github.com/vllm-project/vllm/pull/60522) | merged | [Misc] mv chat_utils.py to renderers. | `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py` |
| 2026-10-13 | [#60043](https://github.com/vllm-project/vllm/pull/60043) | merged | [Core][Mamba] Remove leftovers of mamba_cache_mode="all" | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-10-14 | [#61110](https://github.com/vllm-project/vllm/pull/61110) | merged | [Model] Support EAGLE3/DFlash aux hidden states for GraniteMoe and GraniteMoeShared | `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml` |
| 2026-10-22 | [#62874](https://github.com/vllm-project/vllm/pull/62874) | merged | [Rust Frontend] Pass attributed deltas and the tokenizer to tool parsers | `rust/src/parser/src/tool/json/granite4.rs`, `rust/src/parser/benches/granite4.rs` |
| 2026-10-22 | [#63050](https://github.com/vllm-project/vllm/pull/63050) | merged | [Bugfix][Model] Load Granite Speech checkpoints saved by Transformers v5 | `vllm/model_executor/models/granite_speech.py` |
| 2026-10-26 | [#63569](https://github.com/vllm-project/vllm/pull/63569) | merged | [Tool Calling] Migrate llama3_json parser to parser engine | `vllm/parser/granite.py`, `tests/parser/engine/test_granite.py` |
| 2026-11-03 | [#65216](https://github.com/vllm-project/vllm/pull/65216) | merged | [Frontend] Add granite_toolcall_parser for Granite 4.2 tool calling | `tests/tool_parsers/test_granite_toolcall_parser.py`, `vllm/tool_parsers/granite_toolcall_parser.py`, `vllm/parser/granite_toolcall.py` |
| 2026-11-04 | [#65375](https://github.com/vllm-project/vllm/pull/65375) | merged | [Rust Frontend] Drop incomplete tool-call markup at the end of output like Python | `rust/src/parser/src/tool/json/granite4.rs` |
| 2026-11-05 | [#65412](https://github.com/vllm-project/vllm/pull/65412) | merged | [Bugfix] Granite4Vision: strip padding tiles for list pixel_values | `tests/models/multimodal/generation/test_granite4_vision.py`, `vllm/model_executor/models/granite4_vision.py` |
| 2026-11-06 | [#66029](https://github.com/vllm-project/vllm/pull/66029) | merged | [XPU] increase gpu_memory_utilization for test_granite4_vision.py | `tests/models/multimodal/generation/test_granite4_vision.py` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/parser/granite_thinking.py`, `vllm/parser/granite.py`, `vllm/parser/granite_toolcall.py` |
| 2026-11-09 | [#65818](https://github.com/vllm-project/vllm/pull/65818) | merged | [Bugfix] Fix Granite 4.1 Vision deepstack handoff between pipeline stages | `vllm/model_executor/models/granite4_vision.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-11 | [#66007](https://github.com/vllm-project/vllm/pull/66007) | merged | [Bugfix][Model] Fix GraniteMoeHybrid pipeline-parallel startup | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-11-12 | [#66348](https://github.com/vllm-project/vllm/pull/66348) | merged | [Bugfix] granite_20b_fc: render conversations that carry a system message | `examples/tool_chat_template_granite_20b_fc.jinja` |
| 2026-11-23 | [#67349](https://github.com/vllm-project/vllm/pull/67349) | merged | [Model][PP] Build input embeddings, final norms and LM heads only on the pipeline stages that use them | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-11-24 | [#66581](https://github.com/vllm-project/vllm/pull/66581) | merged | [Model] Add Granite Docling | `examples/generate/multimodal/granite_docling_density_router_online.py`, `vllm/model_executor/models/transformers/mtp.py`, `vllm/model_executor/models/registry.py` |
| 2026-12-03 | [#70858](https://github.com/vllm-project/vllm/pull/70858) | merged | [CI] Add pre-commit dead code check using unref | `vllm/model_executor/models/granite4_vision.py` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/model_executor/models/granite_speech.py` |
| 2026-12-07 | [#72173](https://github.com/vllm-project/vllm/pull/72173) | merged | [Rust Frontend] Select parsers through a `ModelRegistry` | `rust/src/parser/src/tool/json/granite4.rs`, `rust/src/parser/benches/granite4.rs`, `rust/src/chat/src/parser/reasoning/mod.rs` |
| 2026-12-07 | [#71856](https://github.com/vllm-project/vllm/pull/71856) | merged | [CI] Fix silently skipped Buildkite jobs and right-size mithril-h100-pool steps | `tests/evals/gsm8k/configs/humming/granite-3.1-3b-a800m-instruct-experts-int8-ROCm.yaml`, `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-rocm.yaml`, `vllm/model_executor/layers/attention/mla_attention.py` |
| 2026-12-09 | [#72824](https://github.com/vllm-project/vllm/pull/72824) | merged | [Doc] Granite Docling V2: released checkpoint names and MTP example | `examples/generate/multimodal/granite_docling_density_router_online.py` |
| 2026-12-10 | [#52962](https://github.com/vllm-project/vllm/pull/52962) | merged | [Mamba] Add INT8/FP8 Mamba2 SSM cache dtypes for FlashInfer ReplaySSM | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-12-11 | [#73017](https://github.com/vllm-project/vllm/pull/73017) | merged | [CI] Run the API server tests on both frontends from `tests/entrypoints/e2e` | `tests/entrypoints/e2e/tool_parsers/test_granite4_tool_parser.py`, `.buildkite/test_areas/entrypoints.yaml`, `.buildkite/intel_jobs/entrypoints_intel.yaml` |
| 2026-12-12 | [#50303](https://github.com/vllm-project/vllm/pull/50303) | merged | [Bugfix] Stop the Granite reasoning marker leaking into streamed reasoning | `tests/reasoning/test_granite_reasoning_parser.py`, `vllm/reasoning/granite_reasoning_parser.py` |
| 2026-12-12 | [#71719](https://github.com/vllm-project/vllm/pull/71719) | merged | [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters | `vllm/model_executor/models/granitemoehybrid.py` |
| 2026-12-17 | [#74859](https://github.com/vllm-project/vllm/pull/74859) | merged | [MM] Support mm_device_do_normalize for Granite 4 Vision | `vllm/model_executor/models/granite4_vision.py` |
| 2026-12-18 | [#74873](https://github.com/vllm-project/vllm/pull/74873) | merged | [Rust Frontend] Carry `DecodedText` through the tool and unified parsers | `rust/src/parser/src/tool/json/granite4.rs`, `rust/src/tokenizer/src/incremental/attribution.rs`, `rust/src/tokenizer/src/incremental/attribution/tests.rs` |
| 2026-12-19 | [#70083](https://github.com/vllm-project/vllm/pull/70083) | merged | [Security] Clear DeepStack scratch before preparing each batch | `vllm/model_executor/models/granite4_vision.py` |
| 2026-12-23 | [#74973](https://github.com/vllm-project/vllm/pull/74973) | merged | [MM][CG] Support ViT encoder CUDA Graph for Granite 4 Vision | `vllm/model_executor/models/granite4_vision.py` |

## Per-PR Diff Audit Cards

### PR #7436 - [Model] Adding Granite model.

- Link: https://github.com/vllm-project/vllm/pull/7436
- Status/date: merged / 2024-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `f8d60145b4d9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +792/-0, 802 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` added +543/-0 (543 lines); hunks: -0,0 +1,543; symbols: GraniteMLP, __init__, forward, GraniteAttention, touching `GraniteMLP, __init__, forward`; `vllm/transformers_utils/configs/granite.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: GraniteConfig, to, __init__, touching `GraniteConfig, to, __init__`; `tests/models/test_granite.py` added +49/-0 (49 lines); hunks: -0,0 +1,49; symbols: test_models, touching `test_models`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` added +543/-0 (543 lines); hunks: -0,0 +1,543; symbols: GraniteMLP, __init__, forward, GraniteAttention
  - `vllm/transformers_utils/configs/granite.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: GraniteConfig, to, __init__
  - `tests/models/test_granite.py` added +49/-0 (49 lines); hunks: -0,0 +1,49; symbols: test_models
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -0,0 +1,543 @@
+# coding=utf-8
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- vllm/transformers_utils/configs/granite.py
@@ -0,0 +1,199 @@
+# coding=utf-8
+# Copyright 2024 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
+# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
+# and OPT implementations in this library. It has been modified from its
+# original forms to accommodate minor architectural differences compared
diff -- tests/models/test_granite.py
@@ -0,0 +1,49 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` added +543/-0; `vllm/transformers_utils/configs/granite.py` added +199/-0
  - tests: `tests/models/test_granite.py` added +49/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #8544 - [Bugfix] Fix TP > 1 for new granite

- Link: https://github.com/vllm-project/vllm/pull/8544
- Status/date: merged / 2024-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `98f9713399bd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-1, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +2/-1 (3 lines); hunks: -428,7 +428,8 @@ def compute_logits(; symbols: compute_logits, sample, touching `compute_logits, sample`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +2/-1 (3 lines); hunks: -428,7 +428,8 @@ def compute_logits(; symbols: compute_logits, sample
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -428,7 +428,8 @@ def compute_logits(
-        logits /= self.config.logits_scaling
+        if logits is not None:
+            logits /= self.config.logits_scaling
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8837 - [Misc] Update config loading for Qwen2-VL and remove Granite

- Link: https://github.com/vllm-project/vllm/pull/8837
- Status/date: merged / 2024-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `4bb98f2190aa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +144/-224, 448 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/configs/granite.py` removed +0/-199 (199 lines); hunks: -1,199 +0,0; symbols: GraniteConfig, to, __init__, touching `GraniteConfig, to, __init__`; `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -25,6 +25,7; -48,7 +49,6.
- Code diff details:
  - `vllm/transformers_utils/configs/granite.py` removed +0/-199 (199 lines); hunks: -1,199 +0,0; symbols: GraniteConfig, to, __init__
  - `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -25,6 +25,7; -48,7 +49,6
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/configs/granite.py
@@ -1,199 +0,0 @@
-# coding=utf-8
-# Copyright 2024 EleutherAI and the HuggingFace Inc. team. All rights reserved.
-#
-# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
-# and OPT implementations in this library. It has been modified from its
-# original forms to accommodate minor architectural differences compared
diff -- vllm/model_executor/models/granite.py
@@ -25,6 +25,7 @@
+from transformers import GraniteConfig
@@ -48,7 +49,6 @@
-from vllm.transformers_utils.configs.granite import GraniteConfig
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/configs/granite.py` removed +0/-199; `vllm/model_executor/models/granite.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/configs/granite.py`, `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8206 - [Model] Adding Granite MoE.

- Link: https://github.com/vllm-project/vllm/pull/8206
- Status/date: merged / 2024-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `19f0d2579695`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +492/-3, 520 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` added +448/-0 (448 lines); hunks: -0,0 +1,448; symbols: GraniteMoeMoE, __init__, forward, GraniteMoeAttention, touching `GraniteMoeMoE, __init__, forward`; `tests/models/decoder_only/language/test_granitemoe.py` added +39/-0 (39 lines); hunks: -0,0 +1,39; symbols: test_models, touching `test_models`; `vllm/model_executor/models/granite.py` modified +4/-3 (7 lines); hunks: -404,9 +404,12 @@ def __init__(; -428,8 +431,6 @@ def compute_logits(; symbols: __init__, compute_logits, sample, touching `__init__, compute_logits, sample`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` added +448/-0 (448 lines); hunks: -0,0 +1,448; symbols: GraniteMoeMoE, __init__, forward, GraniteMoeAttention
  - `tests/models/decoder_only/language/test_granitemoe.py` added +39/-0 (39 lines); hunks: -0,0 +1,39; symbols: test_models
  - `vllm/model_executor/models/granite.py` modified +4/-3 (7 lines); hunks: -404,9 +404,12 @@ def __init__(; -428,8 +431,6 @@ def compute_logits(; symbols: __init__, compute_logits, sample
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -0,0 +1,448 @@
+# coding=utf-8
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- tests/models/decoder_only/language/test_granitemoe.py
@@ -0,0 +1,39 @@
+"""Compare the outputs of HF and vLLM for Granite models using greedy sampling.
+Run `pytest tests/models/test_granite.py`.
+"""
+import pytest
+from ...utils import check_logprobs_close
+MODELS = [
diff -- vllm/model_executor/models/granite.py
@@ -404,9 +404,12 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` added +448/-0; `vllm/model_executor/models/granite.py` modified +4/-3
  - tests: `tests/models/decoder_only/language/test_granitemoe.py` added +39/-0
- Risk and verification: The selected diff files include tests in `tests/models/decoder_only/language/test_granitemoe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7168 - [Models] Add remaining model PP support

- Link: https://github.com/vllm-project/vllm/pull/7168
- Status/date: merged / 2024-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `0f6d7a9a3479`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 69 files, +2583/-1342, 8557 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +4/-4 (8 lines); hunks: -51,7 +51,7; -311,13 +311,13 @@ def forward(; symbols: forward, GraniteForCausalLM, touching `forward, GraniteForCausalLM`; `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -46,7 +46,7; -307,7 +307,7 @@ def forward(; symbols: forward, GraniteMoeForCausalLM, touching `forward, GraniteMoeForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +4/-4 (8 lines); hunks: -51,7 +51,7; -311,13 +311,13 @@ def forward(; symbols: forward, GraniteForCausalLM
  - `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -46,7 +46,7; -307,7 +307,7 @@ def forward(; symbols: forward, GraniteMoeForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -51,7 +51,7 @@
-from .interfaces import SupportsLoRA
+from .interfaces import SupportsLoRA, SupportsPP
@@ -311,13 +311,13 @@ def forward(
+            hidden_states *= self.config.embedding_multiplier
-        hidden_states *= self.config.embedding_multiplier
@@ -337,7 +337,7 @@ def forward(
diff -- vllm/model_executor/models/granitemoe.py
@@ -46,7 +46,7 @@
-from .interfaces import SupportsLoRA
+from .interfaces import SupportsLoRA, SupportsPP
@@ -307,7 +307,7 @@ def forward(
-class GraniteMoeForCausalLM(nn.Module, SupportsLoRA):
+class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +4/-4; `vllm/model_executor/models/granitemoe.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9637 - [torch.compile] expanding support and fix allgather compilation

- Link: https://github.com/vllm-project/vllm/pull/9637
- Status/date: merged / 2024-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `ad6f78053ed3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +16/-1, 102 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +2/-0 (2 lines); hunks: -28,6 +28,7; -254,6 +255,7 @@ def forward(; symbols: forward, GraniteModel, __init__, touching `forward, GraniteModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +2/-0 (2 lines); hunks: -28,6 +28,7; -254,6 +255,7 @@ def forward(; symbols: forward, GraniteModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -28,6 +28,7 @@
+from vllm.compilation.decorators import support_torch_compile
@@ -254,6 +255,7 @@ def forward(
+@support_torch_compile
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9673 - [Model] add a lora module for granite 3.0 MoE models

- Link: https://github.com/vllm-project/vllm/pull/9673
- Status/date: merged / 2024-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `a6f37218619d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -324,6 +324,7 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Support...; symbols: GraniteMoeForCausalLM, touching `GraniteMoeForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -324,6 +324,7 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Support...; symbols: GraniteMoeForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -324,6 +324,7 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
+        "layer",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9642 - [Hardware][ROCM] using current_platform.is_rocm

- Link: https://github.com/vllm-project/vllm/pull/9642
- Status/date: merged / 2024-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `4e2d95e372ad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +162/-148, 1107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +2/-2 (4 lines); hunks: -49,8 +49,8; -534,7 +534,7 @@ def load_kv_cache_scales(self, quantization_param_path: str)...; symbols: load_kv_cache_scales, touching `load_kv_cache_scales`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +2/-2 (4 lines); hunks: -49,8 +49,8; -534,7 +534,7 @@ def load_kv_cache_scales(self, quantization_param_path: str)...; symbols: load_kv_cache_scales
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -49,8 +49,8 @@
+from vllm.platforms import current_platform
-from vllm.utils import is_hip
@@ -534,7 +534,7 @@ def load_kv_cache_scales(self, quantization_param_path: str) -> None:
-            if is_hip():
+            if current_platform.is_rocm():
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9632 - [torch.compile] support moe models

- Link: https://github.com/vllm-project/vllm/pull/9632
- Status/date: merged / 2024-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `32176fee733b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +217/-78, 605 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +2/-0 (2 lines); hunks: -28,6 +28,7; -244,6 +245,7 @@ def forward(; symbols: forward, GraniteMoeModel, __init__, touching `forward, GraniteMoeModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +2/-0 (2 lines); hunks: -28,6 +28,7; -244,6 +245,7 @@ def forward(; symbols: forward, GraniteMoeModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -28,6 +28,7 @@
+from vllm.compilation.decorators import support_torch_compile
@@ -244,6 +245,7 @@ def forward(
+@support_torch_compile
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8339 - [Model] tool calling support for ibm-granite/granite-20b-functioncalling

- Link: https://github.com/vllm-project/vllm/pull/8339
- Status/date: merged / 2024-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_granite_20b_fc.jinja`; associated commits `882a1ad0deb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +456/-28, 588 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/tool_chat_template_granite_20b_fc.jinja` added +130/-0 (130 lines); hunks: -0,0 +1,130; `vllm/entrypoints/openai/tool_parsers/granite_20b_fc_tool_parser.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: Granite20bFCToolParser, __init__, extract_tool_calls, extract_tool_calls_streaming, touching `Granite20bFCToolParser, __init__, extract_tool_calls`; `vllm/entrypoints/openai/tool_parsers/utils.py` modified +35/-1 (36 lines); hunks: -1,3 +1,11; -72,7 +80,7 @@ def extract_intermediate_diff(curr: str, old: str) -> str:; symbols: find_common_prefix, extract_intermediate_diff, find_all_indices, touching `find_common_prefix, extract_intermediate_diff, find_all_indices`; `vllm/entrypoints/openai/tool_parsers/llama_tool_parser.py` modified +4/-23 (27 lines); hunks: -1,6 +1,6; -14,34 +14,15; symbols: partial_json_loads, is_complete_json, Llama3JsonToolParser, touching `partial_json_loads, is_complete_json, Llama3JsonToolParser`.
- Code diff details:
  - `examples/tool_chat_template_granite_20b_fc.jinja` added +130/-0 (130 lines); hunks: -0,0 +1,130
  - `vllm/entrypoints/openai/tool_parsers/granite_20b_fc_tool_parser.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: Granite20bFCToolParser, __init__, extract_tool_calls, extract_tool_calls_streaming
  - `vllm/entrypoints/openai/tool_parsers/utils.py` modified +35/-1 (36 lines); hunks: -1,3 +1,11; -72,7 +80,7 @@ def extract_intermediate_diff(curr: str, old: str) -> str:; symbols: find_common_prefix, extract_intermediate_diff, find_all_indices
  - `vllm/entrypoints/openai/tool_parsers/llama_tool_parser.py` modified +4/-23 (27 lines); hunks: -1,6 +1,6; -14,34 +14,15; symbols: partial_json_loads, is_complete_json, Llama3JsonToolParser
  - `vllm/entrypoints/openai/tool_parsers/__init__.py` modified +4/-3 (7 lines); hunks: -1,12 +1,13
- Key code excerpts:

```diff
diff -- examples/tool_chat_template_granite_20b_fc.jinja
@@ -0,0 +1,130 @@
+{%- macro json_to_python_type(json_spec) %}
+    {%- set basic_type_map = {
+    "string": "str",
+    "number": "float",
+    "integer": "int",
+    "boolean": "bool"
diff -- vllm/entrypoints/openai/tool_parsers/granite_20b_fc_tool_parser.py
@@ -0,0 +1,251 @@
+import json
+import re
+from json import JSONDecoder
+from typing import Dict, Sequence, Union
+import partial_json_parser
+from partial_json_parser.core.options import Allow
diff -- vllm/entrypoints/openai/tool_parsers/utils.py
@@ -1,3 +1,11 @@
```

- Extracted files (not manually reviewed):
  - docs: `examples/tool_chat_template_granite_20b_fc.jinja` added +130/-0
  - runtime: `vllm/entrypoints/openai/tool_parsers/granite_20b_fc_tool_parser.py` added +251/-0; `vllm/entrypoints/openai/tool_parsers/utils.py` modified +35/-1; `vllm/entrypoints/openai/tool_parsers/llama_tool_parser.py` modified +4/-23; `vllm/entrypoints/openai/tool_parsers/__init__.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `vllm/entrypoints/openai/tool_parsers/granite_20b_fc_tool_parser.py`, `vllm/entrypoints/openai/tool_parsers/utils.py`, `vllm/entrypoints/openai/tool_parsers/llama_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8464 - [CI/Build] drop support for Python 3.8 EOL

- Link: https://github.com/vllm-project/vllm/pull/8464
- Status/date: merged / 2024-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `21063c11c7d3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 115 files, +240/-322, 1657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3; `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3
  - `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -1,4 +1,3
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -1,4 +1,3 @@
-# coding=utf-8
diff -- vllm/model_executor/models/granitemoe.py
@@ -1,4 +1,3 @@
-# coding=utf-8
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-1; `vllm/model_executor/models/granitemoe.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9888 - [V1] Make v1 more testable

- Link: https://github.com/vllm-project/vllm/pull/9888
- Status/date: merged / 2024-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `d58268c56a8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 75 files, +243/-165, 1509 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +2/-2 (4 lines); hunks: -42,7 +42,7; -411,7 +411,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -39,7 +39,7; -371,7 +371,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +2/-2 (4 lines); hunks: -42,7 +42,7; -411,7 +411,7 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -39,7 +39,7; -371,7 +371,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -42,7 +42,7 @@
-from vllm.model_executor.layers.sampler import Sampler, SamplerOutput
+from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -411,7 +411,7 @@ def __init__(
-            self.sampler = Sampler()
+            self.sampler = get_sampler()
diff -- vllm/model_executor/models/granitemoe.py
@@ -39,7 +39,7 @@
-from vllm.model_executor.layers.sampler import Sampler, SamplerOutput
+from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -371,7 +371,7 @@ def __init__(
-        self.sampler = Sampler()
+        self.sampler = get_sampler()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +2/-2; `vllm/model_executor/models/granitemoe.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9027 - [Frontend] Tool calling parser for Granite 3.0 models

- Link: https://github.com/vllm-project/vllm/pull/9027
- Status/date: merged / 2024-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_granite.jinja`; associated commits `ae62fd17c002`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +314/-33, 429 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/tool_chat_template_granite.jinja` added +40/-0 (40 lines); hunks: -0,0 +1,40; `vllm/entrypoints/openai/tool_parsers/granite_tool_parser.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: GraniteToolParser, __init__, extract_tool_calls, extract_tool_calls_streaming, touching `GraniteToolParser, __init__, extract_tool_calls`; `vllm/entrypoints/openai/tool_parsers/__init__.py` modified +3/-2 (5 lines); hunks: -1,5 +1,6; -8,6 +9,6.
- Code diff details:
  - `examples/tool_chat_template_granite.jinja` added +40/-0 (40 lines); hunks: -0,0 +1,40
  - `vllm/entrypoints/openai/tool_parsers/granite_tool_parser.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: GraniteToolParser, __init__, extract_tool_calls, extract_tool_calls_streaming
  - `vllm/entrypoints/openai/tool_parsers/__init__.py` modified +3/-2 (5 lines); hunks: -1,5 +1,6; -8,6 +9,6
- Key code excerpts:

```diff
diff -- examples/tool_chat_template_granite.jinja
@@ -0,0 +1,40 @@
+{%- if tools %}
+    {{- '<|start_of_role|>available_tools<|end_of_role|>
+' }}
+    {%- for tool in tools %}
+    {{- tool | tojson(indent=4) }}
+    {%- if not loop.last %}
diff -- vllm/entrypoints/openai/tool_parsers/granite_tool_parser.py
@@ -0,0 +1,215 @@
+import json
+from typing import Dict, Sequence, Union
+import partial_json_parser
+from partial_json_parser.core.options import Allow
+from vllm.entrypoints.openai.protocol import (ChatCompletionRequest,
+                                              DeltaFunctionCall, DeltaMessage,
diff -- vllm/entrypoints/openai/tool_parsers/__init__.py
@@ -1,5 +1,6 @@
```

- Extracted files (not manually reviewed):
  - docs: `examples/tool_chat_template_granite.jinja` added +40/-0
  - runtime: `vllm/entrypoints/openai/tool_parsers/granite_tool_parser.py` added +215/-0; `vllm/entrypoints/openai/tool_parsers/__init__.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/entrypoints/openai/tool_parsers/granite_tool_parser.py`, `vllm/entrypoints/openai/tool_parsers/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9983 - [5/N] pass the whole config to model

- Link: https://github.com/vllm-project/vllm/pull/9983
- Status/date: merged / 2024-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `1a95f10ee7d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 75 files, +583/-654, 2736 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +7/-5 (12 lines); hunks: -28,7 +28,7; -372,12 +372,14 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, Supports...; symbols: GraniteForCausalLM, __init__, touching `GraniteForCausalLM, __init__`; `vllm/model_executor/models/granitemoe.py` modified +7/-5 (12 lines); hunks: -28,7 +28,7; -335,12 +335,14 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Suppo...; symbols: GraniteMoeForCausalLM, __init__, touching `GraniteMoeForCausalLM, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +7/-5 (12 lines); hunks: -28,7 +28,7; -372,12 +372,14 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, Supports...; symbols: GraniteForCausalLM, __init__
  - `vllm/model_executor/models/granitemoe.py` modified +7/-5 (12 lines); hunks: -28,7 +28,7; -335,12 +335,14 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Suppo...; symbols: GraniteMoeForCausalLM, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -28,7 +28,7 @@
-from vllm.config import CacheConfig, LoRAConfig
+from vllm.config import CacheConfig, LoRAConfig, VllmConfig
@@ -372,12 +372,14 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-        config: GraniteConfig,
-        cache_config: Optional[CacheConfig] = None,
-        quant_config: Optional[QuantizationConfig] = None,
diff -- vllm/model_executor/models/granitemoe.py
@@ -28,7 +28,7 @@
-from vllm.config import CacheConfig, LoRAConfig
+from vllm.config import CacheConfig, LoRAConfig, VllmConfig
@@ -335,12 +335,14 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-        config: GraniteMoeConfig,
-        cache_config: Optional[CacheConfig] = None,
-        quant_config: Optional[QuantizationConfig] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +7/-5; `vllm/model_executor/models/granitemoe.py` modified +7/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10205 - [6/N] pass whole config to inner model

- Link: https://github.com/vllm-project/vllm/pull/10205
- Status/date: merged / 2024-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `f89d18ff74e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 69 files, +681/-963, 3644 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +13/-21 (34 lines); hunks: -28,7 +28,7; -52,7 +52,8; symbols: GraniteMLP, forward, GraniteModel, __init__, touching `GraniteMLP, forward, GraniteModel`; `vllm/model_executor/models/granitemoe.py` modified +12/-21 (33 lines); hunks: -28,7 +28,7; -47,7 +47,7; symbols: GraniteMoeMoE, forward, GraniteMoeModel, __init__, touching `GraniteMoeMoE, forward, GraniteMoeModel`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +13/-21 (34 lines); hunks: -28,7 +28,7; -52,7 +52,8; symbols: GraniteMLP, forward, GraniteModel, __init__
  - `vllm/model_executor/models/granitemoe.py` modified +12/-21 (33 lines); hunks: -28,7 +28,7; -47,7 +47,7; symbols: GraniteMoeMoE, forward, GraniteMoeModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -28,7 +28,7 @@
-from vllm.config import CacheConfig, LoRAConfig, VllmConfig
+from vllm.config import CacheConfig, VllmConfig
@@ -52,7 +52,8 @@
-from .utils import PPMissingLayer, is_pp_missing_parameter, make_layers
+from .utils import (PPMissingLayer, is_pp_missing_parameter, make_layers,
+                    maybe_prefix)
diff -- vllm/model_executor/models/granitemoe.py
@@ -28,7 +28,7 @@
-from vllm.config import CacheConfig, LoRAConfig, VllmConfig
+from vllm.config import CacheConfig, VllmConfig
@@ -47,7 +47,7 @@
-from .utils import make_layers
+from .utils import make_layers, maybe_prefix
@@ -247,15 +247,14 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +13/-21; `vllm/model_executor/models/granitemoe.py` modified +12/-21
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10374 - [V1] Refactor model executable interface for all text-only language models

- Link: https://github.com/vllm-project/vllm/pull/10374
- Status/date: merged / 2024-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `643ecf7b11a3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +483/-90, 1777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +14/-2 (16 lines); hunks: -277,16 +277,23 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -366,16 +373,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_input_embeddings, forward, touching `__init__, get_input_embeddings, forward`; `vllm/model_executor/models/granite.py` modified +6/-1 (7 lines); hunks: -409,16 +409,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_input_embeddings, forward, compute_logits, touching `__init__, get_input_embeddings, forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +14/-2 (16 lines); hunks: -277,16 +277,23 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -366,16 +373,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_input_embeddings, forward
  - `vllm/model_executor/models/granite.py` modified +6/-1 (7 lines); hunks: -409,16 +409,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_input_embeddings, forward, compute_logits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -277,16 +277,23 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        return self.embed_tokens(input_ids)
+        inputs_embeds: Optional[torch.Tensor] = None,
-            hidden_states = self.embed_tokens(input_ids)
+            if inputs_embeds is not None:
+                hidden_states = inputs_embeds
diff -- vllm/model_executor/models/granite.py
@@ -409,16 +409,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        return self.model.get_input_embeddings(input_ids)
+        inputs_embeds: Optional[torch.Tensor] = None,
-                                  attn_metadata, intermediate_tensors)
+                                  attn_metadata, intermediate_tensors,
+                                  inputs_embeds)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +14/-2; `vllm/model_executor/models/granite.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10327 - [Misc] Add uninitialized params tracking for `AutoWeightsLoader`

- Link: https://github.com/vllm-project/vllm/pull/10327
- Status/date: merged / 2024-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `c4e464333eac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +454/-185, 2342 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +7/-2 (9 lines); hunks: -20,7 +20,7; -450,7 +450,8 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights, touching `make_empty_intermediate_tensors, load_weights`; `vllm/model_executor/models/granitemoe.py` modified +5/-3 (8 lines); hunks: -20,7 +20,7; -407,7 +407,8 @@ def sample(; symbols: sample, load_weights, touching `sample, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +7/-2 (9 lines); hunks: -20,7 +20,7; -450,7 +450,8 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights
  - `vllm/model_executor/models/granitemoe.py` modified +5/-3 (8 lines); hunks: -20,7 +20,7; -407,7 +407,8 @@ def sample(; symbols: sample, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -20,7 +20,7 @@
-from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
+from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
@@ -450,7 +450,8 @@ def make_empty_intermediate_tensors(
-    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+    def load_weights(self, weights: Iterable[Tuple[str,
+                                                   torch.Tensor]]) -> Set[str]:
diff -- vllm/model_executor/models/granitemoe.py
@@ -20,7 +20,7 @@
-from typing import Iterable, List, Optional, Tuple
+from typing import Iterable, List, Optional, Set, Tuple
@@ -407,7 +407,8 @@ def sample(
-    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+    def load_weights(self, weights: Iterable[Tuple[str,
+                                                   torch.Tensor]]) -> Set[str]:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +7/-2; `vllm/model_executor/models/granitemoe.py` modified +5/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10452 - Change granite chat template to keep json list formatting for tool calls

- Link: https://github.com/vllm-project/vllm/pull/10452
- Status/date: merged / 2024-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_granite.jinja`; associated commits `a324d3a1a74a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-5, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/tool_chat_template_granite.jinja` modified +1/-5 (6 lines); hunks: -21,11 +21,7.
- Code diff details:
  - `examples/tool_chat_template_granite.jinja` modified +1/-5 (6 lines); hunks: -21,11 +21,7
- Key code excerpts:

```diff
diff -- examples/tool_chat_template_granite.jinja
@@ -21,11 +21,7 @@
-    {{- '<|start_of_role|>assistant<|end_of_role|>' }}
-        {% for tc in message.tool_calls %}
-            {{- '<|tool_call|> ' + {'name': tc.function.name, 'arguments': tc.function.arguments}|tojson  }}
-        {% endfor %}
-    {{- '<|end_of_text|>
+    {{- '<|start_of_role|>assistant<|end_of_role|><|tool_call|>' + message.tool_calls|map(attribute='function')|list|tojson(indent=4) + '<|end_of_text|>
```

- Extracted files (not manually reviewed):
  - docs: `examples/tool_chat_template_granite.jinja` modified +1/-5
- Risk and verification: The matched documentation or recipe is in `examples/tool_chat_template_granite.jinja`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #10558 - [torch.compile] support all attention backends

- Link: https://github.com/vllm-project/vllm/pull/10558
- Status/date: merged / 2024-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `eebad39f2656`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +879/-651, 3470 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +2/-1 (3 lines); hunks: -161,7 +161,8 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `vllm/model_executor/models/granitemoe.py` modified +2/-1 (3 lines); hunks: -164,7 +164,8 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +2/-1 (3 lines); hunks: -161,7 +161,8 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/granitemoe.py` modified +2/-1 (3 lines); hunks: -164,7 +164,8 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -161,7 +161,8 @@ def __init__(
-                              quant_config=quant_config)
+                              quant_config=quant_config,
+                              prefix=f"{prefix}.attn")
diff -- vllm/model_executor/models/granitemoe.py
@@ -164,7 +164,8 @@ def __init__(
-                              quant_config=quant_config)
+                              quant_config=quant_config,
+                              prefix=f"{prefix}.attn")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +2/-1; `vllm/model_executor/models/granitemoe.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10975 - [Doc] Explicitly state that PP isn't compatible with speculative decoding yet

- Link: https://github.com/vllm-project/vllm/pull/10975
- Status/date: merged / 2024-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `c889d5888bf6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +32/-9, 116 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +3/-2 (5 lines); hunks: -400,16 +400,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_input_embeddings, touching `__init__, get_input_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +3/-2 (5 lines); hunks: -400,16 +400,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_input_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -400,16 +400,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            self.sampler = get_sampler()
+        self.sampler = get_sampler()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11688 - [Bugfix] Change kv scaling factor by param json on nvidia gpu

- Link: https://github.com/vllm-project/vllm/pull/11688
- Status/date: merged / 2025-01-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `187e32997cdc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +14/-9, 58 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +3/-2 (5 lines); hunks: -545,8 +545,9 @@ def load_kv_cache_scales(self, quantization_param_path: str)...; symbols: load_kv_cache_scales, touching `load_kv_cache_scales`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +3/-2 (5 lines); hunks: -545,8 +545,9 @@ def load_kv_cache_scales(self, quantization_param_path: str)...; symbols: load_kv_cache_scales
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -545,8 +545,9 @@ def load_kv_cache_scales(self, quantization_param_path: str) -> None:
-            if hasattr(layer_self_attn, "kv_scale"):
-                layer_self_attn.attn._kv_scale = scaling_factor
+            if hasattr(layer_self_attn.attn, "_k_scale"):
+                layer_self_attn.attn._k_scale = scaling_factor
+                layer_self_attn.attn._v_scale = scaling_factor
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11924 - [Misc] Merge bitsandbytes_stacked_params_mapping and packed_modules_mapping

- Link: https://github.com/vllm-project/vllm/pull/11924
- Status/date: merged / 2025-01-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `a3a3ee4e6feb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +49/-200, 454 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-8 (8 lines); hunks: -362,14 +362,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: GraniteForCausalLM, __init__, touching `GraniteForCausalLM, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-8 (8 lines); hunks: -362,14 +362,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: GraniteForCausalLM, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -362,14 +362,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-    bitsandbytes_stacked_params_mapping = {
-        # shard_name, weight_name, index
-        "q_proj": ("qkv_proj", 0),
-        "k_proj": ("qkv_proj", 1),
-        "v_proj": ("qkv_proj", 2),
-        "gate_proj": ("gate_up_proj", 0),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10765 - [Misc][Quark] Upstream Quark format to VLLM

- Link: https://github.com/vllm-project/vllm/pull/10765
- Status/date: merged / 2025-01-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `de0526f668d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +1264/-70, 1679 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +7/-5 (12 lines); hunks: -39,8 +39,6; -371,6 +369,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_weights, touching `__init__, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +7/-5 (12 lines); hunks: -39,8 +39,6; -371,6 +369,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -39,8 +39,6 @@
-from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
-    get_compressed_tensors_cache_scale)
@@ -371,6 +369,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.quant_config = quant_config
@@ -474,12 +473,15 @@ def load_weights(self, weights: Iterable[Tuple[str,
-            if scale_name := get_compressed_tensors_cache_scale(name):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +7/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12089 - Various cosmetic/comment fixes

- Link: https://github.com/vllm-project/vllm/pull/12089
- Status/date: merged / 2025-01-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `9aa1519f089e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +16/-29, 151 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-2 (3 lines); hunks: -475,8 +475,7 @@ def load_weights(self, weights: Iterable[Tuple[str,; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-2 (3 lines); hunks: -475,8 +475,7 @@ def load_weights(self, weights: Iterable[Tuple[str,; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -475,8 +475,7 @@ def load_weights(self, weights: Iterable[Tuple[str,
-                # Loading kv cache scales for quark and
-                # compressed-tensors quantization
+                # Loading kv cache quantization scales
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11906 - [FP8][Kernel] Dynamic kv cache scaling factors computation

- Link: https://github.com/vllm-project/vllm/pull/11906
- Status/date: merged / 2025-01-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `e97f802b2d74`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 60 files, +276/-1365, 2860 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +2/-30 (32 lines); hunks: -29,8 +29,7; -44,9 +43,8; symbols: load_weights, load_kv_cache_scales, touching `load_weights, load_kv_cache_scales`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +2/-30 (32 lines); hunks: -29,8 +29,7; -44,9 +43,8; symbols: load_weights, load_kv_cache_scales
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -29,8 +29,7 @@
-from vllm.distributed import (get_pp_group, get_tensor_model_parallel_rank,
-                              get_tensor_model_parallel_world_size)
+from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
@@ -44,9 +43,8 @@
-    default_weight_loader, kv_cache_scales_loader, maybe_remap_kv_scale_name)
+    default_weight_loader, maybe_remap_kv_scale_name)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +2/-30
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12446 - [Bugfix] Fix Granite 3.0 MoE model loading

- Link: https://github.com/vllm-project/vllm/pull/12446
- Status/date: merged / 2025-01-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `5204ff5c3fee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -348,6 +348,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -348,6 +348,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -348,6 +348,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.quant_config = quant_config  # Required by MixtralForCausalLM
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12475 - Update `pre-commit` hooks

- Link: https://github.com/vllm-project/vllm/pull/12475
- Status/date: merged / 2025-01-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `823ab7963308`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 64 files, +322/-288, 1422 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +3/-3 (6 lines); hunks: -429,10 +429,10 @@ def load_weights(self, weights: Iterable[Tuple[str,; -442,7 +442,7 @@ def load_weights(self, weights: Iterable[Tuple[str,; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +3/-3 (6 lines); hunks: -429,10 +429,10 @@ def load_weights(self, weights: Iterable[Tuple[str,; -442,7 +442,7 @@ def load_weights(self, weights: Iterable[Tuple[str,; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -429,10 +429,10 @@ def load_weights(self, weights: Iterable[Tuple[str,
-                        ".block_sparse_moe.experts.%d.w1.weight" % e)
+                        f".block_sparse_moe.experts.{e}.w1.weight")
-                        ".block_sparse_moe.experts.%d.w3.weight" % e)
+                        f".block_sparse_moe.experts.{e}.w3.weight")
@@ -442,7 +442,7 @@ def load_weights(self, weights: Iterable[Tuple[str,
-                        ".block_sparse_moe.experts.%d.w2.weight" % e)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12628 - [Misc] Add SPDX-License-Identifier headers to python source files

- Link: https://github.com/vllm-project/vllm/pull/12628
- Status/date: merged / 2025-02-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `e489ad7a210f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1012 files, +1884/-2, 5942 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5; `vllm/model_executor/models/granitemoe.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5; `tests/models/decoder_only/language/test_granite.py` modified +1/-0 (1 lines); hunks: -1,3 +1,4.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
  - `vllm/model_executor/models/granitemoe.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
  - `tests/models/decoder_only/language/test_granite.py` modified +1/-0 (1 lines); hunks: -1,3 +1,4
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -1,3 +1,5 @@
+# SPDX-License-Identifier: Apache-2.0
diff -- vllm/model_executor/models/granitemoe.py
@@ -1,3 +1,5 @@
+# SPDX-License-Identifier: Apache-2.0
diff -- tests/models/decoder_only/language/test_granite.py
@@ -1,3 +1,4 @@
+# SPDX-License-Identifier: Apache-2.0
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +2/-0; `vllm/model_executor/models/granitemoe.py` modified +2/-0
  - tests: `tests/models/decoder_only/language/test_granite.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/decoder_only/language/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #13166 - [Misc] Reduce LoRA-related static variable

- Link: https://github.com/vllm-project/vllm/pull/13166
- Status/date: merged / 2025-02-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `105b8ce4c040`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +120/-395, 1006 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +0/-7 (7 lines); hunks: -329,13 +329,6 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Suppor...; symbols: GraniteMoeForCausalLM, touching `GraniteMoeForCausalLM`; `vllm/model_executor/models/granite.py` modified +0/-4 (4 lines); hunks: -351,10 +351,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: GraniteForCausalLM, touching `GraniteForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +0/-7 (7 lines); hunks: -329,13 +329,6 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Suppor...; symbols: GraniteMoeForCausalLM
  - `vllm/model_executor/models/granite.py` modified +0/-4 (4 lines); hunks: -351,10 +351,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: GraniteForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -329,13 +329,6 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-    supported_lora_modules = [
-        "qkv_proj",
-        "o_proj",
-        "embed_tokens",
-        "lm_head",
-        "layer",
diff -- vllm/model_executor/models/granite.py
@@ -351,10 +351,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-    supported_lora_modules = [
-        "qkv_proj", "o_proj", "gate_up_proj", "down_proj", "embed_tokens",
-        "lm_head"
-    ]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +0/-7; `vllm/model_executor/models/granite.py` modified +0/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13555 - Remove unused kwargs from model definitions

- Link: https://github.com/vllm-project/vllm/pull/13555
- Status/date: merged / 2025-02-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `cdc1fa12eb1b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 104 files, +436/-1654, 7114 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +6/-23 (29 lines); hunks: -22,13 +22,13; -166,13 +166,11 @@ def forward(; symbols: forward, touching `forward`; `vllm/model_executor/models/granitemoe.py` modified +6/-20 (26 lines); hunks: -22,13 +22,13; -173,13 +173,11 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +6/-23 (29 lines); hunks: -22,13 +22,13; -166,13 +166,11 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/granitemoe.py` modified +6/-20 (26 lines); hunks: -22,13 +22,13; -173,13 +173,11 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -22,13 +22,13 @@
-from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
+from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union
-from vllm.attention import Attention, AttentionMetadata
+from vllm.attention import Attention
@@ -166,13 +166,11 @@ def forward(
-        kv_cache: torch.Tensor,
diff -- vllm/model_executor/models/granitemoe.py
@@ -22,13 +22,13 @@
-from typing import Iterable, List, Optional, Set, Tuple
+from typing import Iterable, Optional, Set, Tuple
-from vllm.attention import Attention, AttentionMetadata
+from vllm.attention import Attention
@@ -173,13 +173,11 @@ def forward(
-        kv_cache: torch.Tensor,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +6/-23; `vllm/model_executor/models/granitemoe.py` modified +6/-20
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13313 - [Model] Add support for GraniteMoeShared models

- Link: https://github.com/vllm-project/vllm/pull/13313
- Status/date: merged / 2025-03-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoeshared.py`; associated commits `c060b7140854`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +351/-0, 373 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoeshared.py` added +343/-0 (343 lines); hunks: -0,0 +1,343; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeSharedDecoderLayer, touching `GraniteMoeSharedMLP, __init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoeshared.py` added +343/-0 (343 lines); hunks: -0,0 +1,343; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeSharedDecoderLayer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -0,0 +1,343 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Inference-only GraniteMoeShared model.
+The architecture is the same as granitemoe but with the addition of shared
+experts.
+"""
+from typing import Iterable, Optional, Set, Tuple
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoeshared.py` added +343/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13240 - Clean up unused padding_idx variables across many model definitions

- Link: https://github.com/vllm-project/vllm/pull/13240
- Status/date: merged / 2025-03-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `4f5b059f146a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1/-35, 255 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -260,7 +260,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -252,7 +252,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -260,7 +260,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -252,7 +252,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -260,7 +260,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.padding_idx = config.pad_token_id
diff -- vllm/model_executor/models/granitemoe.py
@@ -252,7 +252,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.padding_idx = config.pad_token_id
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-1; `vllm/model_executor/models/granitemoe.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14428 - [Refactor][Frontend] Keep all logic about reasoning into one class

- Link: https://github.com/vllm-project/vllm/pull/14428
- Status/date: merged / 2025-03-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_granite_reasoning_parser.py`, `vllm/reasoning/granite_reasoning_parser.py`; associated commits `32b14baf8a1f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +171/-200, 797 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/reasoning/test_granite_reasoning_parser.py` renamed +2/-4 (6 lines); hunks: -2,10 +2,8; `vllm/reasoning/granite_reasoning_parser.py` renamed +1/-2 (3 lines); hunks: -8,9 +8,8.
- Code diff details:
  - `tests/reasoning/test_granite_reasoning_parser.py` renamed +2/-4 (6 lines); hunks: -2,10 +2,8
  - `vllm/reasoning/granite_reasoning_parser.py` renamed +1/-2 (3 lines); hunks: -8,9 +8,8
- Key code excerpts:

```diff
diff -- tests/reasoning/test_granite_reasoning_parser.py
@@ -2,10 +2,8 @@
-from tests.entrypoints.openai.reasoning_parsers.utils import (
-    DeltaMessage, run_reasoning_extraction)
-from vllm.entrypoints.openai.reasoning_parsers import (ReasoningParser,
-                                                       ReasoningParserManager)
+from tests.reasoning.utils import DeltaMessage, run_reasoning_extraction
+from vllm.reasoning import ReasoningParser, ReasoningParserManager
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -8,9 +8,8 @@
-from vllm.entrypoints.openai.reasoning_parsers.abs_reasoning_parsers import (
-    ReasoningParser, ReasoningParserManager)
+from vllm.reasoning import ReasoningParser, ReasoningParserManager
```

- Extracted files (not manually reviewed):
  - tests: `tests/reasoning/test_granite_reasoning_parser.py` renamed +2/-4
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` renamed +1/-2
- Risk and verification: The selected diff files include tests in `tests/reasoning/test_granite_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16314 - [BugFix] fix some typos found by typos.

- Link: https://github.com/vllm-project/vllm/pull/16314
- Status/date: merged / 2025-04-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`; associated commits `04149cce2775`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +33/-33, 247 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -60,7 +60,7 @@ def extract_reasoning_content(; symbols: extract_reasoning_content, touching `extract_reasoning_content`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -60,7 +60,7 @@ def extract_reasoning_content(; symbols: extract_reasoning_content
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -60,7 +60,7 @@ def extract_reasoning_content(
-            request (ChatCompletionReqest): Request being processed.
+            request (ChatCompletionRequest): Request being processed.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16325 - [Model] use AutoWeightsLoader for granite, granitemoe, granitemoeshared, grok1, mixtral

- Link: https://github.com/vllm-project/vllm/pull/16325
- Status/date: merged / 2025-04-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `a564797151a0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +353/-323, 836 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +76/-69 (145 lines); hunks: -50,8 +50,8; -260,6 +260,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: GraniteMLP, __init__, forward, load_weights, touching `GraniteMLP, __init__, forward`; `vllm/model_executor/models/granitemoe.py` modified +43/-36 (79 lines); hunks: -49,7 +49,7; -252,6 +252,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: GraniteMoeMoE, __init__, forward, load_weights, touching `GraniteMoeMoE, __init__, forward`; `vllm/model_executor/models/granitemoeshared.py` modified +43/-36 (79 lines); hunks: -29,7 +29,7; -152,6 +152,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: GraniteMoeSharedMLP, __init__, forward, load_weights, touching `GraniteMoeSharedMLP, __init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +76/-69 (145 lines); hunks: -50,8 +50,8; -260,6 +260,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: GraniteMLP, __init__, forward, load_weights
  - `vllm/model_executor/models/granitemoe.py` modified +43/-36 (79 lines); hunks: -49,7 +49,7; -252,6 +252,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: GraniteMoeMoE, __init__, forward, load_weights
  - `vllm/model_executor/models/granitemoeshared.py` modified +43/-36 (79 lines); hunks: -29,7 +29,7; -152,6 +152,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: GraniteMoeSharedMLP, __init__, forward, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -50,8 +50,8 @@
-from .utils import (PPMissingLayer, is_pp_missing_parameter, make_layers,
-                    maybe_prefix)
+from .utils import (AutoWeightsLoader, PPMissingLayer, is_pp_missing_parameter,
+                    make_layers, maybe_prefix)
@@ -260,6 +260,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.quant_config = quant_config
diff -- vllm/model_executor/models/granitemoe.py
@@ -49,7 +49,7 @@
-from .utils import make_layers, maybe_prefix
+from .utils import AutoWeightsLoader, make_layers, maybe_prefix
@@ -252,6 +252,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.config = config
+        self.quant_config = quant_config  # Required by MixtralModel
@@ -304,6 +306,40 @@ def forward(
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -29,7 +29,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +76/-69; `vllm/model_executor/models/granitemoe.py` modified +43/-36; `vllm/model_executor/models/granitemoeshared.py` modified +43/-36
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17084 - [Chore] Remove Sampler from Model Code

- Link: https://github.com/vllm-project/vllm/pull/17084
- Status/date: merged / 2025-04-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `b411418ff090`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 103 files, +48/-1099, 3452 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-11 (11 lines); hunks: -41,7 +41,6; -441,8 +440,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, compute_logits, sample, touching `__init__, get_input_embeddings, compute_logits`; `vllm/model_executor/models/granitemoe.py` modified +0/-11 (11 lines); hunks: -41,7 +41,6; -391,8 +390,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, make_empty_intermediate_tensors, sample, touching `__init__, get_input_embeddings, make_empty_intermediate_tensors`; `vllm/model_executor/models/granitemoeshared.py` modified +0/-11 (11 lines); hunks: -20,7 +20,6; -295,8 +294,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, make_empty_intermediate_tensors, sample, touching `__init__, get_input_embeddings, make_empty_intermediate_tensors`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-11 (11 lines); hunks: -41,7 +41,6; -441,8 +440,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, compute_logits, sample
  - `vllm/model_executor/models/granitemoe.py` modified +0/-11 (11 lines); hunks: -41,7 +41,6; -391,8 +390,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, make_empty_intermediate_tensors, sample
  - `vllm/model_executor/models/granitemoeshared.py` modified +0/-11 (11 lines); hunks: -20,7 +20,6; -295,8 +294,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, make_empty_intermediate_tensors, sample
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -41,7 +41,6 @@
-from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -441,8 +440,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.sampler = get_sampler()
@@ -464,14 +461,6 @@ def compute_logits(
-    def sample(
-        self,
diff -- vllm/model_executor/models/granitemoe.py
@@ -41,7 +41,6 @@
-from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
@@ -391,8 +390,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.sampler = get_sampler()
@@ -428,14 +425,6 @@ def make_empty_intermediate_tensors(
-    def sample(
-        self,
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -20,7 +20,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-11; `vllm/model_executor/models/granitemoe.py` modified +0/-11; `vllm/model_executor/models/granitemoeshared.py` modified +0/-11
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16246 - [Model] Add Granite Speech Support

- Link: https://github.com/vllm-project/vllm/pull/16246
- Status/date: merged / 2025-04-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `fa93cd9f608a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1025/-28, 1277 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` added +777/-0 (777 lines); hunks: -0,0 +1,777; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_supported_mm_limits, get_max_audio_tokens, touching `GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_supported_mm_limits`; `tests/models/decoder_only/audio_language/test_granite_speech.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: vllm_to_hf_output, run_test, test_models, touching `vllm_to_hf_output, run_test, test_models`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` added +777/-0 (777 lines); hunks: -0,0 +1,777; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_supported_mm_limits, get_max_audio_tokens
  - `tests/models/decoder_only/audio_language/test_granite_speech.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: vllm_to_hf_output, run_test, test_models
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -0,0 +1,777 @@
+# SPDX-License-Identifier: Apache-2.0
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2025 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- tests/models/decoder_only/audio_language/test_granite_speech.py
@@ -0,0 +1,143 @@
+# SPDX-License-Identifier: Apache-2.0
+from collections.abc import Sequence
+from typing import Optional
+import pytest
+from transformers import AutoModelForSpeechSeq2Seq
+from vllm.lora.request import LoRARequest
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` added +777/-0
  - tests: `tests/models/decoder_only/audio_language/test_granite_speech.py` added +143/-0
- Risk and verification: The selected diff files include tests in `tests/models/decoder_only/audio_language/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17459 - [CI/Build] Reorganize models tests

- Link: https://github.com/vllm-project/vllm/pull/17459
- Status/date: merged / 2025-05-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_granite.py`, `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `afb4429b4f13`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +317/-324, 1127 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/language/generation/test_granite.py` renamed +0/-0 (0 lines); `tests/models/multimodal/generation/test_granite_speech.py` renamed +0/-0 (0 lines); `vllm/model_executor/models/llama.py` modified +4/-2 (6 lines); hunks: -127,8 +127,10 @@ def __init__(self,; symbols: __init__, touching `__init__`; `vllm/config.py` modified +3/-1 (4 lines); hunks: -1043,8 +1043,10 @@ def get_head_size(self) -> int:; symbols: get_head_size, touching `get_head_size`.
- Code diff details:
  - `tests/models/language/generation/test_granite.py` renamed +0/-0 (0 lines)
  - `tests/models/multimodal/generation/test_granite_speech.py` renamed +0/-0 (0 lines)
  - `vllm/model_executor/models/llama.py` modified +4/-2 (6 lines); hunks: -127,8 +127,10 @@ def __init__(self,; symbols: __init__
  - `vllm/config.py` modified +3/-1 (4 lines); hunks: -1043,8 +1043,10 @@ def get_head_size(self) -> int:; symbols: get_head_size
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/llama.py
@@ -127,8 +127,10 @@ def __init__(self,
-        self.head_dim = getattr(config, "head_dim",
-                                self.hidden_size // self.total_num_heads)
+        head_dim = getattr(config, "head_dim", None)
+        if head_dim is None:
+            head_dim = self.hidden_size // self.total_num_heads
+        self.head_dim = head_dim
diff -- vllm/config.py
@@ -1043,8 +1043,10 @@ def get_head_size(self) -> int:
-        if hasattr(self.hf_text_config, "head_dim"):
+        # NOTE: Some configs may set head_dim=None in the config
+        if getattr(self.hf_text_config, "head_dim", None) is not None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/language/generation/test_granite.py` renamed +0/-0; `tests/models/multimodal/generation/test_granite_speech.py` renamed +0/-0
  - runtime: `vllm/model_executor/models/llama.py` modified +4/-2; `vllm/config.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granite.py`, `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17521 - [Misc] Clean up test docstrings and names

- Link: https://github.com/vllm-project/vllm/pull/17521
- Status/date: merged / 2025-05-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_granite.py`; associated commits `48e925fab596`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +51/-115, 420 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/language/generation/test_granite.py` modified +0/-4 (4 lines); hunks: -1,8 +1,4.
- Code diff details:
  - `tests/models/language/generation/test_granite.py` modified +0/-4 (4 lines); hunks: -1,8 +1,4
- Key code excerpts:

```diff
diff -- tests/models/language/generation/test_granite.py
@@ -1,8 +1,4 @@
-"""Compare the outputs of HF and vLLM for Granite models using greedy sampling.
-Run `pytest tests/models/test_granite.py`.
-"""
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/language/generation/test_granite.py` modified +0/-4
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17575 - [Misc] Rename assets for testing

- Link: https://github.com/vllm-project/vllm/pull/17575
- Status/date: merged / 2025-05-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `d7543862bd6b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +145/-131, 896 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +5/-4 (9 lines); hunks: -9,7 +9,8; -116,9 +117,9 @@ def run_test(; symbols: run_test, test_models, touching `run_test, test_models`; `vllm/assets/video.py` modified +16/-5 (21 lines); hunks: -2,7 +2,7; -76,20 +76,31 @@ def video_to_pil_images_list(path: str,; symbols: video_to_pil_images_list, VideoAsset, filename, pil_images, touching `video_to_pil_images_list, VideoAsset, filename`; `vllm/assets/audio.py` modified +9/-3 (12 lines); hunks: -18,19 +18,25; symbols: AudioAsset, filename, audio_and_sample_rate, get_local_path, touching `AudioAsset, filename, audio_and_sample_rate`; `vllm/assets/image.py` modified +3/-1 (4 lines); hunks: -10,10 +10,12; symbols: ImageAsset, pil_image, touching `ImageAsset, pil_image`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +5/-4 (9 lines); hunks: -9,7 +9,8; -116,9 +117,9 @@ def run_test(; symbols: run_test, test_models
  - `vllm/assets/video.py` modified +16/-5 (21 lines); hunks: -2,7 +2,7; -76,20 +76,31 @@ def video_to_pil_images_list(path: str,; symbols: video_to_pil_images_list, VideoAsset, filename, pil_images
  - `vllm/assets/audio.py` modified +9/-3 (12 lines); hunks: -18,19 +18,25; symbols: AudioAsset, filename, audio_and_sample_rate, get_local_path
  - `vllm/assets/image.py` modified +3/-1 (4 lines); hunks: -10,10 +10,12; symbols: ImageAsset, pil_image
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -9,7 +9,8 @@
-from ....conftest import HfRunner, PromptAudioInput, VllmRunner, _AudioAssets
+from ....conftest import (AudioTestAssets, HfRunner, PromptAudioInput,
+                          VllmRunner)
@@ -116,9 +117,9 @@ def run_test(
-def test_models(hf_runner, vllm_runner, model: str, audio_assets: _AudioAssets,
-                dtype: str, max_model_len: int, max_tokens: int,
diff -- vllm/assets/video.py
@@ -2,7 +2,7 @@
-from typing import Literal, Optional
+from typing import ClassVar, Literal, Optional
@@ -76,20 +76,31 @@ def video_to_pil_images_list(path: str,
+VideoAssetName = Literal["baby_reading"]
-    name: Literal["sample_demo_1"]
+    name: VideoAssetName
diff -- vllm/assets/audio.py
@@ -18,19 +18,25 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +5/-4
  - runtime: `vllm/assets/video.py` modified +16/-5; `vllm/assets/audio.py` modified +9/-3; `vllm/assets/image.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17497 - [Model] Add GraniteMoeHybrid 4.0 model

- Link: https://github.com/vllm-project/vllm/pull/17497
- Status/date: merged / 2025-05-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `999328be0d18`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +637/-0, 667 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` added +585/-0 (585 lines); hunks: -0,0 +1,585; symbols: GraniteMoeHybridMambaDecoderLayer, __init__, forward, GraniteMoeHybridAttentionDecoderLayer, touching `GraniteMoeHybridMambaDecoderLayer, __init__, forward`; `tests/models/language/generation/test_granitemoehybrid.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: test_model_equivalence_to_hf_greedy, touching `test_model_equivalence_to_hf_greedy`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` added +585/-0 (585 lines); hunks: -0,0 +1,585; symbols: GraniteMoeHybridMambaDecoderLayer, __init__, forward, GraniteMoeHybridAttentionDecoderLayer
  - `tests/models/language/generation/test_granitemoehybrid.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: test_model_equivalence_to_hf_greedy
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -0,0 +1,585 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Inference-only GraniteMoeHybrid model."""
+# Added by the IBM Team, 2025
+from typing import Iterable, Optional, Set, Tuple
+import torch
+from torch import nn
diff -- tests/models/language/generation/test_granitemoehybrid.py
@@ -0,0 +1,41 @@
+# SPDX-License-Identifier: Apache-2.0
+import pytest
+from ...utils import check_logprobs_close
+# Path of the checkpoints
+MODELS = [
+    "ibm-granite/granite-4.0-tiny-preview",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` added +585/-0
  - tests: `tests/models/language/generation/test_granitemoehybrid.py` added +41/-0
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granitemoehybrid.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17146 - [Model] Mamba2 causal conv1d Refactor to Split Prefill and Decode Requests for Corresponding Kernels

- Link: https://github.com/vllm-project/vllm/pull/17146
- Status/date: merged / 2025-05-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `18dd5e01f207`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +153/-125, 431 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -338,7 +338,6 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -338,7 +338,6 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -338,7 +338,6 @@ def forward(
-            input_ids=input_ids,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18132 - Update deprecated type hinting in `models`

- Link: https://github.com/vllm-project/vllm/pull/18132
- Status/date: merged / 2025-05-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `26d041930978`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 130 files, +971/-901, 6237 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +9/-8 (17 lines); hunks: -22,7 +22,8; -97,7 +98,7 @@ def __init__(; symbols: __init__, forward, load_weights, touching `__init__, forward, load_weights`; `vllm/model_executor/models/granitemoehybrid.py` modified +8/-7 (15 lines); hunks: -1,7 +1,8; -381,10 +382,10 @@ def forward(; symbols: forward, load_weights, _load, get_seqlen_agnostic_capture_inputs, touching `forward, load_weights, _load`; `vllm/model_executor/models/granitemoe.py` modified +6/-5 (11 lines); hunks: -22,7 +22,8; -305,8 +306,8 @@ def forward(; symbols: forward, load_weights, make_empty_intermediate_tensors, touching `forward, load_weights, make_empty_intermediate_tensors`; `vllm/model_executor/models/granitemoeshared.py` modified +6/-5 (11 lines); hunks: -4,7 +4,8; -208,8 +209,8 @@ def forward(; symbols: forward, load_weights, make_empty_intermediate_tensors, touching `forward, load_weights, make_empty_intermediate_tensors`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +9/-8 (17 lines); hunks: -22,7 +22,8; -97,7 +98,7 @@ def __init__(; symbols: __init__, forward, load_weights
  - `vllm/model_executor/models/granitemoehybrid.py` modified +8/-7 (15 lines); hunks: -1,7 +1,8; -381,10 +382,10 @@ def forward(; symbols: forward, load_weights, _load, get_seqlen_agnostic_capture_inputs
  - `vllm/model_executor/models/granitemoe.py` modified +6/-5 (11 lines); hunks: -22,7 +22,8; -305,8 +306,8 @@ def forward(; symbols: forward, load_weights, make_empty_intermediate_tensors
  - `vllm/model_executor/models/granitemoeshared.py` modified +6/-5 (11 lines); hunks: -4,7 +4,8; -208,8 +209,8 @@ def forward(; symbols: forward, load_weights, make_empty_intermediate_tensors
  - `vllm/model_executor/models/granite_speech.py` modified +4/-3 (7 lines); hunks: -23,7 +23,8; -763,8 +764,8 @@ def compute_logits(; symbols: compute_logits, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -22,7 +22,8 @@
-from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union
+from collections.abc import Iterable
+from typing import Any, Optional, Union
@@ -97,7 +98,7 @@ def __init__(
-        rope_scaling: Optional[Dict[str, Any]] = None,
+        rope_scaling: Optional[dict[str, Any]] = None,
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -1,7 +1,8 @@
-from typing import Iterable, Optional, Set, Tuple
+from collections.abc import Iterable
+from typing import Optional
@@ -381,10 +382,10 @@ def forward(
-    def load_weights(self, weights: Iterable[Tuple[str,
-                                                   torch.Tensor]]) -> Set[str]:
diff -- vllm/model_executor/models/granitemoe.py
@@ -22,7 +22,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +9/-8; `vllm/model_executor/models/granitemoehybrid.py` modified +8/-7; `vllm/model_executor/models/granitemoe.py` modified +6/-5; `vllm/model_executor/models/granitemoeshared.py` modified +6/-5; `vllm/model_executor/models/granite_speech.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18151 - fix: typos

- Link: https://github.com/vllm-project/vllm/pull/18151
- Status/date: merged / 2025-05-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `a9944aabfa0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +18/-18, 144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +2/-2 (4 lines); hunks: -21,7 +21,7; -625,7 +625,7 @@ def _build_input_features_mask(; symbols: _build_input_features_mask, touching `_build_input_features_mask`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +2/-2 (4 lines); hunks: -21,7 +21,7; -625,7 +625,7 @@ def _build_input_features_mask(; symbols: _build_input_features_mask
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -21,7 +21,7 @@
-"""Inference-only IBM Granite speeech model."""
+"""Inference-only IBM Granite speech model."""
@@ -625,7 +625,7 @@ def _build_input_features_mask(
-        to mask the the padded features for all entries in the batch except
+        to mask the padded features for all entries in the batch except
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18358 - [Misc] Allow `AutoWeightsLoader` to skip loading weights with specific substr in name

- Link: https://github.com/vllm-project/vllm/pull/18358
- Status/date: merged / 2025-05-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `f07a673eb2fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +116/-109, 353 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +6/-10 (16 lines); hunks: -478,18 +478,14 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights, touching `make_empty_intermediate_tensors, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +6/-10 (16 lines); hunks: -478,18 +478,14 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -478,18 +478,14 @@ def make_empty_intermediate_tensors(
-        skip_prefixes = [
-            "rotary_emb.inv_freq",
-            # Models trained using ColossalAI may include these tensors in
-            # the checkpoint. Skip them.
-            "rotary_emb.cos_cached",
-            "rotary_emb.sin_cached",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +6/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18432 - [Bugfix] config.head_dim is now explicitly set to None

- Link: https://github.com/vllm-project/vllm/pull/18432
- Status/date: merged / 2025-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `0c15c2e48681`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +27/-18, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +3/-2 (5 lines); hunks: -122,8 +122,9 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +3/-2 (5 lines); hunks: -122,8 +122,9 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -122,8 +122,9 @@ def __init__(
-        self.head_dim = getattr(config, "head_dim",
-                                self.hidden_size // self.total_num_heads)
+        self.head_dim = getattr(config, "head_dim", None)
+        if self.head_dim is None:
+            self.head_dim = self.hidden_size // self.total_num_heads
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18454 - [Bugfix] Migrate to REGEX Library to prevent catastrophic backtracking

- Link: https://github.com/vllm-project/vllm/pull/18454
- Status/date: merged / 2025-05-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`; associated commits `4fc1bf813ad8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +62/-58, 686 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -1,9 +1,9.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -1,9 +1,9
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -1,9 +1,9 @@
-import re
+import regex as re
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19100 - [Misc] Add SPDX-FileCopyrightText

- Link: https://github.com/vllm-project/vllm/pull/19100
- Status/date: merged / 2025-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_granite.py`, `tests/models/multimodal/generation/test_granite_speech.py`, `tests/reasoning/test_granite_reasoning_parser.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py` and 9 files; associated commits `02f0c7b22042`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1432 files, +1441/-6, 8631 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/language/generation/test_granite.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5; `tests/models/language/generation/test_granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5; `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5; `tests/reasoning/test_granite_reasoning_parser.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5.
- Code diff details:
  - `tests/models/language/generation/test_granite.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `tests/models/language/generation/test_granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `tests/reasoning/test_granite_reasoning_parser.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
  - `vllm/model_executor/models/granite.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
- Key code excerpts:

```diff
diff -- tests/models/language/generation/test_granite.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- tests/models/language/generation/test_granitemoehybrid.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- tests/reasoning/test_granite_reasoning_parser.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- vllm/model_executor/models/granite.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- vllm/model_executor/models/granite_speech.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/language/generation/test_granite.py` modified +1/-0; `tests/models/language/generation/test_granitemoehybrid.py` modified +1/-0; `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-0; `tests/reasoning/test_granite_reasoning_parser.py` modified +1/-0
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-0; `vllm/model_executor/models/granite_speech.py` modified +1/-0; `vllm/model_executor/models/granitemoe.py` modified +1/-0; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granite.py`, `tests/models/language/generation/test_granitemoehybrid.py`, `tests/models/multimodal/generation/test_granite_speech.py`, `tests/reasoning/test_granite_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18678 - [CI/Build][Bugfix] Ensure compatibility with transformers 4.52

- Link: https://github.com/vllm-project/vllm/pull/18678
- Status/date: merged / 2025-06-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `01dc9a76db7d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +82/-47, 370 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -29,7 +29,7 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, touching `vllm_to_hf_output`; `vllm/model_executor/models/idefics3.py` modified +12/-4 (16 lines); hunks: -22,8 +22,8; -199,13 +199,21 @@ def get_num_patches(; symbols: get_num_patches, _get_content, _get_image_token, touching `get_num_patches, _get_content, _get_image_token`; `vllm/model_executor/models/aya_vision.py` modified +8/-4 (12 lines); hunks: -111,7 +111,13 @@ def get_hf_config(self) -> AyaVisionConfig:; -188,9 +194,7 @@ def _call_hf_processor(; symbols: get_hf_config, get_hf_processor, get_image_processor, _call_hf_processor, touching `get_hf_config, get_hf_processor, get_image_processor`; `vllm/config.py` modified +2/-0 (2 lines); hunks: -3139,6 +3139,8 @@ def _find_dtype(; symbols: _find_dtype, touching `_find_dtype`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -29,7 +29,7 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output
  - `vllm/model_executor/models/idefics3.py` modified +12/-4 (16 lines); hunks: -22,8 +22,8; -199,13 +199,21 @@ def get_num_patches(; symbols: get_num_patches, _get_content, _get_image_token
  - `vllm/model_executor/models/aya_vision.py` modified +8/-4 (12 lines); hunks: -111,7 +111,13 @@ def get_hf_config(self) -> AyaVisionConfig:; -188,9 +194,7 @@ def _call_hf_processor(; symbols: get_hf_config, get_hf_processor, get_image_processor, _call_hf_processor
  - `vllm/config.py` modified +2/-0 (2 lines); hunks: -3139,6 +3139,8 @@ def _find_dtype(; symbols: _find_dtype
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -29,7 +29,7 @@ def vllm_to_hf_output(
-MODEL_NAME = "ibm-granite/granite-speech-3.3-8b"
+MODEL_NAME = "ibm-granite/granite-speech-3.3-2b"
diff -- vllm/model_executor/models/idefics3.py
@@ -22,8 +22,8 @@
-from transformers import (BatchFeature, Idefics3Config, Idefics3ImageProcessor,
-                          Idefics3Processor)
+from transformers import (AddedToken, BatchFeature, Idefics3Config,
+                          Idefics3ImageProcessor, Idefics3Processor)
@@ -199,13 +199,21 @@ def get_num_patches(
+    # TODO: Remove after requiring transformers>=4.52
diff -- vllm/model_executor/models/aya_vision.py
@@ -111,7 +111,13 @@ def get_hf_config(self) -> AyaVisionConfig:
-        return self.ctx.get_hf_processor(AyaVisionProcessor, **kwargs)
+        processor = self.ctx.get_hf_processor(AyaVisionProcessor, **kwargs)
+        # Temporary workaround since this processor has multiple image tokens
+        # See https://github.com/huggingface/transformers/issues/38350
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1
  - runtime: `vllm/model_executor/models/idefics3.py` modified +12/-4; `vllm/model_executor/models/aya_vision.py` modified +8/-4; `vllm/config.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19652 - [Feature]:Allow for Granite MoE Hybrid models with _only_ shared experts.

- Link: https://github.com/vllm-project/vllm/pull/19652
- Status/date: merged / 2025-06-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `4d5424029b7a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +40/-24, 96 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +40/-24 (64 lines); hunks: -67,13 +67,15 @@ def __init__(self,; -105,13 +107,19 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +40/-24 (64 lines); hunks: -67,13 +67,15 @@ def __init__(self,; -105,13 +107,19 @@ def forward(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -67,13 +67,15 @@ def __init__(self,
-        self.block_sparse_moe = GraniteMoeMoE(
-            num_experts=config.num_local_experts,
-            top_k=config.num_experts_per_tok,
-            hidden_size=config.hidden_size,
-            intermediate_size=config.intermediate_size,
-            quant_config=quant_config,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +40/-24
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19446 - [V1] Change return type on get_multimodal_embeddings()

- Link: https://github.com/vllm-project/vllm/pull/19446
- Status/date: merged / 2025-06-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `90f9c2eb5c4b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 37 files, +108/-103, 565 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +2/-1 (3 lines); hunks: -706,10 +706,11 @@ def _process_audio_input(; symbols: _process_audio_input, get_multimodal_embeddings, touching `_process_audio_input, get_multimodal_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +2/-1 (3 lines); hunks: -706,10 +706,11 @@ def _process_audio_input(; symbols: _process_audio_input, get_multimodal_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -706,10 +706,11 @@ def _process_audio_input(
-    ) -> Optional[MultiModalEmbeddings]:
+    ) -> MultiModalEmbeddings:
+            return []
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19715 - [Core] More fixes to MultiModalEmbeddings type handling

- Link: https://github.com/vllm-project/vllm/pull/19715
- Status/date: merged / 2025-06-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `14fdd21d39b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +71/-36, 359 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +2/-1 (3 lines); hunks: -721,7 +721,8 @@ def get_input_embeddings(; symbols: get_input_embeddings, touching `get_input_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +2/-1 (3 lines); hunks: -721,7 +721,8 @@ def get_input_embeddings(; symbols: get_input_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -721,7 +721,8 @@ def get_input_embeddings(
-        if multimodal_embeddings is None:
+        if multimodal_embeddings is None \
+            or len(multimodal_embeddings) == 0:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20137 - [Bugfix] Correct behavior of GraniteMoeHybrid for TensorParallel execution

- Link: https://github.com/vllm-project/vllm/pull/20137
- Status/date: merged / 2025-06-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `daec9dea6e9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +76/-81, 221 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +73/-37 (110 lines); hunks: -15,7 +15,8; -36,8 +37,9; symbols: GraniteMoeHybridMambaDecoderLayer, __init__, forward, load_weights, touching `GraniteMoeHybridMambaDecoderLayer, __init__, forward`; `tests/models/language/generation/test_granitemoehybrid.py` removed +0/-42 (42 lines); hunks: -1,42 +0,0; symbols: test_model_equivalence_to_hf_greedy, touching `test_model_equivalence_to_hf_greedy`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +73/-37 (110 lines); hunks: -15,7 +15,8; -36,8 +37,9; symbols: GraniteMoeHybridMambaDecoderLayer, __init__, forward, load_weights
  - `tests/models/language/generation/test_granitemoehybrid.py` removed +0/-42 (42 lines); hunks: -1,42 +0,0; symbols: test_model_equivalence_to_hf_greedy
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -15,7 +15,8 @@
-from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.linear import (QKVParallelLinear,
+                                               RowParallelLinear)
@@ -36,8 +37,9 @@
-from .utils import (AutoWeightsLoader, make_empty_intermediate_tensors_factory,
-                    make_layers, maybe_prefix)
diff -- tests/models/language/generation/test_granitemoehybrid.py
@@ -1,42 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-import pytest
-from ...utils import check_logprobs_close
-# Path of the checkpoints
-MODELS = [
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +73/-37
  - tests: `tests/models/language/generation/test_granitemoehybrid.py` removed +0/-42
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granitemoehybrid.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20058 - [Core] [Bugfix] [Multimodal] Fix multimodal profiling and generation for SFT/PTQed models

- Link: https://github.com/vllm-project/vllm/pull/20058
- Status/date: merged / 2025-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `d8cf819a9a33`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +207/-38, 1270 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +2/-0 (2 lines); hunks: -141,6 +141,7 @@ def _call_hf_processor(; -153,6 +154,7 @@ def _call_hf_processor(; symbols: _call_hf_processor, touching `_call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +2/-0 (2 lines); hunks: -141,6 +141,7 @@ def _call_hf_processor(; -153,6 +154,7 @@ def _call_hf_processor(; symbols: _call_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -141,6 +141,7 @@ def _call_hf_processor(
+        tok_kwargs: Mapping[str, object],
@@ -153,6 +154,7 @@ def _call_hf_processor(
+            tok_kwargs=tok_kwargs,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20355 - [Core] Move multimodal placeholder from chat utils to model definition

- Link: https://github.com/vllm-project/vllm/pull/20355
- Status/date: merged / 2025-07-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `b024a42e93d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +396/-155, 1076 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +7/-0 (7 lines); hunks: -533,6 +533,13 @@ class GraniteSpeechForConditionalGeneration(; symbols: GraniteSpeechForConditionalGeneration, get_placeholder_str, __init__, touching `GraniteSpeechForConditionalGeneration, get_placeholder_str, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +7/-0 (7 lines); hunks: -533,6 +533,13 @@ class GraniteSpeechForConditionalGeneration(; symbols: GraniteSpeechForConditionalGeneration, get_placeholder_str, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -533,6 +533,13 @@ class GraniteSpeechForConditionalGeneration(
+    @classmethod
+    def get_placeholder_str(cls, modality: str, i: int) -> Optional[str]:
+        if modality.startswith("audio"):
+            return "<|audio|>"
+        raise ValueError("Only audio modality is supported")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +7/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20016 - Enable V1 for Hybrid SSM/Attention Models

- Link: https://github.com/vllm-project/vllm/pull/20016
- Status/date: merged / 2025-07-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `2f35a022e648`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +401/-136, 1039 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +32/-17 (49 lines); hunks: -9,6 +9,7; -36,7 +37,7; symbols: __init__, forward, _load_expert, GraniteMoeHybridForCausalLM, touching `__init__, forward, _load_expert`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +32/-17 (49 lines); hunks: -9,6 +9,7; -36,7 +37,7; symbols: __init__, forward, _load_expert, GraniteMoeHybridForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -9,6 +9,7 @@
+from vllm import envs
@@ -36,7 +37,7 @@
-                         SupportsQuant, SupportsV0Only)
+                         SupportsQuant)
@@ -67,7 +68,9 @@ def __init__(self,
-                                quant_config=quant_config)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +32/-17
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20660 - [V1] Enable Mamba2 layers other than MambaMixer2 in the v1 engine

- Link: https://github.com/vllm-project/vllm/pull/20660
- Status/date: merged / 2025-07-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `5d09152ff13f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +68/-45, 234 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -69,8 +69,7 @@ def __init__(self,; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -69,8 +69,7 @@ def __init__(self,; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -69,8 +69,7 @@ def __init__(self,
-                                prefix=f"{prefix}.mixer",
-                                chunk_size=config.mamba_chunk_size)
+                                prefix=f"{prefix}.mixer")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20843 - [Bugfix] Fix Tensor Parallelism Padding Consistency in Granite Models

- Link: https://github.com/vllm-project/vllm/pull/20843
- Status/date: merged / 2025-07-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `c2a2f19abad7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-0, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +4/-0 (4 lines); hunks: -273,6 +273,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +4/-0 (4 lines); hunks: -273,6 +273,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -273,6 +273,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+                padding_size=DEFAULT_VOCAB_PADDING_SIZE
+                # We need bigger padding if using lora for kernel
+                # compatibility
+                if not lora_config else lora_config.lora_vocab_padding_size,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20893 - [Quantization] add BNB for MixtralForCausalLM

- Link: https://github.com/vllm-project/vllm/pull/20893
- Status/date: merged / 2025-07-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `a99b9f7dee0a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +128/-20, 251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +102/-3 (105 lines); hunks: -45,12 +45,14; -307,6 +309,103 @@ def forward(; symbols: GraniteMoeMoE, forward, _load_weights, load_weights, touching `GraniteMoeMoE, forward, _load_weights`; `vllm/model_executor/models/granitemoeshared.py` modified +2/-3 (5 lines); hunks: -27,8 +27,7; -242,7 +241,7 @@ def load_weights(self, weights: Iterable[tuple[str,; symbols: load_weights, GraniteMoeSharedForCausalLM, touching `load_weights, GraniteMoeSharedForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +102/-3 (105 lines); hunks: -45,12 +45,14; -307,6 +309,103 @@ def forward(; symbols: GraniteMoeMoE, forward, _load_weights, load_weights
  - `vllm/model_executor/models/granitemoeshared.py` modified +2/-3 (5 lines); hunks: -27,8 +27,7; -242,7 +241,7 @@ def load_weights(self, weights: Iterable[tuple[str,; symbols: load_weights, GraniteMoeSharedForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -45,12 +45,14 @@
+from vllm.model_executor.model_loader.weight_utils import (
+    default_weight_loader, maybe_remap_kv_scale_name)
-from . import mixtral
-from .utils import AutoWeightsLoader, make_layers, maybe_prefix
+from .utils import (AutoWeightsLoader, is_pp_missing_parameter, make_layers,
+                    maybe_prefix)
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -27,8 +27,7 @@
-from . import mixtral
-from .granitemoe import GraniteMoeAttention, GraniteMoeMoE
+from .granitemoe import GraniteMoeAttention, GraniteMoeModel, GraniteMoeMoE
@@ -242,7 +241,7 @@ def load_weights(self, weights: Iterable[tuple[str,
-        return mixtral.MixtralModel.load_weights(self, new_weights.items())
+        return GraniteMoeModel._load_weights(self, new_weights.items())
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +102/-3; `vllm/model_executor/models/granitemoeshared.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20840 - [V1] [Hybrid] Refactor mamba state shape calculation; enable V1 via cli

- Link: https://github.com/vllm-project/vllm/pull/20840
- Status/date: merged / 2025-07-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `3534c39a2037`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +441/-353, 1123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +42/-38 (80 lines); hunks: -12,7 +12,7; -21,8 +21,8; symbols: GraniteMoeHybridForCausalLM, get_mamba_state_shape_from_config, __init__, forward, touching `GraniteMoeHybridForCausalLM, get_mamba_state_shape_from_config, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +42/-38 (80 lines); hunks: -12,7 +12,7; -21,8 +21,8; symbols: GraniteMoeHybridForCausalLM, get_mamba_state_shape_from_config, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -12,7 +12,7 @@
-from vllm.distributed import divide, get_tensor_model_parallel_world_size
+from vllm.distributed import get_tensor_model_parallel_world_size
@@ -21,8 +21,8 @@
-from vllm.model_executor.layers.mamba.mamba_mixer2 import (
-    MambaMixer2, extra_groups_for_head_shards)
+from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +42/-38
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21059 - [Model] Remove model sampler

- Link: https://github.com/vllm-project/vllm/pull/21059
- Status/date: merged / 2025-07-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `ac2bf41e5390`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +0/-45, 157 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +0/-2 (2 lines); hunks: -36,7 +36,6; -549,7 +548,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +0/-2 (2 lines); hunks: -36,7 +36,6; -549,7 +548,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str):; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -36,7 +36,6 @@
-from vllm.model_executor.layers.sampler import get_sampler
@@ -549,7 +548,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str):
-        self.sampler = get_sampler()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21174 - Let GraniteMoeAttention use YaRN

- Link: https://github.com/vllm-project/vllm/pull/21174
- Status/date: merged / 2025-07-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `ed8cbfedf84f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-1, 55 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +5/-1 (6 lines); hunks: -24,7 +24,7; -113,6 +113,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoeshared.py` modified +2/-0 (2 lines); hunks: -81,12 +81,14 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +5/-1 (6 lines); hunks: -24,7 +24,7; -113,6 +113,7 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/granitemoeshared.py` modified +2/-0 (2 lines); hunks: -81,12 +81,14 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -24,7 +24,7 @@
-from typing import Optional
+from typing import Any, Optional
@@ -113,6 +113,7 @@ def __init__(
+        rope_scaling: Optional[dict[str, Any]] = None,
@@ -163,6 +164,7 @@ def __init__(
+            rope_scaling=rope_scaling,
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -81,12 +81,14 @@ def __init__(
+        rope_scaling = getattr(config, "rope_scaling", None)
+            rope_scaling=rope_scaling,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +5/-1; `vllm/model_executor/models/granitemoeshared.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21194 - [V1] [Hybrid] Enable piecewise CUDA Graph for mamba layers

- Link: https://github.com/vllm-project/vllm/pull/21194
- Status/date: merged / 2025-07-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `881e3cbe3b3c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +100/-31, 355 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +5/-3 (8 lines); hunks: -11,6 +11,7; -104,9 +105,9 @@ def forward(; symbols: forward, GraniteMoeHybridModel, __init__, touching `forward, GraniteMoeHybridModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +5/-3 (8 lines); hunks: -11,6 +11,7; -104,9 +105,9 @@ def forward(; symbols: forward, GraniteMoeHybridModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -11,6 +11,7 @@
+from vllm.compilation.decorators import support_torch_compile
@@ -104,9 +105,9 @@ def forward(
-        hidden_states = self.mamba(hidden_states, mamba_cache_params,
-                                   mamba2_metadata)
-        hidden_states = residual + hidden_states * self.residual_multiplier
+        output = torch.empty_like(hidden_states)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +5/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21470 - [Deprecation][2/N] Replace `--task` with `--runner` and `--convert`

- Link: https://github.com/vllm-project/vllm/pull/21470
- Status/date: merged / 2025-07-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `86ae693f207f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 94 files, +1111/-1077, 4435 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -65,7 +65,7 @@ def run_test(; symbols: run_test, touching `run_test`; `vllm/model_executor/models/registry.py` modified +187/-62 (249 lines); hunks: -12,19 +12,24; -311,7 +316,7 @@ def from_model_cls(model: type[nn.Module]) -> "_ModelInfo":; symbols: from_model_cls, _raise_for_unsupported, _try_load_model_cls, _try_inspect_model_cls, touching `from_model_cls, _raise_for_unsupported, _try_load_model_cls`; `vllm/model_executor/model_loader/utils.py` modified +27/-104 (131 lines); hunks: -9,9 +9,8; -20,13 +19,10; symbols: device_loading_context, resolve_transformers_arch, is, won, touching `device_loading_context, resolve_transformers_arch, is`; `vllm/entrypoints/llm.py` modified +37/-56 (93 lines); hunks: -20,8 +20,8; -170,7 +170,8 @@ def __init__(; symbols: __init__, generate, encode, touching `__init__, generate, encode`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -65,7 +65,7 @@ def run_test(; symbols: run_test
  - `vllm/model_executor/models/registry.py` modified +187/-62 (249 lines); hunks: -12,19 +12,24; -311,7 +316,7 @@ def from_model_cls(model: type[nn.Module]) -> "_ModelInfo":; symbols: from_model_cls, _raise_for_unsupported, _try_load_model_cls, _try_inspect_model_cls
  - `vllm/model_executor/model_loader/utils.py` modified +27/-104 (131 lines); hunks: -9,9 +9,8; -20,13 +19,10; symbols: device_loading_context, resolve_transformers_arch, is, won
  - `vllm/entrypoints/llm.py` modified +37/-56 (93 lines); hunks: -20,8 +20,8; -170,7 +170,8 @@ def __init__(; symbols: __init__, generate, encode
  - `vllm/transformers_utils/tokenizer_group.py` modified +11/-1 (12 lines); hunks: -3,6 +3,8; -108,6 +110,14 @@ async def get_lora_tokenizer_async(; symbols: get_lora_tokenizer_async, init_tokenizer_from_configs
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -65,7 +65,7 @@ def run_test(
-            task="generate",
+            runner="generate",
diff -- vllm/model_executor/models/registry.py
@@ -12,19 +12,24 @@
-from dataclasses import asdict, dataclass, field
+from dataclasses import dataclass, field
+import transformers
+from vllm.config import (ModelConfig, ModelImpl, iter_architecture_defaults,
+                         try_match_architecture_defaults)
+from vllm.transformers_utils.dynamic_module import (
diff -- vllm/model_executor/model_loader/utils.py
@@ -9,9 +9,8 @@
-import transformers
-from transformers.dynamic_module_utils import get_class_from_dynamic_module
+from typing_extensions import assert_never
@@ -20,13 +19,10 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1
  - runtime: `vllm/model_executor/models/registry.py` modified +187/-62; `vllm/model_executor/model_loader/utils.py` modified +27/-104; `vllm/entrypoints/llm.py` modified +37/-56; `vllm/transformers_utils/tokenizer_group.py` modified +11/-1; `vllm/model_executor/models/config.py` modified +4/-2; `vllm/entrypoints/openai/api_server.py` modified +0/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21682 - Migrate GraniteSpeechAudioInputs to TensorSchema

- Link: https://github.com/vllm-project/vllm/pull/21682
- Status/date: merged / 2025-07-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `75856bc2cb8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +18/-8, 57 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +18/-8 (26 lines); hunks: -25,7 +25,7; -48,6 +48,7; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, _parse_and_validate_audio_input, touching `GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, _parse_and_validate_audio_input`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +18/-8 (26 lines); hunks: -25,7 +25,7; -48,6 +48,7; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, _parse_and_validate_audio_input
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -25,7 +25,7 @@
-from typing import Optional, TypedDict, Union
+from typing import Annotated, Optional, Union
@@ -48,6 +48,7 @@
+from vllm.utils.tensor_schema import TensorSchema, TensorShape
@@ -57,16 +58,24 @@
-class GraniteSpeechAudioInputs(TypedDict):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +18/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21762 - [Bugfix] Fix granite speech shape validation

- Link: https://github.com/vllm-project/vllm/pull/21762
- Status/date: merged / 2025-07-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `e17a4d3bf9cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-3, 19 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +4/-3 (7 lines); hunks: -64,14 +64,15 @@ class GraniteSpeechAudioInputs(TensorSchema):; symbols: GraniteSpeechAudioInputs, touching `GraniteSpeechAudioInputs`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +4/-3 (7 lines); hunks: -64,14 +64,15 @@ class GraniteSpeechAudioInputs(TensorSchema):; symbols: GraniteSpeechAudioInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -64,14 +64,15 @@ class GraniteSpeechAudioInputs(TensorSchema):
-        - nf: Number of audio features (variable length)
+        - fi: Number of input features from the Mel spectrogram.
+        - fo: Number of output features, i.e. the embedding size.
-    input_features: Annotated[torch.Tensor, TensorShape("b", "nf", 160)]
+    input_features: Annotated[torch.Tensor, TensorShape("b", "fi", 160)]
-    input_features_mask: Annotated[torch.Tensor, TensorShape("b", "nf")]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21249 - [v1] - Mamba1 Attention Metadata

- Link: https://github.com/vllm-project/vllm/pull/21249
- Status/date: merged / 2025-08-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `46a13949d5f6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +377/-171, 984 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +3/-2 (5 lines); hunks: -23,7 +23,8; -547,7 +548,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, touching `get_mamba_state_shape_from_config`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +3/-2 (5 lines); hunks: -23,7 +23,8; -547,7 +548,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -23,7 +23,8 @@
-from vllm.model_executor.layers.mamba.mamba_utils import get_mamba_state_shape
+from vllm.model_executor.layers.mamba.mamba_utils import (
+    MambaStateShapeCalculator)
@@ -547,7 +548,7 @@ def get_mamba_state_shape_from_config(
-        return get_mamba_state_shape(
+        return MambaStateShapeCalculator.mamba2_state_shape(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22928 - [V1] [Hybrid] Support using float32 for state in Hybrid Models (Mamba2, Mamba1, Minimax)

- Link: https://github.com/vllm-project/vllm/pull/22928
- Status/date: merged / 2025-08-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `75531a6c1342`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +467/-87, 1435 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +26/-4 (30 lines); hunks: -12,7 +12,7; -24,7 +24,7; symbols: GraniteMoeHybridMambaDecoderLayer, __init__, GraniteMoeHybridAttention, touching `GraniteMoeHybridMambaDecoderLayer, __init__, GraniteMoeHybridAttention`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +26/-4 (30 lines); hunks: -12,7 +12,7; -24,7 +24,7; symbols: GraniteMoeHybridMambaDecoderLayer, __init__, GraniteMoeHybridAttention
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -12,7 +12,7 @@
-from vllm.config import CacheConfig, VllmConfig
+from vllm.config import CacheConfig, ModelConfig, VllmConfig
@@ -24,7 +24,7 @@
-    MambaStateShapeCalculator)
+    MambaStateDtypeCalculator, MambaStateShapeCalculator)
@@ -50,6 +50,7 @@ class GraniteMoeHybridMambaDecoderLayer(nn.Module):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +26/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22925 - [Model] Granite-4 support loading quantized checkpoint

- Link: https://github.com/vllm-project/vllm/pull/22925
- Status/date: merged / 2025-08-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `6cd69f51bf93`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-2, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +6/-2 (8 lines); hunks: -471,7 +471,10 @@ def _load_expert(n, p, name, shard_id, expert_id):; -490,7 +493,8 @@ def _load_expert(n, p, name, shard_id, expert_id):; symbols: _load_expert, touching `_load_expert`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +6/-2 (8 lines); hunks: -471,7 +471,10 @@ def _load_expert(n, p, name, shard_id, expert_id):; -490,7 +493,8 @@ def _load_expert(n, p, name, shard_id, expert_id):; symbols: _load_expert
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -471,7 +471,10 @@ def _load_expert(n, p, name, shard_id, expert_id):
-            if n.endswith('.block_sparse_moe.input_linear.weight'):
+            # The renaming and parameter loading logic is the same for weight
+            # and weight_scale tensors so we can reuse them without issues.
+            if (n.endswith('.block_sparse_moe.input_linear.weight') or
+                    n.endswith('.block_sparse_moe.input_linear.weight_scale')):
@@ -490,7 +493,8 @@ def _load_expert(n, p, name, shard_id, expert_id):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23053 - [Refactor] Define MultiModalKwargsItems separate from MultiModalKwargs

- Link: https://github.com/vllm-project/vllm/pull/23053
- Status/date: merged / 2025-08-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `27e8d1ea3ea9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +431/-383, 2313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +2/-2 (4 lines); hunks: -40,7 +40,7; -118,7 +118,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, touching `_get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +2/-2 (4 lines); hunks: -40,7 +40,7; -118,7 +118,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -40,7 +40,7 @@
-                                    MultiModalKwargs)
+                                    MultiModalKwargsItems)
@@ -118,7 +118,7 @@ def _get_prompt_updates(
-        out_mm_kwargs: MultiModalKwargs,
+        out_mm_kwargs: MultiModalKwargsItems,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19497 - [Models] Improve iteration over layers

- Link: https://github.com/vllm-project/vllm/pull/19497
- Status/date: merged / 2025-08-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `de533ab2a141`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +129/-83, 1109 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoeshared.py` modified +2/-2 (4 lines); hunks: -6,6 +6,7; -200,8 +201,7 @@ def forward(; symbols: forward, touching `forward`; `vllm/model_executor/models/granite.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -316,7 +317,7 @@ def forward(; symbols: forward, touching `forward`; `vllm/model_executor/models/granitemoe.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -303,7 +304,7 @@ def forward(; symbols: forward, touching `forward`; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -397,8 +397,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoeshared.py` modified +2/-2 (4 lines); hunks: -6,6 +6,7; -200,8 +201,7 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/granite.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -316,7 +317,7 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/granitemoe.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -303,7 +304,7 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -397,8 +397,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -6,6 +6,7 @@
+from itertools import islice
@@ -200,8 +201,7 @@ def forward(
-        for i in range(self.start_layer, self.end_layer):
-            layer = self.layers[i]
+        for layer in islice(self.layers, self.start_layer, self.end_layer):
diff -- vllm/model_executor/models/granite.py
@@ -24,6 +24,7 @@
+from itertools import islice
@@ -316,7 +317,7 @@ def forward(
-        for layer in self.layers[self.start_layer:self.end_layer]:
+        for layer in islice(self.layers, self.start_layer, self.end_layer):
diff -- vllm/model_executor/models/granitemoe.py
@@ -24,6 +24,7 @@
+from itertools import islice
@@ -303,7 +304,7 @@ def forward(
-        for layer in self.layers[self.start_layer:self.end_layer]:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoeshared.py` modified +2/-2; `vllm/model_executor/models/granite.py` modified +2/-1; `vllm/model_executor/models/granitemoe.py` modified +2/-1; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoeshared.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23357 - [CI/Build] Improve Tensor Schema tests speed by avoid engine core initialization

- Link: https://github.com/vllm-project/vllm/pull/23357
- Status/date: merged / 2025-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `ff0e59d83a28`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +157/-115, 394 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-1 (2 lines); hunks: -549,7 +549,7 @@ def get_placeholder_str(cls, modality: str, i: int) -> Optio...; symbols: get_placeholder_str, __init__, touching `get_placeholder_str, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-1 (2 lines); hunks: -549,7 +549,7 @@ def get_placeholder_str(cls, modality: str, i: int) -> Optio...; symbols: get_placeholder_str, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -549,7 +549,7 @@ def get_placeholder_str(cls, modality: str, i: int) -> Optional[str]:
-    def __init__(self, *, vllm_config: VllmConfig, prefix: str):
+    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24862 - [Model] Pass param prefix to LLMHead

- Link: https://github.com/vllm-project/vllm/pull/24862
- Status/date: merged / 2025-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `4a9375fe9dbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 58 files, +102/-31, 567 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-0 (1 lines); hunks: -434,6 +434,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -487,6 +487,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-0 (1 lines); hunks: -434,6 +434,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -487,6 +487,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -434,6 +434,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+                prefix=maybe_prefix(prefix, "lm_head"),
diff -- vllm/model_executor/models/granitemoe.py
@@ -487,6 +487,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            prefix=maybe_prefix(prefix, "lm_head"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-0; `vllm/model_executor/models/granitemoe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25332 - [V0 Deprecation] Remove V0 Sequence class & Sampler

- Link: https://github.com/vllm-project/vllm/pull/25332
- Status/date: merged / 2025-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `26e673fe9303`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +70/-3697, 4108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -7,8 +7,8; `vllm/model_executor/layers/sampler.py` removed +0/-1198 (1198 lines); hunks: -1,1198 +0,0; symbols: get_sampler, SampleResultArgsType, SamplerOutput, __getitem__, touching `get_sampler, SampleResultArgsType, SamplerOutput`; `vllm/model_executor/sampling_metadata.py` modified +2/-592 (594 lines); hunks: -1,597 +1,7; symbols: SequenceGroupToSample, do_sample, __post_init__, gen_seq_group_to_sample_builder, touching `SequenceGroupToSample, do_sample, __post_init__`; `vllm/transformers_utils/detokenizer.py` removed +0/-162 (162 lines); hunks: -1,162 +0,0; symbols: Detokenizer, __init__, decode_prompt_logprobs_inplace, decode_sequence_inplace, touching `Detokenizer, __init__, decode_prompt_logprobs_inplace`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -7,8 +7,8
  - `vllm/model_executor/layers/sampler.py` removed +0/-1198 (1198 lines); hunks: -1,1198 +0,0; symbols: get_sampler, SampleResultArgsType, SamplerOutput, __getitem__
  - `vllm/model_executor/sampling_metadata.py` modified +2/-592 (594 lines); hunks: -1,597 +1,7; symbols: SequenceGroupToSample, do_sample, __post_init__, gen_seq_group_to_sample_builder
  - `vllm/transformers_utils/detokenizer.py` removed +0/-162 (162 lines); hunks: -1,162 +0,0; symbols: Detokenizer, __init__, decode_prompt_logprobs_inplace, decode_sequence_inplace
  - `vllm/model_executor/layers/logits_processor.py` modified +0/-91 (91 lines); hunks: -1,13 +1,10; -16,11 +13,6; symbols: LogitsProcessor, forward, _gather_logits, extra_repr
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -7,8 +7,8 @@
+from vllm.logprobs import SampleLogprobs
-from vllm.sequence import SampleLogprobs
diff -- vllm/model_executor/layers/sampler.py
@@ -1,1198 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-"""A layer that samples the next tokens from the model's outputs."""
-import itertools
-from collections.abc import Iterator
-from dataclasses import dataclass
diff -- vllm/model_executor/sampling_metadata.py
@@ -1,597 +1,7 @@
-from array import array
-from dataclasses import dataclass
-from typing import Optional
-import torch
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1
  - runtime: `vllm/model_executor/layers/sampler.py` removed +0/-1198; `vllm/model_executor/sampling_metadata.py` modified +2/-592; `vllm/transformers_utils/detokenizer.py` removed +0/-162; `vllm/model_executor/layers/logits_processor.py` modified +0/-91; `vllm/model_executor/models/mlp_speculator.py` modified +40/-40; `vllm/model_executor/models/medusa.py` modified +4/-56
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25345 - [V0 Deprecation] Remove V0 sampling metadata

- Link: https://github.com/vllm-project/vllm/pull/25345
- Status/date: merged / 2025-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `1c3ffdbeccaf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 141 files, +172/-583, 2888 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +3/-6 (9 lines); hunks: -48,7 +48,6; -463,11 +462,9 @@ def forward(; symbols: forward, compute_logits, make_empty_intermediate_tensors, touching `forward, compute_logits, make_empty_intermediate_tensors`; `vllm/model_executor/models/granitemoe.py` modified +3/-6 (9 lines); hunks: -48,7 +48,6; -511,11 +510,9 @@ def forward(; symbols: forward, compute_logits, make_empty_intermediate_tensors, touching `forward, compute_logits, make_empty_intermediate_tensors`; `vllm/model_executor/models/granitemoeshared.py` modified +3/-6 (9 lines); hunks: -25,7 +25,6; -311,11 +310,9 @@ def forward(; symbols: forward, compute_logits, make_empty_intermediate_tensors, touching `forward, compute_logits, make_empty_intermediate_tensors`; `vllm/model_executor/models/granite_speech.py` modified +1/-6 (7 lines); hunks: -37,7 +37,6; -776,12 +775,8 @@ def forward(; symbols: forward, compute_logits, load_weights, touching `forward, compute_logits, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +3/-6 (9 lines); hunks: -48,7 +48,6; -463,11 +462,9 @@ def forward(; symbols: forward, compute_logits, make_empty_intermediate_tensors
  - `vllm/model_executor/models/granitemoe.py` modified +3/-6 (9 lines); hunks: -48,7 +48,6; -511,11 +510,9 @@ def forward(; symbols: forward, compute_logits, make_empty_intermediate_tensors
  - `vllm/model_executor/models/granitemoeshared.py` modified +3/-6 (9 lines); hunks: -25,7 +25,6; -311,11 +310,9 @@ def forward(; symbols: forward, compute_logits, make_empty_intermediate_tensors
  - `vllm/model_executor/models/granite_speech.py` modified +1/-6 (7 lines); hunks: -37,7 +37,6; -776,12 +775,8 @@ def forward(; symbols: forward, compute_logits, load_weights
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-4 (5 lines); hunks: -32,7 +32,6; -672,10 +671,8 @@ def get_seqlen_agnostic_capture_inputs(self, batch_size: int):; symbols: get_seqlen_agnostic_capture_inputs, compute_logits, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -48,7 +48,6 @@
-from vllm.model_executor.sampling_metadata import SamplingMetadata
@@ -463,11 +462,9 @@ def forward(
-    def compute_logits(
-            self, hidden_states: torch.Tensor,
-            sampling_metadata: SamplingMetadata) -> Optional[torch.Tensor]:
-        logits = self.logits_processor(self.lm_head, hidden_states,
diff -- vllm/model_executor/models/granitemoe.py
@@ -48,7 +48,6 @@
-from vllm.model_executor.sampling_metadata import SamplingMetadata
@@ -511,11 +510,9 @@ def forward(
-    def compute_logits(
-            self, hidden_states: torch.Tensor,
-            sampling_metadata: SamplingMetadata) -> Optional[torch.Tensor]:
-        logits = self.logits_processor(self.lm_head, hidden_states,
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -25,7 +25,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +3/-6; `vllm/model_executor/models/granitemoe.py` modified +3/-6; `vllm/model_executor/models/granitemoeshared.py` modified +3/-6; `vllm/model_executor/models/granite_speech.py` modified +1/-6; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25400 - [V1] Remove V0 code paths for Hybrid models

- Link: https://github.com/vllm-project/vllm/pull/25400
- Status/date: merged / 2025-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `a903669e10cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 31 files, +359/-2303, 4380 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +6/-73 (79 lines); hunks: -9,19 +9,15; -30,10 +26,7; symbols: forward, get_mamba_state_dtype_from_config, touching `forward, get_mamba_state_dtype_from_config`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +6/-73 (79 lines); hunks: -9,19 +9,15; -30,10 +26,7; symbols: forward, get_mamba_state_dtype_from_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -9,19 +9,15 @@
-from vllm import envs
-from vllm.forward_context import get_forward_context
-from vllm.model_executor.layers.mamba.mamba2_metadata import (
-    Mamba2Metadata, prepare_mamba2_metadata)
@@ -30,10 +26,7 @@
-from vllm.model_executor.models.mamba_cache import (MambaCacheManager,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +6/-73
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25496 - [CI/Build] Fix and re-enable v1 PP test on CI

- Link: https://github.com/vllm-project/vllm/pull/25496
- Status/date: merged / 2025-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `ae002924e96b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +0/-24, 115 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-7 (7 lines); hunks: -308,21 +308,18 @@ def forward(; -475,10 +472,6 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors, load_weights, touching `forward, make_empty_intermediate_tensors, load_weights`; `vllm/model_executor/models/granitemoe.py` modified +0/-7 (7 lines); hunks: -298,17 +298,14 @@ def forward(; -523,10 +520,6 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors, load_weights, touching `forward, make_empty_intermediate_tensors, load_weights`; `vllm/model_executor/models/granitemoeshared.py` modified +0/-7 (7 lines); hunks: -195,17 +195,14 @@ def forward(; -323,10 +320,6 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors, load_weights, touching `forward, make_empty_intermediate_tensors, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-7 (7 lines); hunks: -308,21 +308,18 @@ def forward(; -475,10 +472,6 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors, load_weights
  - `vllm/model_executor/models/granitemoe.py` modified +0/-7 (7 lines); hunks: -298,17 +298,14 @@ def forward(; -523,10 +520,6 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors, load_weights
  - `vllm/model_executor/models/granitemoeshared.py` modified +0/-7 (7 lines); hunks: -195,17 +195,14 @@ def forward(; -323,10 +320,6 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -308,21 +308,18 @@ def forward(
-            residual = None
-            residual = intermediate_tensors["residual"]
-                "residual": residual
@@ -475,10 +472,6 @@ def make_empty_intermediate_tensors(
-            "residual":
-            torch.zeros((batch_size, self.config.hidden_size),
diff -- vllm/model_executor/models/granitemoe.py
@@ -298,17 +298,14 @@ def forward(
-            residual = None
-            residual = intermediate_tensors["residual"]
-                "residual": residual
@@ -523,10 +520,6 @@ def make_empty_intermediate_tensors(
-            "residual":
-            torch.zeros((batch_size, self.config.hidden_size),
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -195,17 +195,14 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-7; `vllm/model_executor/models/granitemoe.py` modified +0/-7; `vllm/model_executor/models/granitemoeshared.py` modified +0/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25580 - [Docs] Enable `fail_on_warning` for the docs build in CI

- Link: https://github.com/vllm-project/vllm/pull/25580
- Status/date: merged / 2025-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`; associated commits `8c853050e7da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +81/-87, 325 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +5/-5 (10 lines); hunks: -278,11 +278,11 @@ def _get_delta_message_with_both_bounds(; symbols: _get_delta_message_with_both_bounds, touching `_get_delta_message_with_both_bounds`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +5/-5 (10 lines); hunks: -278,11 +278,11 @@ def _get_delta_message_with_both_bounds(; symbols: _get_delta_message_with_both_bounds
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -278,11 +278,11 @@ def _get_delta_message_with_both_bounds(
-            delta_text (str): Text to consider and parse content from.
-            reasoning_content (str): reasoning content from current_text.
-            response_content (str): response content from current_text.
-            current_text (str): The full previous + delta text.
-            response_seq_len(str): Len of the complete response sequence used.
+            delta_text: Text to consider and parse content from.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25554 - [Model] Add optional parameter to reasoning parser constructor

- Link: https://github.com/vllm-project/vllm/pull/25554
- Status/date: merged / 2025-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`; associated commits `b8d9e4a326f5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +15/-15, 90 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +2/-2 (4 lines); hunks: -24,8 +24,8 @@ class GraniteReasoningParser(ReasoningParser):; symbols: GraniteReasoningParser, __init__, touching `GraniteReasoningParser, __init__`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +2/-2 (4 lines); hunks: -24,8 +24,8 @@ class GraniteReasoningParser(ReasoningParser):; symbols: GraniteReasoningParser, __init__
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -24,8 +24,8 @@ class GraniteReasoningParser(ReasoningParser):
-    def __init__(self, tokenizer: PreTrainedTokenizerBase):
-        super().__init__(tokenizer)
+    def __init__(self, tokenizer: PreTrainedTokenizerBase, *args, **kwargs):
+        super().__init__(tokenizer, *args, **kwargs)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16229 - [Bugfix] Merge MM embeddings by index instead of token IDs

- Link: https://github.com/vllm-project/vllm/pull/16229
- Status/date: merged / 2025-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `27d7638b9476`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 80 files, +965/-1138, 3818 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +21/-13 (34 lines); hunks: -52,8 +52,7; -720,6 +719,9 @@ def _process_audio_input(; symbols: _process_audio_input, get_language_model, get_multimodal_embeddings, get_input_embeddings, touching `_process_audio_input, get_language_model, get_multimodal_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +21/-13 (34 lines); hunks: -52,8 +52,7; -720,6 +719,9 @@ def _process_audio_input(; symbols: _process_audio_input, get_language_model, get_multimodal_embeddings, get_input_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -52,8 +52,7 @@
-from .utils import (AutoWeightsLoader, embed_multimodal,
-                    init_vllm_registered_model, maybe_prefix)
+from .utils import AutoWeightsLoader, init_vllm_registered_model, maybe_prefix
@@ -720,6 +719,9 @@ def _process_audio_input(
+    def get_language_model(self) -> torch.nn.Module:
+        return self.language_model
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +21/-13
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24982 - [Bugfix][WideEP] Apply TP Attn + EP MoE fix to other models

- Link: https://github.com/vllm-project/vllm/pull/24982
- Status/date: merged / 2025-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `a5354b3ed247`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +541/-376, 1804 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +28/-10 (38 lines); hunks: -29,12 +29,13; -48,6 +49,7; symbols: __init__, forward, GraniteMoeDecoderLayer, touching `__init__, forward, GraniteMoeDecoderLayer`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +28/-10 (38 lines); hunks: -29,12 +29,13; -48,6 +49,7; symbols: __init__, forward, GraniteMoeDecoderLayer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -29,12 +29,13 @@
-from transformers.models.granitemoe import GraniteMoeConfig
-from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
+from vllm.distributed import (get_pp_group,
+                              get_tensor_model_parallel_world_size,
+                              tensor_model_parallel_all_gather)
@@ -48,6 +49,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +28/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25331 - [V0 Deprecation][Models] Remove all V0 condition for mm embeddings merge

- Link: https://github.com/vllm-project/vllm/pull/25331
- Status/date: merged / 2025-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `bd51f78e39e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +13/-809, 1283 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +0/-11 (11 lines); hunks: -765,17 +765,6 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +0/-11 (11 lines); hunks: -765,17 +765,6 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -765,17 +765,6 @@ def forward(
-        # NOTE: In v1, inputs_embeds is always generated at model runner, this
-        # condition is for v0 compatibility.
-        elif inputs_embeds is None:
-            audio_embeds = self.get_multimodal_embeddings(**kwargs)
-            inputs_embeds = self.get_input_embeddings(
-                input_ids,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +0/-11
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25271 - Move`VllmConfig` from `config/__init__.py` to `config/vllm.py`

- Link: https://github.com/vllm-project/vllm/pull/25271
- Status/date: merged / 2025-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `61aedb5ffe05`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +964/-905, 2200 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-2 (3 lines); hunks: -41,8 +41,7; `vllm/model_executor/models/granitemoe.py` modified +1/-2 (3 lines); hunks: -42,8 +42,7; `vllm/model_executor/models/granitemoeshared.py` modified +1/-2 (3 lines); hunks: -21,8 +21,7.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-2 (3 lines); hunks: -41,8 +41,7
  - `vllm/model_executor/models/granitemoe.py` modified +1/-2 (3 lines); hunks: -42,8 +42,7
  - `vllm/model_executor/models/granitemoeshared.py` modified +1/-2 (3 lines); hunks: -21,8 +21,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -41,8 +41,7 @@
-from vllm.model_executor.layers.quantization.base_config import (
-    QuantizationConfig)
+from vllm.model_executor.layers.quantization import QuantizationConfig
diff -- vllm/model_executor/models/granitemoe.py
@@ -42,8 +42,7 @@
-from vllm.model_executor.layers.quantization.base_config import (
-    QuantizationConfig)
+from vllm.model_executor.layers.quantization import QuantizationConfig
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -21,8 +21,7 @@
-from vllm.model_executor.layers.quantization.base_config import (
-    QuantizationConfig)
+from vllm.model_executor.layers.quantization import QuantizationConfig
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-2; `vllm/model_executor/models/granitemoe.py` modified +1/-2; `vllm/model_executor/models/granitemoeshared.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26117 - [Model] Use `merge_by_field_config` for MM models (G)

- Link: https://github.com/vllm-project/vllm/pull/26117
- Status/date: merged / 2025-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `39b643dc1ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +56/-108, 365 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +3/-4 (7 lines); hunks: -168,10 +168,8 @@ def _call_hf_processor(; -527,6 +525,7 @@ class GraniteSpeechForConditionalGeneration(; symbols: _call_hf_processor, GraniteSpeechForConditionalGeneration, touching `_call_hf_processor, GraniteSpeechForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +3/-4 (7 lines); hunks: -168,10 +168,8 @@ def _call_hf_processor(; -527,6 +525,7 @@ class GraniteSpeechForConditionalGeneration(; symbols: _call_hf_processor, GraniteSpeechForConditionalGeneration
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -168,10 +168,8 @@ def _call_hf_processor(
-            processed_outputs["audio_embed_sizes"] = [
-                torch.sum(indices == audio_token_index).item()
-                for indices in processed_outputs["input_ids"]
-            ]
+            processed_outputs["audio_embed_sizes"] = (
+                processed_outputs["input_ids"] == audio_token_index).sum(-1)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +3/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25631 - [Multi Modal] Configurable MM Profiling

- Link: https://github.com/vllm-project/vllm/pull/25631
- Status/date: merged / 2025-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `79aa244678df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 60 files, +654/-99, 2421 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +5/-0 (5 lines); hunks: -33,6 +33,7; -183,13 +184,17 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +5/-0 (5 lines); hunks: -33,6 +33,7; -183,13 +184,17 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -33,6 +33,7 @@
+from vllm.config.multimodal import BaseDummyOptions
@@ -183,13 +184,17 @@ def get_dummy_mm_data(
+        mm_options: Optional[Mapping[str, BaseDummyOptions]] = None,
+        audio_overrides = mm_options.get("audio") if mm_options else None
+                overrides=audio_overrides,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25752 - [V1] [Hybrid] Mamba2 Automatic Prefix Caching

- Link: https://github.com/vllm-project/vllm/pull/25752
- Status/date: merged / 2025-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `ea507c3a93fe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +917/-147, 1668 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +0/-5 (5 lines); hunks: -549,13 +549,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +0/-5 (5 lines); hunks: -549,13 +549,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -549,13 +549,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        cache_config = vllm_config.cache_config
-        if cache_config.enable_prefix_caching:
-            raise RuntimeError(
-                "GraniteMoeHybrid currently does not support prefix caching")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +0/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26247 - Convert formatting to use `ruff` instead of `yapf` + `isort`

- Link: https://github.com/vllm-project/vllm/pull/26247
- Status/date: merged / 2025-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_granite.py`, `tests/models/multimodal/generation/test_granite_speech.py`, `tests/reasoning/test_granite_reasoning_parser.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py` and 9 files; associated commits `d6953beb91da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1508 files, +83935/-68959, 272044 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +61/-53 (114 lines); hunks: -7,8 +7,7; -34,26 +33,26 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args...; symbols: __init__, extract_reasoning_content, extract_reasoning_content_streaming, _is_reasoning_start_substr, touching `__init__, extract_reasoning_content, extract_reasoning_content_streaming`; `tests/models/multimodal/generation/test_granite_speech.py` modified +39/-34 (73 lines); hunks: -10,8 +10,7; -64,50 +63,49 @@ def run_test(; symbols: run_test, test_models, touching `run_test, test_models`; `tests/reasoning/test_granite_reasoning_parser.py` modified +22/-26 (48 lines); hunks: -11,8 +11,7; -27,14 +26,12; symbols: test_reasoning, test_streaming_subcases, touching `test_reasoning, test_streaming_subcases`; `tests/models/language/generation/test_granite.py` modified +4/-2 (6 lines); hunks: -26,11 +26,13 @@ def test_models(; symbols: test_models, touching `test_models`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +61/-53 (114 lines); hunks: -7,8 +7,7; -34,26 +33,26 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args...; symbols: __init__, extract_reasoning_content, extract_reasoning_content_streaming, _is_reasoning_start_substr
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +39/-34 (73 lines); hunks: -10,8 +10,7; -64,50 +63,49 @@ def run_test(; symbols: run_test, test_models
  - `tests/reasoning/test_granite_reasoning_parser.py` modified +22/-26 (48 lines); hunks: -11,8 +11,7; -27,14 +26,12; symbols: test_reasoning, test_streaming_subcases
  - `tests/models/language/generation/test_granite.py` modified +4/-2 (6 lines); hunks: -26,11 +26,13 @@ def test_models(; symbols: test_models
  - `vllm/model_executor/models/granite.py` modified +0/-0 (0 lines)
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -7,8 +7,7 @@
-from vllm.entrypoints.openai.protocol import (ChatCompletionRequest,
-                                              DeltaMessage)
+from vllm.entrypoints.openai.protocol import ChatCompletionRequest, DeltaMessage
@@ -34,26 +33,26 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args, **kwargs):
-            rf"{self.think_start_expr}(.*?){self.response_start_expr}(.*)",
-            re.DOTALL)
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -10,8 +10,7 @@
-from ....conftest import (AudioTestAssets, HfRunner, PromptAudioInput,
-                          VllmRunner)
+from ....conftest import AudioTestAssets, HfRunner, PromptAudioInput, VllmRunner
@@ -64,50 +63,49 @@ def run_test(
-            model,
-            runner="generate",
diff -- tests/reasoning/test_granite_reasoning_parser.py
@@ -11,8 +11,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +61/-53; `vllm/model_executor/models/granite.py` modified +0/-0; `vllm/model_executor/models/granite_speech.py` modified +0/-0; `vllm/model_executor/models/granitemoe.py` modified +0/-0; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-0
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +39/-34; `tests/reasoning/test_granite_reasoning_parser.py` modified +22/-26; `tests/models/language/generation/test_granite.py` modified +4/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`, `tests/reasoning/test_granite_reasoning_parser.py`, `tests/models/language/generation/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26633 - Update `Optional[x]` -> `x | None` and `Union[x, y]` to `x | y`

- Link: https://github.com/vllm-project/vllm/pull/26633
- Status/date: merged / 2025-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py` and 7 files; associated commits `8fcaaf6a165e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 944 files, +9491/-10122, 61484 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +16/-17 (33 lines); hunks: -4,7 +4,6; -50,9 +49,9 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `vllm/model_executor/models/granite.py` modified +15/-15 (30 lines); hunks: -26,7 +26,7; -73,7 +73,7 @@ def __init__(; symbols: __init__, GraniteDecoderLayer, get_input_embeddings, touching `__init__, GraniteDecoderLayer, get_input_embeddings`; `vllm/model_executor/models/granite_speech.py` modified +14/-14 (28 lines); hunks: -26,7 +26,7; -92,7 +92,7 @@ class GraniteSpeechAudioInputs(TensorSchema):; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_supported_mm_limits, get_dummy_mm_data, touching `GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_supported_mm_limits`; `vllm/model_executor/models/granitemoe.py` modified +13/-13 (26 lines); hunks: -26,7 +26,7; -79,9 +79,9 @@ def __init__(; symbols: __init__, forward, compute_logits, touching `__init__, forward, compute_logits`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +16/-17 (33 lines); hunks: -4,7 +4,6; -50,9 +49,9 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/granite.py` modified +15/-15 (30 lines); hunks: -26,7 +26,7; -73,7 +73,7 @@ def __init__(; symbols: __init__, GraniteDecoderLayer, get_input_embeddings
  - `vllm/model_executor/models/granite_speech.py` modified +14/-14 (28 lines); hunks: -26,7 +26,7; -92,7 +92,7 @@ class GraniteSpeechAudioInputs(TensorSchema):; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_supported_mm_limits, get_dummy_mm_data
  - `vllm/model_executor/models/granitemoe.py` modified +13/-13 (26 lines); hunks: -26,7 +26,7; -79,9 +79,9 @@ def __init__(; symbols: __init__, forward, compute_logits
  - `vllm/model_executor/models/granitemoeshared.py` modified +8/-9 (17 lines); hunks: -8,7 +8,6; -41,7 +40,7 @@ class GraniteMoeSharedMLP(nn.Module):; symbols: GraniteMoeSharedMLP, __init__, GraniteMoeSharedDecoderLayer, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -4,7 +4,6 @@
-from typing import Optional
@@ -50,9 +49,9 @@ def __init__(
-        model_config: Optional[ModelConfig] = None,
-        cache_config: Optional[CacheConfig] = None,
-        quant_config: Optional[QuantizationConfig] = None,
+        model_config: ModelConfig | None = None,
diff -- vllm/model_executor/models/granite.py
@@ -26,7 +26,7 @@
-from typing import Any, Optional, Union
+from typing import Any
@@ -73,7 +73,7 @@ def __init__(
-        quant_config: Optional[QuantizationConfig] = None,
+        quant_config: QuantizationConfig | None = None,
@@ -113,11 +113,11 @@ def __init__(
diff -- vllm/model_executor/models/granite_speech.py
@@ -26,7 +26,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +16/-17; `vllm/model_executor/models/granite.py` modified +15/-15; `vllm/model_executor/models/granite_speech.py` modified +14/-14; `vllm/model_executor/models/granitemoe.py` modified +13/-13; `vllm/model_executor/models/granitemoeshared.py` modified +8/-9; `vllm/reasoning/granite_reasoning_parser.py` modified +3/-4
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +3/-4
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26944 - Granite 4.0 quark quantization support

- Link: https://github.com/vllm-project/vllm/pull/26944
- Status/date: merged / 2025-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `70022ffc002d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +75/-0, 107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +75/-0 (75 lines); hunks: -330,6 +330,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -405,6 +406,33 @@ def forward(; symbols: __init__, forward, get_expert_mapping, load_weights, touching `__init__, forward, get_expert_mapping`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +75/-0 (75 lines); hunks: -330,6 +330,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -405,6 +406,33 @@ def forward(; symbols: __init__, forward, get_expert_mapping, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -330,6 +330,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.quant_config = quant_config
@@ -405,6 +406,33 @@ def forward(
+    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
+        # Params for weights, fp8 weight scales, fp8 activation scales
+        # (param_name, weight_name, expert_id, shard_id)
+        # layers.0.block_sparse_moe.expert_0.input_linear.input_scale
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +75/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27339 - [Hybrid] Added supports_mamba_prefix_caching Protocol

- Link: https://github.com/vllm-project/vllm/pull/27339
- Status/date: merged / 2025-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `9273754222d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +93/-20, 240 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +15/-2 (17 lines); hunks: -34,7 +34,14; -584,7 +591,13 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_quant_expert, GraniteMoeHybridForCausalLM, touching `_load_quant_expert, GraniteMoeHybridForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +15/-2 (17 lines); hunks: -34,7 +34,14; -584,7 +591,13 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_quant_expert, GraniteMoeHybridForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -34,7 +34,14 @@
-from .interfaces import HasInnerState, IsHybrid, SupportsLoRA, SupportsPP, SupportsQuant
+from .interfaces import (
+    HasInnerState,
+    IsHybrid,
+    SupportsLoRA,
+    SupportsMambaPrefixCaching,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +15/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24455 - [Model, Core] Support Granite Speech & LoRA for STT

- Link: https://github.com/vllm-project/vllm/pull/24455
- Status/date: merged / 2025-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `b7cbc2541691`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +169/-8, 263 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +97/-2 (99 lines); hunks: -26,15 +26,17; -57,6 +59,8; symbols: GraniteSpeechAudioInputs, GraniteSpeechForConditionalGeneration, get_mm_mapping, get_generation_prompt, touching `GraniteSpeechAudioInputs, GraniteSpeechForConditionalGeneration, get_mm_mapping`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +97/-2 (99 lines); hunks: -26,15 +26,17; -57,6 +59,8; symbols: GraniteSpeechAudioInputs, GraniteSpeechForConditionalGeneration, get_mm_mapping, get_generation_prompt
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -26,15 +26,17 @@
-from typing import Annotated
+from typing import Annotated, Literal, cast
+import numpy as np
-from vllm.config import CacheConfig, VllmConfig
+from vllm.config import CacheConfig, ModelConfig, SpeechToTextConfig, VllmConfig
+from vllm.inputs.data import PromptType
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +97/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28092 - [Refactor] Lazy-loaded reasoning_parser

- Link: https://github.com/vllm-project/vllm/pull/28092
- Status/date: merged / 2025-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`; associated commits `e261d37c9a5e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +206/-99, 588 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +1/-2 (3 lines); hunks: -8,12 +8,11; symbols: GraniteReasoningParser, touching `GraniteReasoningParser`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +1/-2 (3 lines); hunks: -8,12 +8,11; symbols: GraniteReasoningParser
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -8,12 +8,11 @@
-from vllm.reasoning import ReasoningParser, ReasoningParserManager
+from vllm.reasoning import ReasoningParser
-@ReasoningParserManager.register_module("granite")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27752 - `reasoning_content` -> `reasoning`

- Link: https://github.com/vllm-project/vllm/pull/27752
- Status/date: merged / 2025-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_granite_reasoning_parser.py`, `vllm/reasoning/granite_reasoning_parser.py`; associated commits `d9ab1ad9d1be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +428/-438, 2731 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +41/-47 (88 lines); hunks: -49,7 +49,7 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args,...; -67,12 +67,12 @@ def extract_reasoning_content(; symbols: __init__, extract_reasoning_content, extract_reasoning, extract_reasoning_content_streaming, touching `__init__, extract_reasoning_content, extract_reasoning`; `tests/reasoning/test_granite_reasoning_parser.py` modified +24/-24 (48 lines); hunks: -12,37 +12,37; -141,7 +141,7 @@ def test_reasoning(; symbols: test_reasoning, test_streaming_subcases, touching `test_reasoning, test_streaming_subcases`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +41/-47 (88 lines); hunks: -49,7 +49,7 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args,...; -67,12 +67,12 @@ def extract_reasoning_content(; symbols: __init__, extract_reasoning_content, extract_reasoning, extract_reasoning_content_streaming
  - `tests/reasoning/test_granite_reasoning_parser.py` modified +24/-24 (48 lines); hunks: -12,37 +12,37; -141,7 +141,7 @@ def test_reasoning(; symbols: test_reasoning, test_streaming_subcases
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -49,7 +49,7 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args, **kwargs):
-    def extract_reasoning_content(
+    def extract_reasoning(
@@ -67,12 +67,12 @@ def extract_reasoning_content(
-        reasoning_content, response_content = re_match[0]
+        reasoning, response_content = re_match[0]
-            return reasoning_content, None
diff -- tests/reasoning/test_granite_reasoning_parser.py
@@ -12,37 +12,37 @@
-    "reasoning_content": "This is a reasoning section",
+    "reasoning": "This is a reasoning section",
-    "reasoning_content": "This is a reasoning section",
+    "reasoning": "This is a reasoning section",
-    "reasoning_content": None,
+    "reasoning": None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +41/-47
  - tests: `tests/reasoning/test_granite_reasoning_parser.py` modified +24/-24
- Risk and verification: The selected diff files include tests in `tests/reasoning/test_granite_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28382 - [LoRA][1/N]Remove LoRA extra vocab

- Link: https://github.com/vllm-project/vllm/pull/28382
- Status/date: merged / 2025-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `9d1c47470430`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +197/-754, 2645 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoeshared.py` modified +5/-23 (28 lines); hunks: -25,7 +25,6; -159,23 +158,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoe.py` modified +4/-23 (27 lines); hunks: -50,7 +50,6; -296,22 +295,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoehybrid.py` modified +5/-22 (27 lines); hunks: -25,7 +25,6; -334,22 +333,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoeshared.py` modified +5/-23 (28 lines); hunks: -25,7 +25,6; -159,23 +158,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/model_executor/models/granitemoe.py` modified +4/-23 (27 lines); hunks: -50,7 +50,6; -296,22 +295,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/model_executor/models/granitemoehybrid.py` modified +5/-22 (27 lines); hunks: -25,7 +25,6; -334,22 +333,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -25,7 +25,6 @@
-    DEFAULT_VOCAB_PADDING_SIZE,
@@ -159,23 +158,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        lora_config = vllm_config.lora_config
-        lora_vocab = (
-            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
-            if lora_config
diff -- vllm/model_executor/models/granitemoe.py
@@ -50,7 +50,6 @@
-    DEFAULT_VOCAB_PADDING_SIZE,
@@ -296,22 +295,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        lora_config = vllm_config.lora_config
-        lora_vocab = (
-            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
-            if lora_config
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -25,7 +25,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoeshared.py` modified +5/-23; `vllm/model_executor/models/granitemoe.py` modified +4/-23; `vllm/model_executor/models/granitemoehybrid.py` modified +5/-22
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoeshared.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27733 - [BugFix]: --enable-lora with model granite-4.0-micro crash

- Link: https://github.com/vllm-project/vllm/pull/27733
- Status/date: merged / 2025-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `1761dea1a856`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +3/-0 (3 lines); hunks: -605,6 +605,9 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM, touching `GraniteMoeHybridForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +3/-0 (3 lines); hunks: -605,6 +605,9 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -605,6 +605,9 @@ class GraniteMoeHybridForCausalLM(
+        "conv1d": ["conv1d"],
+        "in_proj": ["in_proj"],
+        "input_linear": ["input_linear"],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27583 - Rename clashing method names for vLLM model protocol

- Link: https://github.com/vllm-project/vllm/pull/27583
- Status/date: merged / 2025-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `97d1c99302df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 164 files, +574/-583, 4116 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +4/-4 (8 lines); hunks: -318,7 +318,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -332,7 +332,7 @@ def forward(; symbols: __init__, get_input_embeddings, embed_input_ids, forward, touching `__init__, get_input_embeddings, embed_input_ids`; `vllm/model_executor/models/granite_speech.py` modified +4/-4 (8 lines); hunks: -767,7 +767,7 @@ def _process_audio_input(; -779,7 +779,7 @@ def get_multimodal_embeddings(; symbols: _process_audio_input, get_language_model, get_multimodal_embeddings, embed_multimodal, touching `_process_audio_input, get_language_model, get_multimodal_embeddings`; `vllm/model_executor/models/granitemoe.py` modified +4/-4 (8 lines); hunks: -315,7 +315,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -329,7 +329,7 @@ def forward(; symbols: __init__, get_input_embeddings, embed_input_ids, forward, touching `__init__, get_input_embeddings, embed_input_ids`; `vllm/model_executor/models/granitemoehybrid.py` modified +4/-4 (8 lines); hunks: -366,7 +366,7 @@ def get_layer(prefix: str):; -380,7 +380,7 @@ def forward(; symbols: get_layer, get_input_embeddings, embed_input_ids, forward, touching `get_layer, get_input_embeddings, embed_input_ids`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +4/-4 (8 lines); hunks: -318,7 +318,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -332,7 +332,7 @@ def forward(; symbols: __init__, get_input_embeddings, embed_input_ids, forward
  - `vllm/model_executor/models/granite_speech.py` modified +4/-4 (8 lines); hunks: -767,7 +767,7 @@ def _process_audio_input(; -779,7 +779,7 @@ def get_multimodal_embeddings(; symbols: _process_audio_input, get_language_model, get_multimodal_embeddings, embed_multimodal
  - `vllm/model_executor/models/granitemoe.py` modified +4/-4 (8 lines); hunks: -315,7 +315,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -329,7 +329,7 @@ def forward(; symbols: __init__, get_input_embeddings, embed_input_ids, forward
  - `vllm/model_executor/models/granitemoehybrid.py` modified +4/-4 (8 lines); hunks: -366,7 +366,7 @@ def get_layer(prefix: str):; -380,7 +380,7 @@ def forward(; symbols: get_layer, get_input_embeddings, embed_input_ids, forward
  - `vllm/model_executor/models/granitemoeshared.py` modified +4/-4 (8 lines); hunks: -182,7 +182,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -196,7 +196,7 @@ def forward(; symbols: __init__, get_input_embeddings, embed_input_ids, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -318,7 +318,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
@@ -332,7 +332,7 @@ def forward(
-                hidden_states = self.get_input_embeddings(input_ids)
+                hidden_states = self.embed_input_ids(input_ids)
@@ -473,8 +473,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
diff -- vllm/model_executor/models/granite_speech.py
@@ -767,7 +767,7 @@ def _process_audio_input(
-    def get_multimodal_embeddings(
+    def embed_multimodal(
@@ -779,7 +779,7 @@ def get_multimodal_embeddings(
-    def get_input_embeddings(
+    def embed_input_ids(
@@ -790,9 +790,9 @@ def get_input_embeddings(
diff -- vllm/model_executor/models/granitemoe.py
@@ -315,7 +315,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +4/-4; `vllm/model_executor/models/granite_speech.py` modified +4/-4; `vllm/model_executor/models/granitemoe.py` modified +4/-4; `vllm/model_executor/models/granitemoehybrid.py` modified +4/-4; `vllm/model_executor/models/granitemoeshared.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28587 - [Hybrid][torch.compile] Refactor mamba2 forward to avoid obscuring linear projections under custom op

- Link: https://github.com/vllm-project/vllm/pull/28587
- Status/date: merged / 2025-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `1395461f5fb7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +90/-88, 333 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -115,8 +115,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -115,8 +115,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -115,8 +115,7 @@ def forward(
-        output = torch.empty_like(hidden_states)
-        self.mamba(hidden_states, output)
+        output = self.mamba(hidden_states)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28542 - Update `rope_scaling` to `rope_parameters` in preparation for Transformers v5

- Link: https://github.com/vllm-project/vllm/pull/28542
- Status/date: merged / 2025-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `a8b70304d684`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 104 files, +544/-912, 4603 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-16 (17 lines); hunks: -26,7 +26,6; -112,8 +111,6 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoe.py` modified +3/-10 (13 lines); hunks: -141,8 +141,7 @@ def __init__(; -172,7 +171,6 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoeshared.py` modified +1/-5 (6 lines); hunks: -84,16 +84,12 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-4 (5 lines); hunks: -274,10 +274,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-16 (17 lines); hunks: -26,7 +26,6; -112,8 +111,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/granitemoe.py` modified +3/-10 (13 lines); hunks: -141,8 +141,7 @@ def __init__(; -172,7 +171,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/granitemoeshared.py` modified +1/-5 (6 lines); hunks: -84,16 +84,12 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-4 (5 lines); hunks: -274,10 +274,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -26,7 +26,6 @@
-from typing import Any
@@ -112,8 +111,6 @@ def __init__(
-        rope_theta: float = 10000,
-        rope_scaling: dict[str, Any] | None = None,
@@ -143,7 +140,6 @@ def __init__(
-        self.rope_theta = rope_theta
diff -- vllm/model_executor/models/granitemoe.py
@@ -141,8 +141,7 @@ def __init__(
-        rope_theta: float = 10000,
-        rope_scaling: dict[str, Any] | None = None,
+        rope_parameters: dict[str, Any] | None = None,
@@ -172,7 +171,6 @@ def __init__(
-        self.rope_theta = rope_theta
@@ -194,9 +192,8 @@ def __init__(
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -84,16 +84,12 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-16; `vllm/model_executor/models/granitemoe.py` modified +3/-10; `vllm/model_executor/models/granitemoeshared.py` modified +1/-5; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28545 - [LoRA][2/2]Remove LoRA extra vocab

- Link: https://github.com/vllm-project/vllm/pull/28545
- Status/date: merged / 2025-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `9875be643187`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +133/-528, 1537 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +5/-29 (34 lines); hunks: -47,7 +47,6; -276,29 +275,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +5/-29 (34 lines); hunks: -47,7 +47,6; -276,29 +275,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -47,7 +47,6 @@
-    DEFAULT_VOCAB_PADDING_SIZE,
@@ -276,29 +275,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        lora_config = vllm_config.lora_config
-        lora_vocab = (
-            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
-            if lora_config
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +5/-29
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29342 - [Attention] Remove imports from `vllm/attention/__init__.py`

- Link: https://github.com/vllm-project/vllm/pull/29342
- Status/date: merged / 2025-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `430dd4d9eb7e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +120/-121, 923 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -31,7 +31,7; `vllm/model_executor/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -31,7 +31,7.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -31,7 +31,7
  - `vllm/model_executor/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -31,7 +31,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -31,7 +31,7 @@
-from vllm.attention import Attention
+from vllm.attention.layer import Attention
diff -- vllm/model_executor/models/granitemoe.py
@@ -31,7 +31,7 @@
-from vllm.attention import Attention
+from vllm.attention.layer import Attention
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-1; `vllm/model_executor/models/granitemoe.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29611 - [LoRA] Cleanup LoRA unused code

- Link: https://github.com/vllm-project/vllm/pull/29611
- Status/date: merged / 2025-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `39e63dec7c75`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +126/-173, 1002 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -400,7 +400,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: GraniteForCausalLM, __init__, touching `GraniteForCausalLM, __init__`; `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -497,7 +497,6 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Support...; symbols: GraniteMoeForCausalLM, __init__, touching `GraniteMoeForCausalLM, __init__`; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -601,7 +601,6 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM, get_mamba_state_dtype_from_config, touching `GraniteMoeHybridForCausalLM, get_mamba_state_dtype_from_config`; `vllm/model_executor/models/granitemoeshared.py` modified +0/-1 (1 lines); hunks: -263,7 +263,6 @@ class GraniteMoeSharedForCausalLM(nn.Module, SupportsLoRA, S...; symbols: GraniteMoeSharedForCausalLM, __init__, touching `GraniteMoeSharedForCausalLM, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -400,7 +400,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):; symbols: GraniteForCausalLM, __init__
  - `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -497,7 +497,6 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, Support...; symbols: GraniteMoeForCausalLM, __init__
  - `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -601,7 +601,6 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM, get_mamba_state_dtype_from_config
  - `vllm/model_executor/models/granitemoeshared.py` modified +0/-1 (1 lines); hunks: -263,7 +263,6 @@ class GraniteMoeSharedForCausalLM(nn.Module, SupportsLoRA, S...; symbols: GraniteMoeSharedForCausalLM, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -400,7 +400,6 @@ class GraniteForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-    embedding_padding_modules = ["lm_head"]
diff -- vllm/model_executor/models/granitemoe.py
@@ -497,7 +497,6 @@ class GraniteMoeForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-    embedding_padding_modules = ["lm_head"]
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -601,7 +601,6 @@ class GraniteMoeHybridForCausalLM(
-    embedding_padding_modules = ["lm_head"]
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -263,7 +263,6 @@ class GraniteMoeSharedForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
-    embedding_padding_modules = ["lm_head"]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-1; `vllm/model_executor/models/granitemoe.py` modified +0/-1; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1; `vllm/model_executor/models/granitemoeshared.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29793 - [Chore] Move tokenizer initialization methods

- Link: https://github.com/vllm-project/vllm/pull/29793
- Status/date: merged / 2025-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `653591d5e73b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 51 files, +150/-129, 761 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +4/-4 (8 lines); hunks: -59,8 +59,8; -862,7 +862,7 @@ def get_generation_prompt(; symbols: get_generation_prompt, get_num_audio_tokens, touching `get_generation_prompt, get_num_audio_tokens`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +4/-4 (8 lines); hunks: -59,8 +59,8; -862,7 +862,7 @@ def get_generation_prompt(; symbols: get_generation_prompt, get_num_audio_tokens
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -59,8 +59,8 @@
-from vllm.transformers_utils.processor import cached_get_processor
-from vllm.transformers_utils.tokenizer import cached_get_tokenizer
+from vllm.tokenizers import cached_tokenizer_from_config
+from vllm.transformers_utils.processor import cached_processor_from_config
@@ -862,7 +862,7 @@ def get_generation_prompt(
-        tokenizer = cached_get_tokenizer(model_config.model)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30013 - [ROCm][CI][Bugfix] Fixing the `Multi-Modal Models Test (Extended) 1` group

- Link: https://github.com/vllm-project/vllm/pull/30013
- Status/date: merged / 2025-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `e96a6a6dca93`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +139/-9, 287 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +13/-2 (15 lines); hunks: -8,6 +8,7; -34,6 +35,12 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, set_attention_backend_for_rocm, run_test, test_models, touching `vllm_to_hf_output, set_attention_backend_for_rocm, run_test`; `vllm/v1/attention/backends/flex_attention.py` modified +13/-1 (14 lines); hunks: -31,6 +31,7; -927,7 +928,18 @@ def ensure_divisible(candidate: int, block_size: int) -> int:; symbols: ensure_divisible, touching `ensure_divisible`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +13/-2 (15 lines); hunks: -8,6 +8,7; -34,6 +35,12 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, set_attention_backend_for_rocm, run_test, test_models
  - `vllm/v1/attention/backends/flex_attention.py` modified +13/-1 (14 lines); hunks: -31,6 +31,7; -927,7 +928,18 @@ def ensure_divisible(candidate: int, block_size: int) -> int:; symbols: ensure_divisible
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -8,6 +8,7 @@
+from vllm.platforms import current_platform
@@ -34,6 +35,12 @@ def vllm_to_hf_output(
+@pytest.fixture(autouse=True)
+def set_attention_backend_for_rocm(monkeypatch):
+    if current_platform.is_rocm():
+        monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
diff -- vllm/v1/attention/backends/flex_attention.py
@@ -31,6 +31,7 @@
+from vllm.platforms import current_platform
@@ -927,7 +928,18 @@ def ensure_divisible(candidate: int, block_size: int) -> int:
-            max_shared_memory = device_props.shared_memory_per_block_optin
+            # ROCm doesn't expose shared_memory_per_block_optin attribute
+            # AMD GPUs typically have 64KB LDS (Local Data Share) per workgroup
+            if hasattr(device_props, "shared_memory_per_block_optin"):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +13/-2
  - runtime: `vllm/v1/attention/backends/flex_attention.py` modified +13/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #30170 - [Chore] Deprecate `SupportsMultiModal.merge_by_field_config`

- Link: https://github.com/vllm-project/vllm/pull/30170
- Status/date: merged / 2025-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `c46b932df2b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +23/-110, 568 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +0/-1 (1 lines); hunks: -564,7 +564,6 @@ class GraniteSpeechForConditionalGeneration(; symbols: GraniteSpeechForConditionalGeneration, touching `GraniteSpeechForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +0/-1 (1 lines); hunks: -564,7 +564,6 @@ class GraniteSpeechForConditionalGeneration(; symbols: GraniteSpeechForConditionalGeneration
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -564,7 +564,6 @@ class GraniteSpeechForConditionalGeneration(
-    merge_by_field_config = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30145 - [Renderer] Separate out `RendererConfig` from `ModelConfig`

- Link: https://github.com/vllm-project/vllm/pull/30145
- Status/date: merged / 2025-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `27f4c2fd46b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 105 files, +971/-799, 4859 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +8/-6 (14 lines); hunks: -34,7 +34,7; -840,7 +840,7 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_generation_prompt, get_num_audio_tokens, touching `get_mm_mapping, get_generation_prompt, get_num_audio_tokens`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +8/-6 (14 lines); hunks: -34,7 +34,7; -840,7 +840,7 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_generation_prompt, get_num_audio_tokens
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -34,7 +34,7 @@
-from vllm.config import CacheConfig, ModelConfig, SpeechToTextConfig, VllmConfig
+from vllm.config import CacheConfig, RendererConfig, SpeechToTextConfig, VllmConfig
@@ -840,7 +840,7 @@ def get_mm_mapping(self) -> MultiModelKeys:
-        model_config: ModelConfig,
+        renderer_config: RendererConfig,
@@ -861,7 +861,7 @@ def get_generation_prompt(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +8/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30199 - Revert "[Renderer] Separate out `RendererConfig` from `ModelConfig` (#30145)"

- Link: https://github.com/vllm-project/vllm/pull/30199
- Status/date: merged / 2025-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `e83b7e379c11`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 105 files, +799/-971, 4859 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +6/-8 (14 lines); hunks: -34,7 +34,7; -840,7 +840,7 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_generation_prompt, get_num_audio_tokens, touching `get_mm_mapping, get_generation_prompt, get_num_audio_tokens`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +6/-8 (14 lines); hunks: -34,7 +34,7; -840,7 +840,7 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_generation_prompt, get_num_audio_tokens
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -34,7 +34,7 @@
-from vllm.config import CacheConfig, RendererConfig, SpeechToTextConfig, VllmConfig
+from vllm.config import CacheConfig, ModelConfig, SpeechToTextConfig, VllmConfig
@@ -840,7 +840,7 @@ def get_mm_mapping(self) -> MultiModelKeys:
-        renderer_config: RendererConfig,
+        model_config: ModelConfig,
@@ -861,7 +861,7 @@ def get_generation_prompt(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +6/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30389 - Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim`

- Link: https://github.com/vllm-project/vllm/pull/30389
- Status/date: merged / 2025-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`; associated commits `cf3eacfe58fa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 83 files, +238/-292, 1379 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -160,7 +160,6 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -190,7 +190,6 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -271,7 +271,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -160,7 +160,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -190,7 +190,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -271,7 +271,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -160,7 +160,6 @@ def __init__(
-            rotary_dim=self.head_dim,
diff -- vllm/model_executor/models/granitemoe.py
@@ -190,7 +190,6 @@ def __init__(
-            rotary_dim=self.head_dim,
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -271,7 +271,6 @@ def __init__(
-                rotary_dim=self.head_dim,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-1; `vllm/model_executor/models/granitemoe.py` modified +0/-1; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30675 - [Refactor] [2/N] Move tool parsers into the vLLM main directory

- Link: https://github.com/vllm-project/vllm/pull/30675
- Status/date: merged / 2025-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; associated commits `2a1776b7ac4f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +288/-257, 1115 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/granite_20b_fc_tool_parser.py` renamed +4/-4 (8 lines); hunks: -19,17 +19,17.
- Code diff details:
  - `vllm/tool_parsers/granite_20b_fc_tool_parser.py` renamed +4/-4 (8 lines); hunks: -19,17 +19,17
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/granite_20b_fc_tool_parser.py
@@ -19,17 +19,17 @@
-from vllm.entrypoints.openai.tool_parsers.abstract_tool_parser import (
+from vllm.logger import init_logger
+from vllm.tokenizers import TokenizerLike
+from vllm.tool_parsers.abstract_tool_parser import (
-from vllm.entrypoints.openai.tool_parsers.utils import (
+from vllm.tool_parsers.utils import (
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/granite_20b_fc_tool_parser.py` renamed +4/-4
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30563 - [Attention] Update tests to remove deprecated env vars

- Link: https://github.com/vllm-project/vllm/pull/30563
- Status/date: merged / 2025-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `7eb6cb6c18a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +582/-449, 1924 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +9/-3 (12 lines); hunks: -35,10 +35,12 @@ def vllm_to_hf_output(; -53,6 +55,7 @@ def run_test(; symbols: vllm_to_hf_output, set_attention_backend_for_rocm, granite_speech_attention_config, run_test, touching `vllm_to_hf_output, set_attention_backend_for_rocm, granite_speech_attention_config`; `vllm/v1/attention/backends/rocm_attn.py` modified +1/-1 (2 lines); hunks: -165,7 +165,7 @@ def validate_head_size(cls, head_size: int) -> None:; symbols: validate_head_size, touching `validate_head_size`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +9/-3 (12 lines); hunks: -35,10 +35,12 @@ def vllm_to_hf_output(; -53,6 +55,7 @@ def run_test(; symbols: vllm_to_hf_output, set_attention_backend_for_rocm, granite_speech_attention_config, run_test
  - `vllm/v1/attention/backends/rocm_attn.py` modified +1/-1 (2 lines); hunks: -165,7 +165,7 @@ def validate_head_size(cls, head_size: int) -> None:; symbols: validate_head_size
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -35,10 +35,12 @@ def vllm_to_hf_output(
-@pytest.fixture(autouse=True)
-def set_attention_backend_for_rocm(monkeypatch):
+@pytest.fixture
+def granite_speech_attention_config():
+    """Return attention config for Granite Speech tests on ROCm."""
-        monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
diff -- vllm/v1/attention/backends/rocm_attn.py
@@ -165,7 +165,7 @@ def validate_head_size(cls, head_size: int) -> None:
-                "Set --attention-config.backend=FLEX_ATTENTION to use "
+                "Set --attention-backend=FLEX_ATTENTION to use "
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +9/-3
  - runtime: `vllm/v1/attention/backends/rocm_attn.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #30270 - [ROCm][CI][Bugfix] Multi-Modal Model Support Fixes and Attention Backend Improvements

- Link: https://github.com/vllm-project/vllm/pull/30270
- Status/date: merged / 2025-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `7b43db210c34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +109/-47, 361 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, granite_speech_attention_config, touching `vllm_to_hf_output, granite_speech_attention_config`; `vllm/model_executor/models/transformers/multimodal.py` modified +31/-1 (32 lines); hunks: -22,6 +22,7; -36,6 +37,7; symbols: MultiModalProcessingInfo, get_supported_mm_limits, embed_multimodal, get_mrope_input_positions, touching `MultiModalProcessingInfo, get_supported_mm_limits, embed_multimodal`; `vllm/platforms/rocm.py` modified +28/-14 (42 lines); hunks: -8,6 +8,7; -204,7 +205,7 @@ def get_attn_backend_cls(; symbols: get_attn_backend_cls, get_vit_attn_backend, touching `get_attn_backend_cls, get_vit_attn_backend`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, granite_speech_attention_config
  - `vllm/model_executor/models/transformers/multimodal.py` modified +31/-1 (32 lines); hunks: -22,6 +22,7; -36,6 +37,7; symbols: MultiModalProcessingInfo, get_supported_mm_limits, embed_multimodal, get_mrope_input_positions
  - `vllm/platforms/rocm.py` modified +28/-14 (42 lines); hunks: -8,6 +8,7; -204,7 +205,7 @@ def get_attn_backend_cls(; symbols: get_attn_backend_cls, get_vit_attn_backend
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -39,7 +39,7 @@ def vllm_to_hf_output(
-        return {"backend": "TRITON_ATTN"}
+        return {"backend": "ROCM_AITER_FA"}
diff -- vllm/model_executor/models/transformers/multimodal.py
@@ -22,6 +22,7 @@
+from vllm.logger import init_logger
@@ -36,6 +37,7 @@
+from vllm.platforms import current_platform
@@ -52,6 +54,8 @@
+logger = init_logger(__name__)
@@ -345,8 +349,29 @@ def embed_multimodal(self, **kwargs):
diff -- vllm/platforms/rocm.py
@@ -8,6 +8,7 @@
+from vllm.attention.backends.abstract import AttentionType
@@ -204,7 +205,7 @@ def get_attn_backend_cls(
-            logger.info_once("Using Sparse MLA backend on V1 engine.")
+            logger.info_once("Using Sparse MLA backend.")
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +1/-1
  - runtime: `vllm/model_executor/models/transformers/multimodal.py` modified +31/-1; `vllm/platforms/rocm.py` modified +28/-14
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #31104 - [BugFix] LoRA: Support loading base_layer of experts

- Link: https://github.com/vllm-project/vllm/pull/31104
- Status/date: merged / 2026-01-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `482914849cf9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +46/-3, 319 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -353,6 +353,7 @@ def _load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: _load_weights, touching `_load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -353,6 +353,7 @@ def _load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: _load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -353,6 +353,7 @@ def _load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]
+            self,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30593 - [Misc] Improve error messages for unsupported types and parameters

- Link: https://github.com/vllm-project/vllm/pull/30593
- Status/date: merged / 2026-01-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `0790f07695c7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +40/-16, 143 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +3/-1 (4 lines); hunks: -348,7 +348,9 @@ def __init__(self, config: PretrainedConfig, prefix: str = ""):; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +3/-1 (4 lines); hunks: -348,7 +348,9 @@ def __init__(self, config: PretrainedConfig, prefix: str = ""):; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -348,7 +348,9 @@ def __init__(self, config: PretrainedConfig, prefix: str = ""):
-                "Context size is either less than 0 or exceeds the max_pos_emb"
+                f"Context size should be > 0 and "
+                f"<= max_pos_emb ({self.max_pos_emb}), "
+                f"got {self.context_size}."
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31906 - [Bugfix] Fix Var Length Batched Padding in Granite Speech

- Link: https://github.com/vllm-project/vllm/pull/31906
- Status/date: merged / 2026-01-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `dc77cb7129b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +8/-3, 30 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +8/-3 (11 lines); hunks: -672,7 +672,13 @@ def _parse_and_validate_audio_input(; -724,13 +730,12 @@ def _pad_and_stack_input_features(; symbols: _parse_and_validate_audio_input, _pad_and_stack_input_features, touching `_parse_and_validate_audio_input, _pad_and_stack_input_features`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +8/-3 (11 lines); hunks: -672,7 +672,13 @@ def _parse_and_validate_audio_input(; -724,13 +730,12 @@ def _pad_and_stack_input_features(; symbols: _parse_and_validate_audio_input, _pad_and_stack_input_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -672,7 +672,13 @@ def _parse_and_validate_audio_input(
-            # differing in their respective numbers of audio features;
+            # differing in their respective numbers of audio features; when
+            # passed as a batch, we expect a list of 2D var len input features
+            # so unsqueeze them.
+            input_features = [
+                feat.unsqueeze(dim=0) for feat in input_features if feat.ndim == 2
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +8/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32240 - [Refactor] [6/N] to simplify the vLLM openai chat_completion serving architecture

- Link: https://github.com/vllm-project/vllm/pull/32240
- Status/date: merged / 2026-01-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; associated commits `fefce49807a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 128 files, +1310/-1097, 3603 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +4/-1 (5 lines); hunks: -6,7 +6,10; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +3/-1 (4 lines); hunks: -10,8 +10,10.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +4/-1 (5 lines); hunks: -6,7 +6,10
  - `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +3/-1 (4 lines); hunks: -10,8 +10,10
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -6,7 +6,10 @@
-from vllm.entrypoints.openai.protocol import ChatCompletionRequest, DeltaMessage
+from vllm.entrypoints.openai.chat_completion.protocol import (
+    ChatCompletionRequest,
+)
+from vllm.entrypoints.openai.engine.protocol import DeltaMessage
diff -- vllm/tool_parsers/granite_20b_fc_tool_parser.py
@@ -10,8 +10,10 @@
-from vllm.entrypoints.openai.protocol import (
+from vllm.entrypoints.openai.chat_completion.protocol import (
+)
+from vllm.entrypoints.openai.engine.protocol import (
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +4/-1; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32327 - [1/N] Reorganize multimodal processing code

- Link: https://github.com/vllm-project/vllm/pull/32327
- Status/date: merged / 2026-01-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `9ea07b41da16`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 76 files, +717/-670, 2419 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-1 (2 lines); hunks: -52,12 +52,12.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-1 (2 lines); hunks: -52,12 +52,12
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -52,12 +52,12 @@
+    BaseDummyInputsBuilder,
-from vllm.multimodal.profiling import BaseDummyInputsBuilder
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32641 - [2/N] Initialize MM components in context managers (E-H)

- Link: https://github.com/vllm-project/vllm/pull/32641
- Status/date: merged / 2026-01-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `e1a34c3a5d92`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +163/-191, 570 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +21/-22 (43 lines); hunks: -597,27 +597,29 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -770,9 +772,6 @@ def _process_audio_input(; symbols: __init__, _process_audio_input, get_language_model, embed_multimodal, touching `__init__, _process_audio_input, get_language_model`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +21/-22 (43 lines); hunks: -597,27 +597,29 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -770,9 +772,6 @@ def _process_audio_input(; symbols: __init__, _process_audio_input, get_language_model, embed_multimodal
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -597,27 +597,29 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        # The language model is typically a Granite LLM
-        self.language_model = init_vllm_registered_model(
-            vllm_config=vllm_config,
-            hf_config=config.text_config,
-            prefix=maybe_prefix(prefix, "language_model"),
-        )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +21/-22
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30877 - [V1][Hybrid] Mamba Prefix Caching with align mode

- Link: https://github.com/vllm-project/vllm/pull/30877
- Status/date: merged / 2026-01-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `5206e5e28c25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +1775/-129, 2824 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +6/-0 (6 lines); hunks: -19,6 +19,8; -641,6 +643,10 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__, touching `get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +6/-0 (6 lines); hunks: -19,6 +19,8; -641,6 +643,10 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -19,6 +19,8 @@
+    MambaStateCopyFunc,
+    MambaStateCopyFuncCalculator,
@@ -641,6 +643,10 @@ def get_mamba_state_shape_from_config(
+    @classmethod
+    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
+        return MambaStateCopyFuncCalculator.mamba2_state_copy_func()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- Link: https://github.com/vllm-project/vllm/pull/33063
- Status/date: merged / 2026-01-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `dcd80206b7a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 164 files, +243/-241, 2158 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -312,7 +312,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -528,7 +528,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward, touching `embed_input_ids, forward`; `vllm/model_executor/models/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -368,7 +368,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -685,7 +685,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward, touching `embed_input_ids, forward`; `vllm/model_executor/models/granitemoeshared.py` modified +2/-2 (4 lines); hunks: -183,7 +183,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -295,7 +295,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward, touching `embed_input_ids, forward`; `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -437,7 +437,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward, touching `embed_input_ids, forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -312,7 +312,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -528,7 +528,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward
  - `vllm/model_executor/models/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -368,7 +368,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -685,7 +685,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward
  - `vllm/model_executor/models/granitemoeshared.py` modified +2/-2 (4 lines); hunks: -183,7 +183,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -295,7 +295,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward
  - `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -437,7 +437,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward
  - `vllm/model_executor/models/granite_speech.py` modified +1/-1 (2 lines); hunks: -806,7 +806,7 @@ def embed_input_ids(; symbols: embed_input_ids, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -312,7 +312,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
@@ -528,7 +528,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -368,7 +368,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
@@ -685,7 +685,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -183,7 +183,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +2/-2; `vllm/model_executor/models/granitemoehybrid.py` modified +2/-2; `vllm/model_executor/models/granitemoeshared.py` modified +2/-2; `vllm/model_executor/models/granite.py` modified +1/-1; `vllm/model_executor/models/granite_speech.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- Link: https://github.com/vllm-project/vllm/pull/32064
- Status/date: merged / 2026-01-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`; associated commits `a608b4c6c2b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 151 files, +585/-527, 2850 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -31,11 +31,11; `vllm/model_executor/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -31,14 +31,14; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -9,11 +9,11.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -31,11 +31,11
  - `vllm/model_executor/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -31,14 +31,14
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -9,11 +9,11
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -31,11 +31,11 @@
-from vllm.attention.layer import Attention
+from vllm.model_executor.layers.attention import Attention
diff -- vllm/model_executor/models/granitemoe.py
@@ -31,14 +31,14 @@
-from vllm.attention.layer import Attention
+from vllm.model_executor.layers.attention import Attention
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -9,11 +9,11 @@
-from vllm.attention.layer import Attention
+from vllm.model_executor.layers.attention import Attention
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-1; `vllm/model_executor/models/granitemoe.py` modified +1/-1; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33260 - [Refactor] Define MM data parser in processing info instead of processor itself

- Link: https://github.com/vllm-project/vllm/pull/33260
- Status/date: merged / 2026-01-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `51550179fc04`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +399/-347, 1284 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +8/-5 (13 lines); hunks: -109,6 +109,14 @@ class GraniteSpeechAudioInputs(TensorSchema):; -127,11 +135,6 @@ def get_max_audio_len(self):; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_data_parser, get_supported_mm_limits, touching `GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_data_parser`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +8/-5 (13 lines); hunks: -109,6 +109,14 @@ class GraniteSpeechAudioInputs(TensorSchema):; -127,11 +135,6 @@ def get_max_audio_len(self):; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, get_data_parser, get_supported_mm_limits
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -109,6 +109,14 @@ class GraniteSpeechAudioInputs(TensorSchema):
+    def get_data_parser(self):
+        feature_extractor = self.get_hf_processor().audio_processor
+        return MultiModalDataParser(
+            target_sr=feature_extractor.melspec_kwargs["sample_rate"],
+            expected_hidden_size=self._get_expected_hidden_size(),
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +8/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33551 - [Model] Use explicit types in `get_generation_prompt`

- Link: https://github.com/vllm-project/vllm/pull/33551
- Status/date: merged / 2026-02-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `b10d05b8a8ae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +82/-66, 297 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -26,7 +26,7; -36,7 +36,7; symbols: get_generation_prompt, touching `get_generation_prompt`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -26,7 +26,7; -36,7 +36,7; symbols: get_generation_prompt
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -26,7 +26,7 @@
-from typing import Annotated, Literal, cast
+from typing import Annotated, Literal
@@ -36,7 +36,7 @@
-from vllm.inputs.data import PromptType
+from vllm.inputs.data import PromptType, TokensPrompt
@@ -879,11 +879,11 @@ def get_generation_prompt(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +7/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34330 - [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder`

- Link: https://github.com/vllm-project/vllm/pull/34330
- Status/date: merged / 2026-02-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `0ab06100f469`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 72 files, +131/-27, 784 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-0 (1 lines); hunks: -217,6 +217,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-0 (1 lines); hunks: -217,6 +217,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -217,6 +217,7 @@ def get_dummy_mm_data(
+        mm_processor_kwargs: Mapping[str, object] | None = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35025 - [Refactor] Simplify dummy data generation

- Link: https://github.com/vllm-project/vllm/pull/35025
- Status/date: merged / 2026-02-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `987506bca63d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 78 files, +282/-367, 1791 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +2/-3 (5 lines); hunks: -216,11 +216,10 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +2/-3 (5 lines); hunks: -216,11 +216,10 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -216,11 +216,10 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions] | None = None,
-        mm_processor_kwargs: Mapping[str, object] | None = None,
+        mm_options: Mapping[str, BaseDummyOptions],
-        audio_overrides = mm_options.get("audio") if mm_options else None
+        audio_overrides = mm_options.get("audio")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34813 - fix: Apply embedding_multiplier to inputs_embeds

- Link: https://github.com/vllm-project/vllm/pull/34813
- Status/date: merged / 2026-02-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `e631f8e78ef7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -378,7 +378,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -378,7 +378,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -378,7 +378,7 @@ def forward(
-                hidden_states = hidden_states * self.embedding_multiplier
+            hidden_states *= self.embedding_multiplier
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35189 - Remove `padding_index` from models that don't use it for better Transformers v5 compatibility

- Link: https://github.com/vllm-project/vllm/pull/35189
- Status/date: merged / 2026-02-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoeshared.py`; associated commits `c38b8d5a317d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +0/-14, 112 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoeshared.py` modified +0/-1 (1 lines); hunks: -157,7 +157,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoeshared.py` modified +0/-1 (1 lines); hunks: -157,7 +157,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -157,7 +157,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.padding_idx = config.pad_token_id
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoeshared.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34858 - Increase Flexibility for OOV Multimodal Token Handling

- Link: https://github.com/vllm-project/vllm/pull/34858
- Status/date: merged / 2026-03-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `bd2659a5660a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +79/-77, 619 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +6/-3 (9 lines); hunks: -600,6 +600,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -793,8 +799,6 @@ def embed_input_ids(; symbols: __init__, embed_input_ids, forward, touching `__init__, embed_input_ids, forward`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +6/-3 (9 lines); hunks: -600,6 +600,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -793,8 +799,6 @@ def embed_input_ids(; symbols: __init__, embed_input_ids, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -600,6 +600,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        # Check for OOV tokens to see if offsets need to be preserved
+        self.configure_mm_token_handling(
+            vocab_size=config.text_config.vocab_size,
+            mm_token_ids=[config.audio_token_index],
+        )
@@ -793,8 +799,6 @@ def embed_input_ids(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35742 - [CI] Fix mypy for vllm/reasoning

- Link: https://github.com/vllm-project/vllm/pull/35742
- Status/date: merged / 2026-03-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`; associated commits `7f1f36bf9186`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +143/-158, 869 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +6/-4 (10 lines); hunks: -2,17 +2,19; -53,7 +55,7 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args,...; symbols: __init__, extract_reasoning, touching `__init__, extract_reasoning`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +6/-4 (10 lines); hunks: -2,17 +2,19; -53,7 +55,7 @@ def __init__(self, tokenizer: PreTrainedTokenizerBase, *args,...; symbols: __init__, extract_reasoning
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -2,17 +2,19 @@
+from typing import TYPE_CHECKING
-from vllm.entrypoints.openai.chat_completion.protocol import (
-    ChatCompletionRequest,
-)
+if TYPE_CHECKING:
+    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +6/-4
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36827 - Add simple granite4 tool parser

- Link: https://github.com/vllm-project/vllm/pull/36827
- Status/date: merged / 2026-03-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/granite4_tool_parser.py`; associated commits `9f9ecff4cdff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +850/-168, 1168 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py` added +360/-0 (360 lines); hunks: -0,0 +1,360; symbols: server, create_complex_input, random_chunks, tokenizer, touching `server, create_complex_input, random_chunks`; `vllm/tool_parsers/granite4_tool_parser.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: dump_args, _FunctionCallCtor, __init__, Granite4ToolParser, touching `dump_args, _FunctionCallCtor, __init__`.
- Code diff details:
  - `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py` added +360/-0 (360 lines); hunks: -0,0 +1,360; symbols: server, create_complex_input, random_chunks, tokenizer
  - `vllm/tool_parsers/granite4_tool_parser.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: dump_args, _FunctionCallCtor, __init__, Granite4ToolParser
- Key code excerpts:

```diff
diff -- tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py
@@ -0,0 +1,360 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import json
+import random
+from typing import Any
+import openai
diff -- vllm/tool_parsers/granite4_tool_parser.py
@@ -0,0 +1,252 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import json
+from collections.abc import Sequence
+from typing import Any, Protocol, TypeVar
+import regex as re
```

- Extracted files (not manually reviewed):
  - tests: `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py` added +360/-0
  - runtime: `vllm/tool_parsers/granite4_tool_parser.py` added +252/-0
- Risk and verification: The selected diff files include tests in `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27599 - [CI/Build] Add common tool call parser test suite

- Link: https://github.com/vllm-project/vllm/pull/27599
- Status/date: merged / 2026-03-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_granite_20b_fc_tool_parser.py`, `tests/tool_parsers/test_granite_tool_parser.py`; associated commits `7a49742b8867`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +1201/-5, 1251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_granite_tool_parser.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: TestGraniteToolParser, test_config, test_granite_token_prefix_format, test_granite_string_prefix_format, touching `TestGraniteToolParser, test_config, test_granite_token_prefix_format`; `tests/tool_parsers/test_granite_20b_fc_tool_parser.py` added +76/-0 (76 lines); hunks: -0,0 +1,76; symbols: TestGranite20bFcToolParser, test_config, touching `TestGranite20bFcToolParser, test_config`.
- Code diff details:
  - `tests/tool_parsers/test_granite_tool_parser.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: TestGraniteToolParser, test_config, test_granite_token_prefix_format, test_granite_string_prefix_format
  - `tests/tool_parsers/test_granite_20b_fc_tool_parser.py` added +76/-0 (76 lines); hunks: -0,0 +1,76; symbols: TestGranite20bFcToolParser, test_config
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_granite_tool_parser.py
@@ -0,0 +1,118 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from tests.tool_parsers.common_tests import (
+    ToolParserTestConfig,
+    ToolParserTests,
diff -- tests/tool_parsers/test_granite_20b_fc_tool_parser.py
@@ -0,0 +1,76 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from tests.tool_parsers.common_tests import (
+    ToolParserTestConfig,
+    ToolParserTests,
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_granite_tool_parser.py` added +118/-0; `tests/tool_parsers/test_granite_20b_fc_tool_parser.py` added +76/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_granite_tool_parser.py`, `tests/tool_parsers/test_granite_20b_fc_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37611 - [ROCm][CI] Fix granite_speech test for gfx90a by selecting compatible attention backend

- Link: https://github.com/vllm-project/vllm/pull/37611
- Status/date: merged / 2026-03-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `5a4a1795916a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +5/-1, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +5/-1 (6 lines); hunks: -39,7 +39,11 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, granite_speech_attention_config, touching `vllm_to_hf_output, granite_speech_attention_config`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +5/-1 (6 lines); hunks: -39,7 +39,11 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, granite_speech_attention_config
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -39,7 +39,11 @@ def vllm_to_hf_output(
-        return {"backend": "ROCM_AITER_FA"}
+        from vllm.platforms.rocm import on_mi3xx
+        if on_mi3xx():
+            return {"backend": "ROCM_AITER_FA"}
+        return {"backend": "TRITON_ATTN"}
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37834 - [Test] Consolidate tool parser unit tests to tests/tool_parsers

- Link: https://github.com/vllm-project/vllm/pull/37834
- Status/date: merged / 2026-03-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_granite4_tool_parser.py`; associated commits `3bbe2e1e6e36`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +376/-353, 774 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_granite4_tool_parser.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: create_complex_input, random_chunks, tokenizer, test_tool_call_parser_complex, touching `create_complex_input, random_chunks, tokenizer`; `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py` modified +0/-140 (140 lines); hunks: -1,18 +1,9; -38,137 +29,6 @@ def server():; symbols: server, create_complex_input, random_chunks, tokenizer, touching `server, create_complex_input, random_chunks`.
- Code diff details:
  - `tests/tool_parsers/test_granite4_tool_parser.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: create_complex_input, random_chunks, tokenizer, test_tool_call_parser_complex
  - `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py` modified +0/-140 (140 lines); hunks: -1,18 +1,9; -38,137 +29,6 @@ def server():; symbols: server, create_complex_input, random_chunks, tokenizer
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_granite4_tool_parser.py
@@ -0,0 +1,147 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import json
+import random
+from typing import Any
+import pytest
diff -- tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py
@@ -1,18 +1,9 @@
-import random
-from typing import Any
-from transformers import AutoTokenizer
-from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
-from vllm.entrypoints.openai.engine.protocol import (
-    DeltaMessage,
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_granite4_tool_parser.py` added +147/-0; `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py` modified +0/-140
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_granite4_tool_parser.py`, `tests/entrypoints/openai/tool_parsers/test_granite4_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38019 - [Model] Add Granite 4.0 1B speech to supported models

- Link: https://github.com/vllm-project/vllm/pull/38019
- Status/date: merged / 2026-03-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/granite_speech.py`; associated commits `935c46dd9bad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +20/-9, 100 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +15/-7 (22 lines); hunks: -29,10 +29,13 @@ def vllm_to_hf_output(; -60,6 +63,7 @@ def run_test(; symbols: vllm_to_hf_output, run_test, test_models, touching `vllm_to_hf_output, run_test, test_models`; `vllm/model_executor/models/granite_speech.py` modified +2/-0 (2 lines); hunks: -75,12 +75,14.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +15/-7 (22 lines); hunks: -29,10 +29,13 @@ def vllm_to_hf_output(; -60,6 +63,7 @@ def run_test(; symbols: vllm_to_hf_output, run_test, test_models
  - `vllm/model_executor/models/granite_speech.py` modified +2/-0 (2 lines); hunks: -75,12 +75,14
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -29,10 +29,13 @@ def vllm_to_hf_output(
-# Audio lora co-exists directly in the model directory, but
-# currently still needs to be passed directly to vLLM.
-audio_lora_path = MODEL_NAME
-models = [MODEL_NAME]
+MODEL_NAME_4_0 = "ibm-granite/granite-4.0-1b-speech"
+# Audio lora co-exists directly in the 3.3 model directory,
diff -- vllm/model_executor/models/granite_speech.py
@@ -75,12 +75,14 @@
+# https://huggingface.co/ibm-granite/granite-4.0-1b-speech
+    "ja": "Japanese",
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +15/-7
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35182 - [Misc] Reorganize inputs

- Link: https://github.com/vllm-project/vllm/pull/35182
- Status/date: merged / 2026-03-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `ba2f0acc2d69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 142 files, +1212/-1342, 6002 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-2 (3 lines); hunks: -36,13 +36,12.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-2 (3 lines); hunks: -36,13 +36,12
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -36,13 +36,12 @@
-from vllm.inputs.data import PromptType, TokensPrompt
+from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
-    MultiModalDataDict,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38029 - [Tool Parser][1/3] Pass tools to ToolParser constructor

- Link: https://github.com/vllm-project/vllm/pull/38029
- Status/date: merged / 2026-03-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; associated commits `e2db2b42347a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +147/-92, 858 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/granite4_tool_parser.py` modified +3/-2 (5 lines); hunks: -22,6 +22,7; -43,8 +44,8 @@ def __init__(self, *, name: str, arguments: str | None): ...; symbols: __init__, Granite4ToolParser, touching `__init__, Granite4ToolParser`; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +3/-2 (5 lines); hunks: -24,6 +24,7; -46,8 +47,8 @@ class Granite20bFCToolParser(ToolParser):; symbols: Granite20bFCToolParser, __init__, touching `Granite20bFCToolParser, __init__`.
- Code diff details:
  - `vllm/tool_parsers/granite4_tool_parser.py` modified +3/-2 (5 lines); hunks: -22,6 +22,7; -43,8 +44,8 @@ def __init__(self, *, name: str, arguments: str | None): ...; symbols: __init__, Granite4ToolParser
  - `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +3/-2 (5 lines); hunks: -24,6 +24,7; -46,8 +47,8 @@ class Granite20bFCToolParser(ToolParser):; symbols: Granite20bFCToolParser, __init__
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/granite4_tool_parser.py
@@ -22,6 +22,7 @@
+    Tool,
@@ -43,8 +44,8 @@ def __init__(self, *, name: str, arguments: str | None): ...
-    def __init__(self, tokenizer: TokenizerLike):
-        super().__init__(tokenizer)
+    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
+        super().__init__(tokenizer, tools)
diff -- vllm/tool_parsers/granite_20b_fc_tool_parser.py
@@ -24,6 +24,7 @@
+    Tool,
@@ -46,8 +47,8 @@ class Granite20bFCToolParser(ToolParser):
-    def __init__(self, tokenizer: TokenizerLike):
-        super().__init__(tokenizer)
+    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
+        super().__init__(tokenizer, tools)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/granite4_tool_parser.py` modified +3/-2; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38264 - [Mypy] Fix adjust_request typing

- Link: https://github.com/vllm-project/vllm/pull/38264
- Status/date: merged / 2026-03-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/granite4_tool_parser.py`; associated commits `3e802e8786e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +49/-17, 241 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/granite4_tool_parser.py` modified +4/-1 (5 lines); hunks: -19,6 +19,7; -59,7 +60,9 @@ def __init__(self, tokenizer: TokenizerLike, tools: list[Tool]...; symbols: __init__, adjust_request, touching `__init__, adjust_request`.
- Code diff details:
  - `vllm/tool_parsers/granite4_tool_parser.py` modified +4/-1 (5 lines); hunks: -19,6 +19,7; -59,7 +60,9 @@ def __init__(self, tokenizer: TokenizerLike, tools: list[Tool]...; symbols: __init__, adjust_request
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/granite4_tool_parser.py
@@ -19,6 +19,7 @@
+from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
@@ -59,7 +60,9 @@ def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
-    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
+    def adjust_request(
+        self, request: ChatCompletionRequest | ResponsesRequest
+    ) -> ChatCompletionRequest | ResponsesRequest:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/granite4_tool_parser.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/granite4_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39966 - [CI/Build] Improve stability of CPU tests

- Link: https://github.com/vllm-project/vllm/pull/39966
- Status/date: merged / 2026-04-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_granite.py`; associated commits `324a3d2bd8b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +8/-6, 56 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/language/generation/test_granite.py` modified +1/-0 (1 lines); hunks: -15,6 +15,7; symbols: test_models, touching `test_models`; `vllm/platforms/cpu.py` modified +1/-0 (1 lines); hunks: -242,6 +242,7 @@ def check_and_update_config(cls, vllm_config: VllmConfig) ->...; symbols: check_and_update_config, touching `check_and_update_config`.
- Code diff details:
  - `tests/models/language/generation/test_granite.py` modified +1/-0 (1 lines); hunks: -15,6 +15,7; symbols: test_models
  - `vllm/platforms/cpu.py` modified +1/-0 (1 lines); hunks: -242,6 +242,7 @@ def check_and_update_config(cls, vllm_config: VllmConfig) ->...; symbols: check_and_update_config
- Key code excerpts:

```diff
diff -- tests/models/language/generation/test_granite.py
@@ -15,6 +15,7 @@
+@pytest.mark.cpu_model
diff -- vllm/platforms/cpu.py
@@ -242,6 +242,7 @@ def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
+            compilation_config.ir_enable_torch_wrap = False
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/language/generation/test_granite.py` modified +1/-0
  - runtime: `vllm/platforms/cpu.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35949 - [MoE Refactor] Move the shared/fused expert output sum into MoERunnerBase

- Link: https://github.com/vllm-project/vllm/pull/35949
- Status/date: merged / 2026-04-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `726efe177bf2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +325/-702, 2430 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -104,7 +104,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -104,7 +104,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -104,7 +104,6 @@ def __init__(
-            reduce_results=True,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40282 - Add Granite 4.1 Vision as built-in multimodal model

- Link: https://github.com/vllm-project/vllm/pull/40282
- Status/date: merged / 2026-04-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `d249a9e90eda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1186/-0, 1273 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite4_vision.py` added +930/-0 (930 lines); hunks: -0,0 +1,930; symbols: InterpolateDownsampler, __init__, __call__, SpatialOffsetDownsampler, touching `InterpolateDownsampler, __init__, __call__`; `vllm/transformers_utils/configs/granite4_vision.py` added +94/-0 (94 lines); hunks: -0,0 +1,94; symbols: Granite4VisionConfig, __init__, touching `Granite4VisionConfig, __init__`; `vllm/transformers_utils/processors/granite4_vision.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: Granite4VisionProcessor, __init__, _get_number_of_features, touching `Granite4VisionProcessor, __init__, _get_number_of_features`.
- Code diff details:
  - `vllm/model_executor/models/granite4_vision.py` added +930/-0 (930 lines); hunks: -0,0 +1,930; symbols: InterpolateDownsampler, __init__, __call__, SpatialOffsetDownsampler
  - `vllm/transformers_utils/configs/granite4_vision.py` added +94/-0 (94 lines); hunks: -0,0 +1,94; symbols: Granite4VisionConfig, __init__
  - `vllm/transformers_utils/processors/granite4_vision.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: Granite4VisionProcessor, __init__, _get_number_of_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -0,0 +1,930 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""vLLM implementation of Granite 4 Vision.
+Uses GraniteForCausalLM as the language backbone with SigLIP vision encoder
+and deepstack feature injection via WindowQFormer projectors.
+LoRA support: use --enable-lora --default-mm-loras for LM-only LoRA adapters.
diff -- vllm/transformers_utils/configs/granite4_vision.py
@@ -0,0 +1,94 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import Any
+import transformers
+class Granite4VisionConfig(transformers.PretrainedConfig):
+    """Configuration for Granite 4 Vision model.
diff -- vllm/transformers_utils/processors/granite4_vision.py
@@ -0,0 +1,78 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite4_vision.py` added +930/-0; `vllm/transformers_utils/configs/granite4_vision.py` added +94/-0; `vllm/transformers_utils/processors/granite4_vision.py` added +78/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite4_vision.py`, `vllm/transformers_utils/configs/granite4_vision.py`, `vllm/transformers_utils/processors/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36268 - [Audio] Bundle `get_generation_prompt()` params into `SpeechToTextParams`

- Link: https://github.com/vllm-project/vllm/pull/36268
- Status/date: merged / 2026-04-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `4eafc729285e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +214/-161, 805 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +8/-9 (17 lines); hunks: -26,16 +26,16; -852,15 +852,14 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_generation_prompt, touching `get_mm_mapping, get_generation_prompt`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +8/-9 (17 lines); hunks: -26,16 +26,16; -852,15 +852,14 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_generation_prompt
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -26,16 +26,16 @@
-from typing import Annotated, Literal
+from typing import Annotated
-import numpy as np
+from vllm.config.speech_to_text import SpeechToTextParams
@@ -852,15 +852,14 @@ def get_mm_mapping(self) -> MultiModelKeys:
-        audio: np.ndarray,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +8/-9
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40671 - [MoE Refactor] Rename FusedMoE.make_expert_params_mapping to fused_moe_make_expert_params_mapping

- Link: https://github.com/vllm-project/vllm/pull/40671
- Status/date: merged / 2026-04-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `1c2c1eb8b9fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +254/-98, 1073 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +5/-2 (7 lines); hunks: -39,7 +39,10; -351,7 +354,7 @@ def _load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: _load_weights, touching `_load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +5/-2 (7 lines); hunks: -39,7 +39,10; -351,7 +354,7 @@ def _load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: _load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -39,7 +39,10 @@
-from vllm.model_executor.layers.fused_moe import FusedMoE
+from vllm.model_executor.layers.fused_moe import (
+    FusedMoE,
+    fused_moe_make_expert_params_mapping,
+)
@@ -351,7 +354,7 @@ def _load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +5/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40917 - [Bugfix][Granite4Vision] Fix deepstack buffer causing decode slowdown in compiled mode

- Link: https://github.com/vllm-project/vllm/pull/40917
- Status/date: merged / 2026-04-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `bde0efdbb78a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-1, 12 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite4_vision.py` modified +2/-1 (3 lines); hunks: -887,9 +887,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granite4_vision.py` modified +2/-1 (3 lines); hunks: -887,9 +887,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -887,9 +887,10 @@ def forward(
+            n = inputs_embeds.size(0)
-                    f"ds_{llm_layer}": self._ds_buffers[lvl]
+                    f"ds_{llm_layer}": self._ds_buffers[lvl][:n]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite4_vision.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42280 - [Model] Fix missing `maybe_prefix`

- Link: https://github.com/vllm-project/vllm/pull/42280
- Status/date: merged / 2026-05-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`, `vllm/model_executor/models/granite_speech.py`; associated commits `9efdddca283c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +49/-29, 302 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +2/-2 (4 lines); hunks: -620,15 +620,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granite4_vision.py` modified +1/-1 (2 lines); hunks: -149,7 +149,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +2/-2 (4 lines); hunks: -620,15 +620,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/model_executor/models/granite4_vision.py` modified +1/-1 (2 lines); hunks: -149,7 +149,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -620,15 +620,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-                prefix=f"{prefix}.encoder",
+                prefix=maybe_prefix(prefix, "encoder"),
-                prefix=f"{prefix}.projector",
+                prefix=maybe_prefix(prefix, "projector"),
diff -- vllm/model_executor/models/granite4_vision.py
@@ -149,7 +149,7 @@ def __init__(
-            prefix=f"{prefix}.qformer",
+            prefix=maybe_prefix(prefix, "qformer"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +2/-2; `vllm/model_executor/models/granite4_vision.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42347 - [Perf][4/n] Eliminate various GPU CPU syncs

- Link: https://github.com/vllm-project/vllm/pull/42347
- Status/date: merged / 2026-05-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `b82e908b4c65`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +129/-108, 606 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -143,7 +143,7 @@ def _get_mm_fields_config(; -717,13 +717,13 @@ def _build_input_features_mask(; symbols: _get_mm_fields_config, _get_prompt_updates, _build_input_features_mask, _pad_and_stack_input_features, touching `_get_mm_fields_config, _get_prompt_updates, _build_input_features_mask`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -143,7 +143,7 @@ def _get_mm_fields_config(; -717,13 +717,13 @@ def _build_input_features_mask(; symbols: _get_mm_fields_config, _get_prompt_updates, _build_input_features_mask, _pad_and_stack_input_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -143,7 +143,7 @@ def _get_mm_fields_config(
-            audio_embed_sizes=MultiModalFieldConfig.batched("audio"),
+            audio_embed_sizes=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
@@ -717,13 +717,13 @@ def _build_input_features_mask(
-        most_audio_features = torch.max(audio_embed_sizes).item()
-        mask_indices = torch.arange(
-            most_audio_features,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +7/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43017 - [ROCm][CI] Stabilize Granite tool-use and test URL construction

- Link: https://github.com/vllm-project/vllm/pull/43017
- Status/date: merged / 2026-05-23
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_granite.jinja`; associated commits `76ea1d5d2fa3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +46/-11, 160 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/tool_chat_template_granite.jinja` modified +4/-0 (4 lines); hunks: -1,4 +1,8.
- Code diff details:
  - `examples/tool_chat_template_granite.jinja` modified +4/-0 (4 lines); hunks: -1,4 +1,8
- Key code excerpts:

```diff
diff -- examples/tool_chat_template_granite.jinja
@@ -1,4 +1,8 @@
+    {%- if messages and messages[0]['role'] != 'system' %}
+        {{- '<|start_of_role|>system<|end_of_role|>You are a helpful AI assistant with access to the following tools. When a tool is required to answer the user query, respond wit
+' }}
+    {%- endif %}
```

- Extracted files (not manually reviewed):
  - docs: `examples/tool_chat_template_granite.jinja` modified +4/-0
- Risk and verification: The matched documentation or recipe is in `examples/tool_chat_template_granite.jinja`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #42933 - Reduce memory usage for granite_speech.

- Link: https://github.com/vllm-project/vllm/pull/42933
- Status/date: merged / 2026-05-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `5c1aec3dc060`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-3, 12 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-3 (4 lines); hunks: -389,10 +389,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-3 (4 lines); hunks: -389,10 +389,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -389,10 +389,8 @@ def forward(
-        rel_pos_emb_expanded = rel_pos_emb.view([1, 1, 1] + list(rel_pos_emb.shape))
-            torch.sum(query_states.unsqueeze(-2) * rel_pos_emb_expanded, dim=-1)
-            * self.scale
+            torch.einsum("bnhid,ijd->bnhij", query_states, rel_pos_emb) * self.scale
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43519 - Add model support for granite speech plus

- Link: https://github.com/vllm-project/vllm/pull/43519
- Status/date: merged / 2026-06-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite_speech_plus.py`; associated commits `b21443e23c11`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +106/-3, 163 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech_plus.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: GraniteSpeechPlusCTCEncoder, forward, GraniteSpeechPlusForConditionalGeneration, _build_encoder, touching `GraniteSpeechPlusCTCEncoder, forward, GraniteSpeechPlusForConditionalGeneration`; `vllm/model_executor/models/granite_speech.py` modified +13/-2 (15 lines); hunks: -614,8 +614,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -633,6 +632,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _build_encoder, _parse_and_validate_audio_input, touching `__init__, _build_encoder, _parse_and_validate_audio_input`; `tests/models/multimodal/generation/test_granite_speech.py` modified +4/-1 (5 lines); hunks: -30,11 +30,14 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, touching `vllm_to_hf_output`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech_plus.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: GraniteSpeechPlusCTCEncoder, forward, GraniteSpeechPlusForConditionalGeneration, _build_encoder
  - `vllm/model_executor/models/granite_speech.py` modified +13/-2 (15 lines); hunks: -614,8 +614,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -633,6 +632,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _build_encoder, _parse_and_validate_audio_input
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +4/-1 (5 lines); hunks: -30,11 +30,14 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech_plus.py
@@ -0,0 +1,79 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only IBM Granite Speech Plus model."""
+import torch
+from transformers import PretrainedConfig
+from vllm.model_executor.layers.quantization import QuantizationConfig
diff -- vllm/model_executor/models/granite_speech.py
@@ -614,8 +614,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            # Conformer encoder
-            self.encoder = GraniteSpeechCTCEncoder(
+            self.encoder = self._build_encoder(
@@ -633,6 +632,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+    def _build_encoder(
+        self,
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -30,11 +30,14 @@ def vllm_to_hf_output(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech_plus.py` added +79/-0; `vllm/model_executor/models/granite_speech.py` modified +13/-2
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +4/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43167 - Remove KV cache scale boilerplate from model weight loading methods

- Link: https://github.com/vllm-project/vllm/pull/43167
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`; associated commits `62215e72c6ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +88/-731, 1251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +0/-13 (13 lines); hunks: -365,19 +365,6 @@ def _load_weights(self, weights: Iterable[tuple[str, torch....; symbols: _load_weights, touching `_load_weights`; `vllm/model_executor/models/granite.py` modified +0/-12 (12 lines); hunks: -334,18 +334,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-12 (12 lines); hunks: -495,18 +495,6 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_quant_expert, touching `_load_quant_expert`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +0/-13 (13 lines); hunks: -365,19 +365,6 @@ def _load_weights(self, weights: Iterable[tuple[str, torch....; symbols: _load_weights
  - `vllm/model_executor/models/granite.py` modified +0/-12 (12 lines); hunks: -334,18 +334,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
  - `vllm/model_executor/models/granitemoehybrid.py` modified +0/-12 (12 lines); hunks: -495,18 +495,6 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_quant_expert
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -365,19 +365,6 @@ def _load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]
-            if self.quant_config is not None and (
-                scale_name := self.quant_config.get_cache_scale(name)
-            ):
-                # Loading kv cache quantization scales
-                param = params_dict[scale_name]
-                weight_loader = getattr(param, "weight_loader", default_weight_loader)
diff -- vllm/model_executor/models/granite.py
@@ -334,18 +334,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-            if self.quant_config is not None and (
-                scale_name := self.quant_config.get_cache_scale(name)
-            ):
-                # Loading kv cache quantization scales
-                param = params_dict[scale_name]
-                weight_loader = getattr(param, "weight_loader", default_weight_loader)
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -495,18 +495,6 @@ def _load_quant_expert(name, loaded_weight):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +0/-13; `vllm/model_executor/models/granite.py` modified +0/-12; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-12
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41184 - [MoE Refactor] FusedMoE/MoERunner inversion refactor

- Link: https://github.com/vllm-project/vllm/pull/41184
- Status/date: merged / 2026-06-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `dc68bd8c4199`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 90 files, +2734/-2027, 7329 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +5/-3 (8 lines); hunks: -455,6 +455,8 @@ def _load_shard(n, p, shard_id):; -518,14 +520,14 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_shard, _load_expert, _load_quant_expert, touching `_load_shard, _load_expert, _load_quant_expert`; `vllm/model_executor/models/granitemoeshared.py` modified +3/-3 (6 lines); hunks: -214,11 +214,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; -229,7 +229,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +5/-3 (8 lines); hunks: -455,6 +455,8 @@ def _load_shard(n, p, shard_id):; -518,14 +520,14 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_shard, _load_expert, _load_quant_expert
  - `vllm/model_executor/models/granitemoeshared.py` modified +3/-3 (6 lines); hunks: -214,11 +214,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; -229,7 +229,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -455,6 +455,8 @@ def _load_shard(n, p, shard_id):
+            if n not in params_dict:
+                return
@@ -518,14 +520,14 @@ def _load_quant_expert(name, loaded_weight):
-                        n.replace(".input_linear.", ".experts.w13_"),
+                        n.replace(".input_linear.", ".experts.routed_experts.w13_"),
-                        n.replace(".input_linear.", ".experts.w13_"),
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -214,11 +214,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                        f".block_sparse_moe.experts.{e}.w1.weight",
+                        f".block_sparse_moe.experts.routed_experts.{e}.w1.weight",
-                        f".block_sparse_moe.experts.{e}.w3.weight",
+                        f".block_sparse_moe.experts.routed_experts.{e}.w3.weight",
@@ -229,7 +229,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                        f".block_sparse_moe.experts.{e}.w2.weight",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +5/-3; `vllm/model_executor/models/granitemoeshared.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44947 - [CI] Reorganize entrypoints CI

- Link: https://github.com/vllm-project/vllm/pull/44947
- Status/date: merged / 2026-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py`; associated commits `996222f4bffc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +125/-124, 551 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py` renamed +1/-1 (2 lines); hunks: -5,7 +5,7; `.buildkite/test_areas/entrypoints.yaml` modified +44/-44 (88 lines); hunks: -8,10 +8,11 @@ steps:; -31,83 +32,93 @@ steps:.
- Code diff details:
  - `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py` renamed +1/-1 (2 lines); hunks: -5,7 +5,7
  - `.buildkite/test_areas/entrypoints.yaml` modified +44/-44 (88 lines); hunks: -8,10 +8,11 @@ steps:; -31,83 +32,93 @@ steps:
- Key code excerpts:

```diff
diff -- tests/entrypoints/tool_parsers/test_granite4_tool_parser.py
@@ -5,7 +5,7 @@
-from ....utils import RemoteOpenAIServer
+from tests.utils import RemoteOpenAIServer
diff -- .buildkite/test_areas/entrypoints.yaml
@@ -8,10 +8,11 @@ steps:
-  - tests/entrypoints/
+  - tests/entrypoints/unit_tests
+  - tests/entrypoints/weight_transfer
-  - pytest -v -s entrypoints/openai/tool_parsers
-  - pytest -v -s entrypoints/ --ignore=entrypoints/llm --ignore=entrypoints/openai --ignore=entrypoints/serve --ignore=entrypoints/test_chat_utils.py  --ignore=entrypoints/pooling
+  - pytest -v -s entrypoints/unit_tests
```

- Extracted files (not manually reviewed):
  - tests: `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py` renamed +1/-1
  - runtime: `.buildkite/test_areas/entrypoints.yaml` modified +44/-44
- Risk and verification: The selected diff files include tests in `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45128 - [Model] Remove InternLMForCausalLM registry alias

- Link: https://github.com/vllm-project/vllm/pull/45128
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `c9340e6f350a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1/-17, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -199,7 +199,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +0/-1 (1 lines); hunks: -199,7 +199,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -199,7 +199,6 @@ def __init__(
-        # Support internlm/internlm-7b with bias
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45988 - [Perf] Remove unused loggers in `reasoning/`

- Link: https://github.com/vllm-project/vllm/pull/45988
- Status/date: merged / 2026-06-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/granite_reasoning_parser.py`; associated commits `c3c6d723fdd1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +0/-27, 148 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/granite_reasoning_parser.py` modified +0/-3 (3 lines); hunks: -8,15 +8,12; symbols: GraniteReasoningParser, touching `GraniteReasoningParser`.
- Code diff details:
  - `vllm/reasoning/granite_reasoning_parser.py` modified +0/-3 (3 lines); hunks: -8,15 +8,12; symbols: GraniteReasoningParser
- Key code excerpts:

```diff
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -8,15 +8,12 @@
-from vllm.logger import init_logger
-logger = init_logger(__name__)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/granite_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46583 - [Rust Frontend] Introduce unified parser interface & combined parser

- Link: https://github.com/vllm-project/vllm/pull/46583
- Status/date: merged / 2026-06-25
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/json/granite4.rs`; associated commits `76c3c4ff63d6`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 74 files, +1204/-1745, 3662 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/json/granite4.rs` renamed +4/-4 (8 lines); hunks: -8,10 +8,10 @@ use super::{; -279,8 +279,8 @@ mod tests {; `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509 (509 lines); hunks: -1,509 +0,0; `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12 (12 lines); hunks: -1,12 +0,0; `rust/src/chat/src/parser/reasoning/mod.rs` modified +2/-2 (4 lines); hunks: -2,7 +2,7; -34,7 +34,7 @@ pub mod names {.
- Code diff details:
  - `rust/src/parser/src/tool/json/granite4.rs` renamed +4/-4 (8 lines); hunks: -8,10 +8,10 @@ use super::{; -279,8 +279,8 @@ mod tests {
  - `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509 (509 lines); hunks: -1,509 +0,0
  - `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12 (12 lines); hunks: -1,12 +0,0
  - `rust/src/chat/src/parser/reasoning/mod.rs` modified +2/-2 (4 lines); hunks: -2,7 +2,7; -34,7 +34,7 @@ pub mod names {
  - `rust/src/parser/src/reasoning/gemma4.rs` renamed +1/-1 (2 lines); hunks: -119,7 +119,7 @@ mod tests {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -8,10 +8,10 @@ use super::{
-use crate::utils::{
+use crate::tool::utils::{
-use crate::{Result, Tool, ToolCallDelta, ToolParser, ToolParserOutput};
+use crate::tool::{Result, Tool, ToolCallDelta, ToolParser, ToolParserOutput};
@@ -279,8 +279,8 @@ mod tests {
-    use crate::test_utils::{collect_stream, split_by_chars, test_tools};
diff -- rust/src/chat/src/output/default/reasoning.rs
@@ -1,509 +0,0 @@
-//! Adapts decoded text updates into reasoning-aware assistant deltas.
-//!
-//! This stage sits between low-level token decoding and final block assembly.
-//! It is the only place in the new pipeline that understands reasoning
-//! separation: `decoded.rs` still only produces plain text deltas, while later
-//! stages consume the semantic `Text` / `Reasoning` split emitted here.
diff -- rust/src/reasoning-parser/Cargo.toml
@@ -1,12 +0,0 @@
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/json/granite4.rs` renamed +4/-4
  - runtime: `rust/src/chat/src/output/default/reasoning.rs` deleted +0/-509; `rust/src/reasoning-parser/Cargo.toml` deleted +0/-12; `rust/src/chat/src/parser/reasoning/mod.rs` modified +2/-2; `rust/src/parser/src/reasoning/gemma4.rs` renamed +1/-1; `rust/src/parser/src/reasoning/seed_oss.rs` renamed +1/-1; `rust/src/parser/src/reasoning/step3p5.rs` renamed +1/-1
- Risk and verification: Runtime changes concentrate in `rust/src/chat/src/output/default/reasoning.rs`, `rust/src/reasoning-parser/Cargo.toml`, `rust/src/chat/src/parser/reasoning/mod.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46584 - [Rust Frontend] Make `ToolParserOutput` a seq of `ToolParserEvent` to preserve order

- Link: https://github.com/vllm-project/vllm/pull/46584
- Status/date: merged / 2026-06-25
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/json/granite4.rs`; associated commits `4d3b4b9b01ef`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 32 files, +1153/-818, 4000 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/json/granite4.rs` modified +75/-61 (136 lines); hunks: -86,14 +86,14 @@ impl Granite4ToolParser {; -125,7 +125,7 @@ impl Granite4ToolParser {; `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1 (2 lines); hunks: -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, d...; symbols: _parse_complete, extract_tool_calls, touching `_parse_complete, extract_tool_calls`.
- Code diff details:
  - `rust/src/parser/src/tool/json/granite4.rs` modified +75/-61 (136 lines); hunks: -86,14 +86,14 @@ impl Granite4ToolParser {; -125,7 +125,7 @@ impl Granite4ToolParser {
  - `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1 (2 lines); hunks: -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, d...; symbols: _parse_complete, extract_tool_calls
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -86,14 +86,14 @@ impl Granite4ToolParser {
-            Granite4Event::Text { len } => output.normal_text.push_str(&self.buffer[..len]),
+            Granite4Event::Text { len } => output.push_text(&self.buffer[..len]),
-                output.calls.push(ToolCallDelta {
+                output.push_call(ToolCallDelta {
@@ -125,7 +125,7 @@ impl Granite4ToolParser {
-        output.calls.push(ToolCallDelta {
diff -- vllm/tool_parsers/rust_tool_parser.py
@@ -224,7 +224,7 @@ def _parse_complete(self, model_output: str) -> tuple[Any, dict[int, str]] | Non
-        return output.coalesce_calls(), tool_call_ids
+        return output.coalesce(), tool_call_ids
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/json/granite4.rs` modified +75/-61
  - runtime: `vllm/tool_parsers/rust_tool_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/rust_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46507 - [Rust Frontend] [Perf] Make Granite4 string argument scanning incremental

- Link: https://github.com/vllm-project/vllm/pull/46507
- Status/date: merged / 2026-06-26
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/benches/granite4.rs`, `rust/src/parser/src/tool/json/granite4.rs`; associated commits `e312c5cb2542`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +256/-33, 407 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/benches/granite4.rs` added +75/-0 (75 lines); hunks: -0,0 +1,75; `rust/src/parser/src/tool/json/granite4.rs` modified +59/-16 (75 lines); hunks: -9,7 +9,8 @@ use super::{; -22,14 +23,20 @@ enum Granite4Mode {.
- Code diff details:
  - `rust/src/parser/benches/granite4.rs` added +75/-0 (75 lines); hunks: -0,0 +1,75
  - `rust/src/parser/src/tool/json/granite4.rs` modified +59/-16 (75 lines); hunks: -9,7 +9,8 @@ use super::{; -22,14 +23,20 @@ enum Granite4Mode {
- Key code excerpts:

```diff
diff -- rust/src/parser/benches/granite4.rs
@@ -0,0 +1,75 @@
+use std::time::Duration;
+use criterion::{BatchSize, Criterion, Throughput, black_box, criterion_group, criterion_main};
+use vllm_parser::tool::test_utils::{split_by_chars, test_tools};
+use vllm_parser::tool::{Granite4ToolParser, Tool, ToolParser};
+mod utils;
+use utils::feed_parser;
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -9,7 +9,8 @@ use super::{
-    JsonObjectScanState, json_str, parse_buffered_event, safe_text_len, take_json_object,
+    JsonObjectScanState, JsonStringScanState, decode_json_str, parse_buffered_event, safe_text_len,
+    take_json_object, take_json_string,
@@ -22,14 +23,20 @@ enum Granite4Mode {
-    /// `Some` while streaming an object value.
+    /// `Some` while streaming the selected value shape.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/benches/granite4.rs` added +75/-0; `rust/src/parser/src/tool/json/granite4.rs` modified +59/-16
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #44589 - Remove unnecessary `load_weights` methods

- Link: https://github.com/vllm-project/vllm/pull/44589
- Status/date: merged / 2026-06-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `5051698e41b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +821/-1975, 4113 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +20/-62 (82 lines); hunks: -49,17 +49,13; -252,6 +248,17 @@ def forward(; symbols: forward, GraniteModel, __init__, load_weights, touching `forward, GraniteModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +20/-62 (82 lines); hunks: -49,17 +49,13; -252,6 +248,17 @@ def forward(; symbols: forward, GraniteModel, __init__, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -49,17 +49,13 @@
-from vllm.model_executor.model_loader.weight_utils import (
-    default_weight_loader,
-    maybe_remap_kv_scale_name,
-)
-from .interfaces import SupportsLoRA, SupportsPP
+from .interfaces import SupportsLoRA, SupportsPP, SupportsQuant
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +20/-62
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46512 - [Rust Frontend] Add error context in tool parser failures

- Link: https://github.com/vllm-project/vllm/pull/46512
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/json/granite4.rs`; associated commits `aeb35b90f0b6`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +57/-19, 190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/json/granite4.rs` modified +4/-2 (6 lines); hunks: -540,8 +540,10 @@ mod tests {.
- Code diff details:
  - `rust/src/parser/src/tool/json/granite4.rs` modified +4/-2 (6 lines); hunks: -540,8 +540,10 @@ mod tests {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -540,8 +540,10 @@ mod tests {
-        expect!["tool parser parsing failed: invalid Granite4 arguments"]
-            .assert_eq(&error.to_report_string());
+        expect![[
+            r#"tool parser parsing failed: near "42}</tool_call>": invalid Granite4 arguments"#
+        ]]
+        .assert_eq(&error.to_report_string());
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/json/granite4.rs` modified +4/-2
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #47031 - [Bugfix] Fix GraniteMoeShared weight loading broken by #41184

- Link: https://github.com/vllm-project/vllm/pull/47031
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoeshared.py`; associated commits `63fcce4de156`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-3, 23 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoeshared.py` modified +3/-3 (6 lines); hunks: -214,11 +214,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; -229,7 +229,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granitemoeshared.py` modified +3/-3 (6 lines); hunks: -214,11 +214,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; -229,7 +229,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -214,11 +214,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                        f".block_sparse_moe.experts.routed_experts.{e}.w1.weight",
+                        f".block_sparse_moe.experts.{e}.w1.weight",
-                        f".block_sparse_moe.experts.routed_experts.{e}.w3.weight",
+                        f".block_sparse_moe.experts.{e}.w3.weight",
@@ -229,7 +229,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                        f".block_sparse_moe.experts.routed_experts.{e}.w2.weight",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoeshared.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47550 - [ROCm][CI][Bugfix] Fix flaky parallel tool-call streaming (test assertion + Mistral/Granite parsers)

- Link: https://github.com/vllm-project/vllm/pull/47550
- Status/date: merged / 2026-07-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_granite_tool_parser.py`; associated commits `5769a7382cb1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +142/-47, 302 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_granite_tool_parser.py` modified +44/-1 (45 lines); hunks: -2,13 +2,21; -116,3 +124,38 @@ def test_granite_string_prefix_format(self, tool_parser, st...; symbols: TestGraniteToolParser, test_granite_string_prefix_format, granite_tokenizer, test_streaming_parallel_calls_batched_deltas, touching `TestGraniteToolParser, test_granite_string_prefix_format, granite_tokenizer`; `vllm/tool_parsers/mistral_tool_parser.py` modified +5/-12 (17 lines); hunks: -533,6 +533,7 @@ def update_stream_state_pre_v11_tokenizer(self):; -640,18 +641,10 @@ def _extract_tool_calls_streaming_pre_v11_tokenizer(; symbols: update_stream_state_pre_v11_tokenizer, _extract_tool_calls_streaming_pre_v11_tokenizer, touching `update_stream_state_pre_v11_tokenizer, _extract_tool_calls_streaming_pre_v11_tokenizer`; `vllm/tool_parsers/granite_tool_parser.py` modified +6/-4 (10 lines); hunks: -154,9 +154,11 @@ def extract_tool_calls_streaming(; -184,7 +186,7 @@ def extract_tool_calls_streaming(; symbols: extract_tool_calls_streaming, touching `extract_tool_calls_streaming`.
- Code diff details:
  - `tests/tool_parsers/test_granite_tool_parser.py` modified +44/-1 (45 lines); hunks: -2,13 +2,21; -116,3 +124,38 @@ def test_granite_string_prefix_format(self, tool_parser, st...; symbols: TestGraniteToolParser, test_granite_string_prefix_format, granite_tokenizer, test_streaming_parallel_calls_batched_deltas
  - `vllm/tool_parsers/mistral_tool_parser.py` modified +5/-12 (17 lines); hunks: -533,6 +533,7 @@ def update_stream_state_pre_v11_tokenizer(self):; -640,18 +641,10 @@ def _extract_tool_calls_streaming_pre_v11_tokenizer(; symbols: update_stream_state_pre_v11_tokenizer, _extract_tool_calls_streaming_pre_v11_tokenizer
  - `vllm/tool_parsers/granite_tool_parser.py` modified +6/-4 (10 lines); hunks: -154,9 +154,11 @@ def extract_tool_calls_streaming(; -184,7 +186,7 @@ def extract_tool_calls_streaming(; symbols: extract_tool_calls_streaming
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_granite_tool_parser.py
@@ -2,13 +2,21 @@
+import json
-from tests.tool_parsers.utils import run_tool_extraction
+from tests.tool_parsers.utils import (
+    run_tool_extraction,
+    run_tool_extraction_streaming,
+    split_string_into_token_deltas,
diff -- vllm/tool_parsers/mistral_tool_parser.py
@@ -533,6 +533,7 @@ def update_stream_state_pre_v11_tokenizer(self):
+                self.starting_new_tool = True
@@ -640,18 +641,10 @@ def _extract_tool_calls_streaming_pre_v11_tokenizer(
-            if (
-                (streaming_state_before_parse != self.streaming_state)
-                and streaming_state_before_parse
-                in [StreamingState.WAITING_FOR_TOOL_START, StreamingState.TOOL_COMPLETE]
diff -- vllm/tool_parsers/granite_tool_parser.py
@@ -154,9 +154,11 @@ def extract_tool_calls_streaming(
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_granite_tool_parser.py` modified +44/-1
  - runtime: `vllm/tool_parsers/mistral_tool_parser.py` modified +5/-12; `vllm/tool_parsers/granite_tool_parser.py` modified +6/-4
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_granite_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47867 - Bump Transformers version to 5.13.1

- Link: https://github.com/vllm-project/vllm/pull/47867
- Status/date: merged / 2026-07-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `4a6440acefbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +30/-24, 194 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +4/-0 (4 lines); hunks: -316,8 +316,12 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +4/-0 (4 lines); hunks: -316,8 +316,12 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -316,8 +316,12 @@ def forward(
+    # Transformers < 5.13.0
+    # Transformers >= 5.13.0
+    "full_attention": GraniteMoeHybridAttentionDecoderLayer,
+    "linear_attention": GraniteMoeHybridMambaDecoderLayer,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48472 - [CI] Add SPDX license header to Rust/Protobuf sources

- Link: https://github.com/vllm-project/vllm/pull/48472
- Status/date: merged / 2026-07-13
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/benches/granite4.rs`, `rust/src/parser/src/tool/json/granite4.rs`; associated commits `487dfb34185e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 253 files, +813/-30, 1921 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/benches/granite4.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6; `rust/src/parser/src/tool/json/granite4.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6; `rust/src/chat/src/multimodal.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6; `rust/src/chat/src/multimodal/expand.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6.
- Code diff details:
  - `rust/src/parser/benches/granite4.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/parser/src/tool/json/granite4.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal/expand.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
  - `rust/src/chat/src/multimodal/image.rs` modified +3/-0 (3 lines); hunks: -1,3 +1,6
- Key code excerpts:

```diff
diff -- rust/src/parser/benches/granite4.rs
@@ -1,3 +1,6 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- rust/src/parser/src/tool/json/granite4.rs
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
  - other: `rust/src/parser/benches/granite4.rs` modified +3/-0; `rust/src/parser/src/tool/json/granite4.rs` modified +3/-0
  - runtime: `rust/src/chat/src/multimodal.rs` modified +3/-0; `rust/src/chat/src/multimodal/expand.rs` modified +3/-0; `rust/src/chat/src/multimodal/image.rs` modified +3/-0; `rust/src/chat/src/multimodal/tensor.rs` modified +3/-0; `rust/src/chat/src/multimodal/video.rs` modified +3/-0; `rust/src/chat/src/parser/reasoning/mod.rs` modified +3/-0
- Risk and verification: Runtime changes concentrate in `rust/src/chat/src/multimodal.rs`, `rust/src/chat/src/multimodal/expand.rs`, `rust/src/chat/src/multimodal/image.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46516 - Enable gfx1250 ROCm architecture

- Link: https://github.com/vllm-project/vllm/pull/46516
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite_speech.py`; associated commits `4f1da84eb55d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +1850/-104, 2491 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite_speech.py` modified +3/-2 (5 lines); hunks: -45,9 +45,10 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, granite_speech_attention_config, touching `vllm_to_hf_output, granite_speech_attention_config`; `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py` modified +376/-4 (380 lines); hunks: -20,7 +20,9; -46,11 +48,27 @@ def aiter_triton_kernel_w4a8_moe_forward(; symbols: aiter_triton_kernel_w4a8_moe_forward, activation_format, _supports_current_device, _supports_no_act_and_mul, touching `aiter_triton_kernel_w4a8_moe_forward, activation_format, _supports_current_device`; `vllm/model_executor/layers/quantization/utils/fp8_utils.py` modified +31/-1 (32 lines); hunks: -875,10 +875,40 @@ def w8a8_triton_block_scaled_mm(; symbols: w8a8_triton_block_scaled_mm, touching `w8a8_triton_block_scaled_mm`; `vllm/model_executor/layers/quantization/mxfp4.py` modified +19/-3 (22 lines); hunks: -480,6 +480,10 @@ def apply_monolithic(; -735,7 +739,12 @@ def _setup_kernel(; symbols: apply_monolithic, _setup_kernel, get_fused_moe_quant_config, touching `apply_monolithic, _setup_kernel, get_fused_moe_quant_config`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite_speech.py` modified +3/-2 (5 lines); hunks: -45,9 +45,10 @@ def vllm_to_hf_output(; symbols: vllm_to_hf_output, granite_speech_attention_config
  - `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py` modified +376/-4 (380 lines); hunks: -20,7 +20,9; -46,11 +48,27 @@ def aiter_triton_kernel_w4a8_moe_forward(; symbols: aiter_triton_kernel_w4a8_moe_forward, activation_format, _supports_current_device, _supports_no_act_and_mul
  - `vllm/model_executor/layers/quantization/utils/fp8_utils.py` modified +31/-1 (32 lines); hunks: -875,10 +875,40 @@ def w8a8_triton_block_scaled_mm(; symbols: w8a8_triton_block_scaled_mm
  - `vllm/model_executor/layers/quantization/mxfp4.py` modified +19/-3 (22 lines); hunks: -480,6 +480,10 @@ def apply_monolithic(; -735,7 +739,12 @@ def _setup_kernel(; symbols: apply_monolithic, _setup_kernel, get_fused_moe_quant_config
  - `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` modified +9/-3 (12 lines); hunks: -222,11 +222,14 @@ def backend_to_kernel_cls(; -1263,6 +1266,7 @@ def convert_weight_to_mxfp4_moe_kernel_format(; symbols: backend_to_kernel_cls, convert_weight_to_mxfp4_moe_kernel_format
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite_speech.py
@@ -45,9 +45,10 @@ def vllm_to_hf_output(
-        from vllm.platforms.rocm import on_mi3xx
+        from vllm.platforms.rocm import get_cdna_version
-        if on_mi3xx():
+        # -1 (unknown arch) is truthy; gate on CDNA3+ like other call sites.
+        if get_cdna_version() > 2:
diff -- vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py
@@ -20,7 +20,9 @@
+    "AiterW4A16ExpertsMonolithic",
+    "aiter_triton_kernel_w4a16_moe_forward",
@@ -46,11 +48,27 @@ def aiter_triton_kernel_w4a8_moe_forward(
-    from aiter.ops.triton.moe_routing.routing import routing as aiter_routing
+    from vllm.platforms.rocm import on_gfx1250
+    try:
diff -- vllm/model_executor/layers/quantization/utils/fp8_utils.py
@@ -875,10 +875,40 @@ def w8a8_triton_block_scaled_mm(
-        output_dtype: The dtype of the returned tensor.
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite_speech.py` modified +3/-2
  - runtime: `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py` modified +376/-4; `vllm/model_executor/layers/quantization/utils/fp8_utils.py` modified +31/-1; `vllm/model_executor/layers/quantization/mxfp4.py` modified +19/-3; `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` modified +9/-3; `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +8/-3; `vllm/model_executor/kernels/linear/scaled_mm/rocm.py` modified +8/-3
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite_speech.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44941 - [MoE Refactor] Rename FusedMoE to FusedMoEFactory

- Link: https://github.com/vllm-project/vllm/pull/44941
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `6e311c6e2014`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 80 files, +243/-234, 1837 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -40,7 +40,7; -101,7 +101,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -40,7 +40,7; -101,7 +101,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -40,7 +40,7 @@
-    FusedMoE,
+    FusedMoEFactory,
@@ -101,7 +101,7 @@ def __init__(
-        self.experts = FusedMoE(
+        self.experts = FusedMoEFactory(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52092 - [CPU] Ship triton-cpu wheel and fix several hardcoded pin_memory=True

- Link: https://github.com/vllm-project/vllm/pull/52092
- Status/date: merged / 2026-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `373592ef57d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +50/-41, 243 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +3/-1 (4 lines); hunks: -61,6 +61,7; -732,7 +733,8 @@ def _build_input_features_mask(; symbols: _build_input_features_mask, _pad_and_stack_input_features, touching `_build_input_features_mask, _pad_and_stack_input_features`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +3/-1 (4 lines); hunks: -61,6 +61,7; -732,7 +733,8 @@ def _build_input_features_mask(; symbols: _build_input_features_mask, _pad_and_stack_input_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -61,6 +61,7 @@
+from vllm.utils.torch_utils import PIN_MEMORY
@@ -732,7 +733,8 @@ def _build_input_features_mask(
-        return input_features_mask.pin_memory().to(target_device, non_blocking=True)
+        masked = input_features_mask.pin_memory() if PIN_MEMORY else input_features_mask
+        return masked.to(target_device, non_blocking=True)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52147 - Standardise weight tying on `ParallelLMHead.tie_weights`

- Link: https://github.com/vllm-project/vllm/pull/52147
- Status/date: merged / 2026-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite4_vision.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `80d6d557f307`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +191/-214, 820 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -365,7 +365,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granite4_vision.py` modified +1/-1 (2 lines); hunks: -316,7 +316,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -505,7 +505,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -663,7 +663,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -365,7 +365,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/granite4_vision.py` modified +1/-1 (2 lines); hunks: -316,7 +316,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -505,7 +505,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -663,7 +663,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/granitemoeshared.py` modified +1/-1 (2 lines); hunks: -281,7 +281,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -365,7 +365,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-                self.lm_head.weight = self.model.embed_tokens.weight
+                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
diff -- vllm/model_executor/models/granite4_vision.py
@@ -316,7 +316,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-                self.lm_head.weight = self.model.embed_tokens.weight
+                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
diff -- vllm/model_executor/models/granitemoe.py
@@ -505,7 +505,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            self.lm_head.weight = self.model.embed_tokens.weight
+            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -663,7 +663,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            self.lm_head.weight = self.model.embed_tokens.weight
+            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -281,7 +281,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-1; `vllm/model_executor/models/granite4_vision.py` modified +1/-1; `vllm/model_executor/models/granitemoe.py` modified +1/-1; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1; `vllm/model_executor/models/granitemoeshared.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite4_vision.py`, `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43107 - [Core] Check for GPU CPU syncs during CI

- Link: https://github.com/vllm-project/vllm/pull/43107
- Status/date: merged / 2026-08-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `615d4cfadeb3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +607/-364, 1865 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +4/-2 (6 lines); hunks: -60,6 +60,7; -788,8 +789,9 @@ def _process_audio_input(; symbols: _process_audio_input, touching `_process_audio_input`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +4/-2 (6 lines); hunks: -60,6 +60,7; -788,8 +789,9 @@ def _process_audio_input(; symbols: _process_audio_input
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -60,6 +60,7 @@
+from vllm.utils.gpu_sync_debug import gpu_sync_allowed
@@ -788,8 +789,9 @@ def _process_audio_input(
-        # Apply mask on variable length audio features
-        masked_embeds = projected_embeds[audio_input["input_features_mask"]]
+        # Apply mask on variable length audio features.
+        with gpu_sync_allowed():
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52827 - [MM] Keep more metadata tensors on CPU

- Link: https://github.com/vllm-project/vllm/pull/52827
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `deeeae75d0e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +148/-83, 592 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite4_vision.py` modified +1/-1 (2 lines); hunks: -398,7 +398,7 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, touching `_get_mm_fields_config`.
- Code diff details:
  - `vllm/model_executor/models/granite4_vision.py` modified +1/-1 (2 lines); hunks: -398,7 +398,7 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -398,7 +398,7 @@ def _get_mm_fields_config(
-            image_sizes=MultiModalFieldConfig.batched("image"),
+            image_sizes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite4_vision.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52706 - [Model] Add GraniteSWA and GraniteMoeSWA via existing Granite

- Link: https://github.com/vllm-project/vllm/pull/52706
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_granite.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `31305736307e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +186/-207, 619 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +57/-150 (207 lines); hunks: -26,10 +26,10; -39,10 +39,7; symbols: GraniteMoeMoE, forward, GraniteMoeAttention, __init__, touching `GraniteMoeMoE, forward, GraniteMoeAttention`; `vllm/model_executor/models/granite.py` modified +66/-10 (76 lines); hunks: -22,14 +22,21; -49,18 +56,53; symbols: granite_layer_attn_params, GraniteMLP, __init__, forward, touching `granite_layer_attn_params, GraniteMLP, __init__`; `vllm/model_executor/models/granitemoeshared.py` modified +9/-42 (51 lines); hunks: -4,6 +4,10; -85,11 +89,11 @@ def __init__(; symbols: __init__, forward, load_weights, GraniteMoeSharedForCausalLM, touching `__init__, forward, load_weights`; `tests/models/language/generation/test_granite.py` modified +44/-5 (49 lines); hunks: -1,14 +1,20; -25,6 +31,8 @@ def test_models(; symbols: test_models, test_granite_swa_features_are_off_without_swa_config, test_granite_swa_features_resolve_per_layer, touching `test_models, test_granite_swa_features_are_off_without_swa_config, test_granite_swa_features_resolve_per_layer`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +57/-150 (207 lines); hunks: -26,10 +26,10; -39,10 +39,7; symbols: GraniteMoeMoE, forward, GraniteMoeAttention, __init__
  - `vllm/model_executor/models/granite.py` modified +66/-10 (76 lines); hunks: -22,14 +22,21; -49,18 +56,53; symbols: granite_layer_attn_params, GraniteMLP, __init__, forward
  - `vllm/model_executor/models/granitemoeshared.py` modified +9/-42 (51 lines); hunks: -4,6 +4,10; -85,11 +89,11 @@ def __init__(; symbols: __init__, forward, load_weights, GraniteMoeSharedForCausalLM
  - `tests/models/language/generation/test_granite.py` modified +44/-5 (49 lines); hunks: -1,14 +1,20; -25,6 +31,8 @@ def test_models(; symbols: test_models, test_granite_swa_features_are_off_without_swa_config, test_granite_swa_features_resolve_per_layer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -26,10 +26,10 @@
-from typing import Any
+from transformers.configuration_utils import PretrainedConfig
@@ -39,10 +39,7 @@
-from vllm.model_executor.layers.fused_moe import (
-    FusedMoEFactory,
-    fused_moe_make_expert_params_mapping,
diff -- vllm/model_executor/models/granite.py
@@ -22,14 +22,21 @@
-"""Inference-only IBM Granite model compatible with HuggingFace weights."""
+"""Inference-only IBM Granite model compatible with HuggingFace weights.
+Also serves the `granite_swa` checkpoints (`GraniteSWAForCausalLM`), supporting
+three additional features: per-layer sliding window attention (`layer_types`), a
+learnable per-head attention sink (`self_attn.sinks`), and a per-layer RoPE base
+(`layer_rope_theta`, with 0 for NoPE).
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -4,6 +4,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +57/-150; `vllm/model_executor/models/granite.py` modified +66/-10; `vllm/model_executor/models/granitemoeshared.py` modified +9/-42
  - tests: `tests/models/language/generation/test_granite.py` modified +44/-5
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51665 - Fix weight tying

- Link: https://github.com/vllm-project/vllm/pull/51665
- Status/date: merged / 2026-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `f0c14b4f776b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 70 files, +526/-238, 1287 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-6 (7 lines); hunks: -467,10 +467,5 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights, touching `make_empty_intermediate_tensors, load_weights`; `vllm/model_executor/models/granitemoe.py` modified +1/-2 (3 lines); hunks: -452,6 +452,5 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights, touching `make_empty_intermediate_tensors, load_weights`; `vllm/model_executor/models/granitemoeshared.py` modified +1/-2 (3 lines); hunks: -289,6 +289,5 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights, touching `make_empty_intermediate_tensors, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-6 (7 lines); hunks: -467,10 +467,5 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights
  - `vllm/model_executor/models/granitemoe.py` modified +1/-2 (3 lines); hunks: -452,6 +452,5 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights
  - `vllm/model_executor/models/granitemoeshared.py` modified +1/-2 (3 lines); hunks: -289,6 +289,5 @@ def make_empty_intermediate_tensors(; symbols: make_empty_intermediate_tensors, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -467,10 +467,5 @@ def make_empty_intermediate_tensors(
-        # With tie_word_embeddings, we can skip lm_head.weight
-        # The weight might appear unnecessarily in the files if the model is
-        # processed with quantization, LoRA, fine-tuning, etc.
-        skip_prefixes = ["lm_head."] if self.config.tie_word_embeddings else None
-        loader = AutoWeightsLoader(self, skip_prefixes=skip_prefixes)
+        loader = AutoWeightsLoader(self)
diff -- vllm/model_executor/models/granitemoe.py
@@ -452,6 +452,5 @@ def make_empty_intermediate_tensors(
-        skip_prefixes = ["lm_head."] if self.config.tie_word_embeddings else None
-        loader = AutoWeightsLoader(self, skip_prefixes=skip_prefixes)
+        loader = AutoWeightsLoader(self)
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -289,6 +289,5 @@ def make_empty_intermediate_tensors(
-        skip_prefixes = ["lm_head."] if self.config.tie_word_embeddings else None
-        loader = AutoWeightsLoader(self, skip_prefixes=skip_prefixes)
+        loader = AutoWeightsLoader(self)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-6; `vllm/model_executor/models/granitemoe.py` modified +1/-2; `vllm/model_executor/models/granitemoeshared.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53093 - [MM] Remove text components from ProcessorInputs

- Link: https://github.com/vllm-project/vllm/pull/53093
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `b00f475f09b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 92 files, +220/-806, 2780 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +0/-2 (2 lines); hunks: -185,7 +185,6 @@ def _call_hf_processor(; -198,7 +197,6 @@ def _call_hf_processor(; symbols: _call_hf_processor, touching `_call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +0/-2 (2 lines); hunks: -185,7 +185,6 @@ def _call_hf_processor(; -198,7 +197,6 @@ def _call_hf_processor(; symbols: _call_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -185,7 +185,6 @@ def _call_hf_processor(
-        tok_kwargs: Mapping[str, object],
@@ -198,7 +197,6 @@ def _call_hf_processor(
-            tok_kwargs=tok_kwargs,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53275
- Status/date: merged / 2026-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `0b19ebcacd0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 90 files, +1810/-1668, 5614 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +16/-12 (28 lines); hunks: -180,34 +180,38 @@ def get_replacement(item_idx: int):; symbols: get_replacement, _call_hf_processor, _get_hf_processor_text, _preprocess_hf_mm_data, touching `get_replacement, _call_hf_processor, _get_hf_processor_text`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +16/-12 (28 lines); hunks: -180,34 +180,38 @@ def get_replacement(item_idx: int):; symbols: get_replacement, _call_hf_processor, _get_hf_processor_text, _preprocess_hf_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -180,34 +180,38 @@ def get_replacement(item_idx: int):
-    def _call_hf_processor(
+    def _get_hf_processor_text(self, mm_counts: Mapping[str, int]) -> str:
+        return self.dummy_inputs.get_dummy_text(mm_counts)
+    def _preprocess_hf_mm_data(
-        prompt: str,
-        mm_kwargs: Mapping[str, object],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +16/-12
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53616 - [Mypy Fix] Mypy fix for "vllm/model_executor/models/[gG]"

- Link: https://github.com/vllm-project/vllm/pull/53616
- Status/date: merged / 2026-08-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py`; associated commits `70021a0081cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +350/-123, 1354 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +13/-3 (16 lines); hunks: -34,7 +34,7; -166,7 +166,9 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_replacement, get_dummy_mm_data, _parse_and_validate_audio_input, touching `_get_prompt_updates, get_replacement, get_dummy_mm_data`; `vllm/model_executor/models/granitemoehybrid.py` modified +7/-2 (9 lines); hunks: -270,6 +270,7 @@ def __init__(; -454,15 +455,19 @@ def _load_shard(n, p, shard_id):; symbols: __init__, _load_shard, _load_expert, touching `__init__, _load_shard, _load_expert`; `vllm/model_executor/models/granite4_vision.py` modified +2/-0 (2 lines); hunks: -130,6 +130,7 @@ def __init__(; -843,6 +844,7 @@ def embed_input_ids(; symbols: __init__, embed_input_ids, touching `__init__, embed_input_ids`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +13/-3 (16 lines); hunks: -34,7 +34,7; -166,7 +166,9 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_replacement, get_dummy_mm_data, _parse_and_validate_audio_input
  - `vllm/model_executor/models/granitemoehybrid.py` modified +7/-2 (9 lines); hunks: -270,6 +270,7 @@ def __init__(; -454,15 +455,19 @@ def _load_shard(n, p, shard_id):; symbols: __init__, _load_shard, _load_expert
  - `vllm/model_executor/models/granite4_vision.py` modified +2/-0 (2 lines); hunks: -130,6 +130,7 @@ def __init__(; -843,6 +844,7 @@ def embed_input_ids(; symbols: __init__, embed_input_ids
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -34,7 +34,7 @@
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import AudioDummyOptions, BaseDummyOptions
@@ -166,7 +166,9 @@ def _get_prompt_updates(
-            audio_length = audio.shape[-1]
+            if audio is None:
+                raise ValueError(f"Missing audio item {item_idx}")
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -270,6 +270,7 @@ def __init__(
+        self.rotary_emb: nn.Module | None
@@ -454,15 +455,19 @@ def _load_shard(n, p, shard_id):
-                weight_loader = getattr(param, "weight_loader", default_weight_loader)
+                weight_loader = getattr(param, "weight_loader", None)
+                if not callable(weight_loader):
+                    raise TypeError(f"{n} requires a shard-aware weight loader")
diff -- vllm/model_executor/models/granite4_vision.py
@@ -130,6 +130,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +13/-3; `vllm/model_executor/models/granitemoehybrid.py` modified +7/-2; `vllm/model_executor/models/granite4_vision.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/model_executor/models/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54079 - [Mypy] Fix mypy typing for model interfaces and H/I models

- Link: https://github.com/vllm-project/vllm/pull/54079
- Status/date: merged / 2026-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoehybrid.py`; associated commits `21fa2c5a2a47`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +222/-137, 983 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -395,7 +395,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, GraniteForCausalLM, touching `load_weights, GraniteForCausalLM`; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -587,7 +587,7 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM, touching `GraniteMoeHybridForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +1/-1 (2 lines); hunks: -395,7 +395,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, GraniteForCausalLM
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -587,7 +587,7 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -395,7 +395,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-    packed_modules_mapping = {
+    packed_modules_mapping: dict[str, list[str]] = {
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -587,7 +587,7 @@ class GraniteMoeHybridForCausalLM(
-    packed_modules_mapping = {
+    packed_modules_mapping: dict[str, list[str]] = {
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +1/-1; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54492 - [Frontend] Move engine/protocol.py out openai folder

- Link: https://github.com/vllm-project/vllm/pull/54492
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_granite4_tool_parser.py`, `vllm/reasoning/granite_reasoning_parser.py`, `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; associated commits `eeb549a74dbf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 194 files, +550/-585, 3199 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/granite4_tool_parser.py` modified +4/-4 (8 lines); hunks: -8,17 +8,17; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +4/-4 (8 lines); hunks: -10,17 +10,17; `tests/tool_parsers/test_granite4_tool_parser.py` modified +2/-2 (4 lines); hunks: -7,10 +7,10; `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7.
- Code diff details:
  - `vllm/tool_parsers/granite4_tool_parser.py` modified +4/-4 (8 lines); hunks: -8,17 +8,17
  - `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +4/-4 (8 lines); hunks: -10,17 +10,17
  - `tests/tool_parsers/test_granite4_tool_parser.py` modified +2/-2 (4 lines); hunks: -7,10 +7,10
  - `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/granite4_tool_parser.py
@@ -8,17 +8,17 @@
-from vllm.entrypoints.openai.chat_completion.protocol import (
-    ChatCompletionRequest,
-)
-from vllm.entrypoints.openai.engine.protocol import (
+from vllm.entrypoints.generate.base.protocol import (
+from vllm.entrypoints.openai.chat_completion.protocol import (
diff -- vllm/tool_parsers/granite_20b_fc_tool_parser.py
@@ -10,17 +10,17 @@
-from vllm.entrypoints.openai.chat_completion.protocol import (
-    ChatCompletionRequest,
-)
-from vllm.entrypoints.openai.engine.protocol import (
+from vllm.entrypoints.generate.base.protocol import (
+from vllm.entrypoints.openai.chat_completion.protocol import (
diff -- tests/tool_parsers/test_granite4_tool_parser.py
@@ -7,10 +7,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/granite4_tool_parser.py` modified +4/-4; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +4/-4; `vllm/reasoning/granite_reasoning_parser.py` modified +1/-1
  - tests: `tests/tool_parsers/test_granite4_tool_parser.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_granite4_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54052 - [Bugfix][Model] Fix GraniteMoeHybrid per-expert quantized weight loading

- Link: https://github.com/vllm-project/vllm/pull/54052
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `55aa766dc8c1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +7/-1, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +7/-1 (8 lines); hunks: -30,7 +30,10; -479,6 +482,9 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_quant_expert, touching `_load_quant_expert`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +7/-1 (8 lines); hunks: -30,7 +30,10; -479,6 +482,9 @@ def _load_quant_expert(name, loaded_weight):; symbols: _load_quant_expert
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -30,7 +30,10 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
+from vllm.model_executor.model_loader.weight_utils import (
+    default_weight_loader,
+    maybe_remap_moe_expert_param_name,
+)
@@ -479,6 +482,9 @@ def _load_quant_expert(name, loaded_weight):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +7/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55417 - [Rust Frontend] Correctly parse whitespace framing in model output

- Link: https://github.com/vllm-project/vllm/pull/55417
- Status/date: merged / 2026-09-09
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/json/granite4.rs`; associated commits `fc6b6e1feb26`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 36 files, +781/-316, 1881 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/json/granite4.rs` modified +1/-0 (1 lines); hunks: -222,6 +222,7 @@ fn header_event(input: &mut JsonToolInput ) -> ModalResult {; `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99 (273 lines); hunks: -4,6 +4,90; -18,54 +102,45 @@ use super::{ReasoningDelta, ReasoningError, Result};; `rust/src/parser/src/reasoning/tests.rs` modified +190/-10 (200 lines); hunks: -8,8 +8,9 @@ use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, Tok...; -57,7 +58,9 @@ pub(crate) fn content_str(delta: &ReasoningDelta) -> Option {; `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94 (109 lines); hunks: -3,89 +3,27; -97,32 +35,15 @@ impl ReasoningParser for Step3p5ReasoningParser {.
- Code diff details:
  - `rust/src/parser/src/tool/json/granite4.rs` modified +1/-0 (1 lines); hunks: -222,6 +222,7 @@ fn header_event(input: &mut JsonToolInput ) -> ModalResult {
  - `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99 (273 lines); hunks: -4,6 +4,90; -18,54 +102,45 @@ use super::{ReasoningDelta, ReasoningError, Result};
  - `rust/src/parser/src/reasoning/tests.rs` modified +190/-10 (200 lines); hunks: -8,8 +8,9 @@ use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, Tok...; -57,7 +58,9 @@ pub(crate) fn content_str(delta: &ReasoningDelta) -> Option {
  - `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94 (109 lines); hunks: -3,89 +3,27; -97,32 +35,15 @@ impl ReasoningParser for Step3p5ReasoningParser {
  - `rust/src/parser/src/reasoning/glm45.rs` added +48/-0 (48 lines); hunks: -0,0 +1,48
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -222,6 +222,7 @@ fn header_event(input: &mut JsonToolInput<'_>) -> ModalResult<Granite4Event> {
+        framed_start_marker: None,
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
-    KimiReasoningParser, MiniMaxM3ReasoningParser, Qwen3ReasoningParser, ReasoningDelta,
-    ReasoningParser, Result, SeedOssReasoningParser, Step3p5ReasoningParser,
+    DelimitedReasoningParserBuilder, KimiReasoningParser, MiniMaxM3ReasoningParser,
+    Qwen3ReasoningParser, ReasoningDelta, ReasoningParser, Result, SeedOssReasoningParser,
+    Step3p5ReasoningParser,
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/json/granite4.rs` modified +1/-0
  - runtime: `rust/src/parser/src/reasoning/delimited.rs` modified +174/-99; `rust/src/parser/src/reasoning/tests.rs` modified +190/-10; `rust/src/parser/src/reasoning/step3p5.rs` modified +15/-94; `rust/src/parser/src/reasoning/glm45.rs` added +48/-0; `rust/src/parser/src/reasoning/deepseek_v3.rs` added +45/-0; `rust/src/parser/src/reasoning/mod.rs` modified +21/-14
- Risk and verification: Runtime changes concentrate in `rust/src/parser/src/reasoning/delimited.rs`, `rust/src/parser/src/reasoning/tests.rs`, `rust/src/parser/src/reasoning/step3p5.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- Link: https://github.com/vllm-project/vllm/pull/52136
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite4_vision.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py`, `vllm/reasoning/granite_reasoning_parser.py` and 6 files; associated commits `8c1557a79c53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2002 files, +15050/-14295, 84301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +9/-3 (12 lines); hunks: -91,8 +91,7; -477,7 +476,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: GraniteSpeechAudioInputs, forward, GraniteSpeechConformerBlock, __init__, touching `GraniteSpeechAudioInputs, forward, GraniteSpeechConformerBlock`; `vllm/reasoning/granite_reasoning_parser.py` modified +9/-2 (11 lines); hunks: -16,8 +16,7; -65,6 +64,7 @@ def extract_reasoning(; symbols: GraniteReasoningParser, extract_reasoning, extract_reasoning_streaming, _is_reasoning_start_substr, touching `GraniteReasoningParser, extract_reasoning, extract_reasoning_streaming`; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +1/-2 (3 lines); hunks: -38,8 +38,7; symbols: Granite20bFCToolParser, touching `Granite20bFCToolParser`; `vllm/model_executor/models/granite.py` modified +1/-0 (1 lines); hunks: -84,6 +84,7 @@ def granite_layer_attn_params(; symbols: granite_layer_attn_params, touching `granite_layer_attn_params`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +9/-3 (12 lines); hunks: -91,8 +91,7; -477,7 +476,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: GraniteSpeechAudioInputs, forward, GraniteSpeechConformerBlock, __init__
  - `vllm/reasoning/granite_reasoning_parser.py` modified +9/-2 (11 lines); hunks: -16,8 +16,7; -65,6 +64,7 @@ def extract_reasoning(; symbols: GraniteReasoningParser, extract_reasoning, extract_reasoning_streaming, _is_reasoning_start_substr
  - `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +1/-2 (3 lines); hunks: -38,8 +38,7; symbols: Granite20bFCToolParser
  - `vllm/model_executor/models/granite.py` modified +1/-0 (1 lines); hunks: -84,6 +84,7 @@ def granite_layer_attn_params(; symbols: granite_layer_attn_params
  - `vllm/model_executor/models/granite4_vision.py` modified +1/-0 (1 lines); hunks: -684,6 +684,7 @@ def _get_all_layer_features(; symbols: _get_all_layer_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -91,8 +91,7 @@
-    """
-    Audio input features for Granite Speech model.
+    """Audio input features for Granite Speech model.
@@ -477,7 +476,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-    attention, and convolutional layers."""
+    attention, and convolutional layers.
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -16,8 +16,7 @@
-    """
-    Reasoning parser for IBM Granite.
+    """Reasoning parser for IBM Granite.
@@ -65,6 +64,7 @@ def extract_reasoning(
@@ -108,6 +108,7 @@ def extract_reasoning_streaming(
@@ -142,6 +143,7 @@ def _is_reasoning_start_substr(self, text: str) -> bool:
diff -- vllm/tool_parsers/granite_20b_fc_tool_parser.py
@@ -38,8 +38,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +9/-3; `vllm/reasoning/granite_reasoning_parser.py` modified +9/-2; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +1/-2; `vllm/model_executor/models/granite.py` modified +1/-0; `vllm/model_executor/models/granite4_vision.py` modified +1/-0; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`, `vllm/reasoning/granite_reasoning_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53610
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite_speech_plus.py`; associated commits `0b9e018fb941`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +1056/-1331, 4358 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +5/-19 (24 lines); hunks: -110,7 +110,7 @@ class GraniteSpeechAudioInputs(TensorSchema):; -135,7 +135,7 @@ def get_max_audio_len(self):; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, GraniteSpeechProcessingInfo, get_data_parser, touching `GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, GraniteSpeechProcessingInfo`; `vllm/model_executor/models/granite_speech_plus.py` modified +2/-2 (4 lines); hunks: -12,8 +12,8; -60,7 +60,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteSpeechPlusForConditionalGeneration, touching `forward, GraniteSpeechPlusForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +5/-19 (24 lines); hunks: -110,7 +110,7 @@ class GraniteSpeechAudioInputs(TensorSchema):; -135,7 +135,7 @@ def get_max_audio_len(self):; symbols: GraniteSpeechAudioInputs, GraniteSpeechMultiModalProcessingInfo, GraniteSpeechProcessingInfo, get_data_parser
  - `vllm/model_executor/models/granite_speech_plus.py` modified +2/-2 (4 lines); hunks: -12,8 +12,8; -60,7 +60,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteSpeechPlusForConditionalGeneration
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -110,7 +110,7 @@ class GraniteSpeechAudioInputs(TensorSchema):
-class GraniteSpeechMultiModalProcessingInfo(BaseProcessingInfo):
+class GraniteSpeechProcessingInfo(BaseProcessingInfo):
@@ -135,7 +135,7 @@ def get_max_audio_len(self):
-    BaseMultiModalProcessor[GraniteSpeechMultiModalProcessingInfo]
+    BaseMultiModalProcessor[GraniteSpeechProcessingInfo]
@@ -181,23 +181,9 @@ def get_replacement(item_idx: int):
diff -- vllm/model_executor/models/granite_speech_plus.py
@@ -12,8 +12,8 @@
-    GraniteSpeechMultiModalProcessingInfo,
+    GraniteSpeechProcessingInfo,
@@ -60,7 +60,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-    info=GraniteSpeechMultiModalProcessingInfo,
+    info=GraniteSpeechProcessingInfo,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +5/-19; `vllm/model_executor/models/granite_speech_plus.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite_speech_plus.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57212 - [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings

- Link: https://github.com/vllm-project/vllm/pull/57212
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `651a88c09ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 693 files, +2088/-4171, 20776 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-2 (3 lines); hunks: -462,8 +462,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteSpeechConformerBlock, __init__, touching `forward, GraniteSpeechConformerBlock, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-2 (3 lines); hunks: -462,8 +462,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteSpeechConformerBlock, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -462,8 +462,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-    attention, and convolutional layers.
-    """
+    attention, and convolutional layers."""
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57576 - [Multimodal] Type dummy options per modality

- Link: https://github.com/vllm-project/vllm/pull/57576
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `8a5cf5438728`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 93 files, +461/-720, 3441 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +4/-8 (12 lines); hunks: -34,7 +34,7; -208,17 +208,13 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +4/-8 (12 lines); hunks: -34,7 +34,7; -208,17 +208,13 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -34,7 +34,7 @@
-from vllm.config.multimodal import AudioDummyOptions, BaseDummyOptions
+from vllm.config.multimodal import MultiModalDummyOptions
@@ -208,17 +208,13 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions],
+        mm_options: MultiModalDummyOptions,
-        num_audios = mm_counts.get("audio", 0)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +4/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58234 - [MoE] Use GateLinear for all MoE models

- Link: https://github.com/vllm-project/vllm/pull/58234
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`; associated commits `de6674b0023b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +221/-225, 1257 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +5/-5 (10 lines); hunks: -39,11 +39,13; -94,12 +96,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +5/-5 (10 lines); hunks: -39,11 +39,13; -94,12 +96,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -39,11 +39,13 @@
-from vllm.model_executor.layers.fused_moe import FusedMoEFactory
+from vllm.model_executor.layers.fused_moe import (
+    FusedMoEFactory,
+    GateLinear,
+)
-    ReplicatedLinear,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49648 - [Bugfix][Tool Parser] Migrate Granite to the streaming Parser Engine

- Link: https://github.com/vllm-project/vllm/pull/49648
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_granite.py`, `tests/tool_parsers/test_granite_tool_parser.py`, `vllm/parser/granite.py`, `vllm/tool_parsers/granite_engine_tool_parser.py`; associated commits `15ed1262e708`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +631/-369, 1153 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_granite_tool_parser.py` modified +2/-19 (21 lines); hunks: -16,7 +16,7; -76,23 +76,6 @@ def test_config(self) -> ToolParserTestConfig:; symbols: TestGraniteToolParser, test_config, test_streaming_parallel_calls_batched_deltas, touching `TestGraniteToolParser, test_config, test_streaming_parallel_calls_batched_deltas`; `vllm/tool_parsers/granite_engine_tool_parser.py` added +8/-0 (8 lines); hunks: -0,0 +1,8; symbols: GraniteEngineToolParser, touching `GraniteEngineToolParser`; `tests/parser/engine/test_granite.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: mock_tokenizer, parser, _tokenize, _stream, touching `mock_tokenizer, parser, _tokenize`; `vllm/parser/granite.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: _granite_arg_converter, granite_config, GraniteParser, __init__, touching `_granite_arg_converter, granite_config, GraniteParser`.
- Code diff details:
  - `tests/tool_parsers/test_granite_tool_parser.py` modified +2/-19 (21 lines); hunks: -16,7 +16,7; -76,23 +76,6 @@ def test_config(self) -> ToolParserTestConfig:; symbols: TestGraniteToolParser, test_config, test_streaming_parallel_calls_batched_deltas
  - `vllm/tool_parsers/granite_engine_tool_parser.py` added +8/-0 (8 lines); hunks: -0,0 +1,8; symbols: GraniteEngineToolParser
  - `tests/parser/engine/test_granite.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: mock_tokenizer, parser, _tokenize, _stream
  - `vllm/parser/granite.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: _granite_arg_converter, granite_config, GraniteParser, __init__
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_granite_tool_parser.py
@@ -16,7 +16,7 @@
-from vllm.tool_parsers.granite_tool_parser import GraniteToolParser
+from vllm.tool_parsers.granite_engine_tool_parser import GraniteEngineToolParser
@@ -76,23 +76,6 @@ def test_config(self) -> ToolParserTestConfig:
-            # xfail markers
-            xfail_streaming={
-                "test_malformed_input": (
diff -- vllm/tool_parsers/granite_engine_tool_parser.py
@@ -0,0 +1,8 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from vllm.parser.engine.registered_adapters import GraniteParserToolAdapter
+class GraniteEngineToolParser(GraniteParserToolAdapter):  # type: ignore[valid-type, misc]
+    structural_tag_model = None
diff -- tests/parser/engine/test_granite.py
@@ -0,0 +1,234 @@
+# SPDX-License-Identifier: Apache-2.0
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_granite_tool_parser.py` modified +2/-19; `tests/parser/engine/test_granite.py` added +234/-0
  - runtime: `vllm/tool_parsers/granite_engine_tool_parser.py` added +8/-0; `vllm/parser/granite.py` added +88/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_granite_tool_parser.py`, `tests/parser/engine/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58550 - [Chore] Use Transformers v5 names and drop redundant processor `use_fast`

- Link: https://github.com/vllm-project/vllm/pull/58550
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite_speech_plus.py`, `vllm/model_executor/models/granitemoe.py`; associated commits `d881812500b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 218 files, +869/-813, 6698 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +8/-8 (16 lines); hunks: -31,7 +31,7; -229,7 +229,7 @@ def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:; symbols: get_dummy_text, GraniteSpeechEncoderProjector, __init__, GraniteSpeechConformerFeedForward, touching `get_dummy_text, GraniteSpeechEncoderProjector, __init__`; `vllm/model_executor/models/granite.py` modified +2/-2 (4 lines); hunks: -36,7 +36,7; -72,7 +72,7; symbols: granite_layer_attn_params, touching `granite_layer_attn_params`; `vllm/model_executor/models/granite_speech_plus.py` modified +2/-2 (4 lines); hunks: -3,7 +3,7; -68,7 +68,7 @@ class GraniteSpeechPlusForConditionalGeneration(GraniteSpeechF...; symbols: GraniteSpeechPlusForConditionalGeneration, _build_encoder, touching `GraniteSpeechPlusForConditionalGeneration, _build_encoder`; `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -29,7 +29,7; -141,7 +141,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteMoeAttention, __init__, touching `forward, GraniteMoeAttention, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +8/-8 (16 lines); hunks: -31,7 +31,7; -229,7 +229,7 @@ def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:; symbols: get_dummy_text, GraniteSpeechEncoderProjector, __init__, GraniteSpeechConformerFeedForward
  - `vllm/model_executor/models/granite.py` modified +2/-2 (4 lines); hunks: -36,7 +36,7; -72,7 +72,7; symbols: granite_layer_attn_params
  - `vllm/model_executor/models/granite_speech_plus.py` modified +2/-2 (4 lines); hunks: -3,7 +3,7; -68,7 +68,7 @@ class GraniteSpeechPlusForConditionalGeneration(GraniteSpeechF...; symbols: GraniteSpeechPlusForConditionalGeneration, _build_encoder
  - `vllm/model_executor/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -29,7 +29,7; -141,7 +141,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteMoeAttention, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -31,7 +31,7 @@
-from transformers import BatchFeature, PretrainedConfig
+from transformers import BatchFeature, PreTrainedConfig
@@ -229,7 +229,7 @@ def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
-        config: PretrainedConfig,
+        config: PreTrainedConfig,
@@ -287,7 +287,7 @@ class GraniteSpeechConformerFeedForward(nn.Module):
diff -- vllm/model_executor/models/granite.py
@@ -36,7 +36,7 @@
-from transformers.configuration_utils import PretrainedConfig
+from transformers.configuration_utils import PreTrainedConfig
@@ -72,7 +72,7 @@
-    config: PretrainedConfig, layer_idx: int
+    config: PreTrainedConfig, layer_idx: int
diff -- vllm/model_executor/models/granite_speech_plus.py
@@ -3,7 +3,7 @@
-from transformers import PretrainedConfig
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +8/-8; `vllm/model_executor/models/granite.py` modified +2/-2; `vllm/model_executor/models/granite_speech_plus.py` modified +2/-2; `vllm/model_executor/models/granitemoe.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/granite_speech_plus.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55957 - [Feature][Frontend] Add granite_thinking_parser reasoning parser for Granite 4.2

- Link: https://github.com/vllm-project/vllm/pull/55957
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_granite_thinking_reasoning_parser.py`, `vllm/parser/granite_thinking.py`, `vllm/reasoning/granite_thinking_engine_reasoning_parser.py`; associated commits `83db8c83904d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +834/-2, 915 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/reasoning/test_granite_thinking_reasoning_parser.py` added +643/-0 (643 lines); hunks: -0,0 +1,643; symbols: ReasoningCase, GraniteThinkingTokenizer, __init__, get_vocab, touching `ReasoningCase, GraniteThinkingTokenizer, __init__`; `vllm/reasoning/granite_thinking_engine_reasoning_parser.py` added +8/-0 (8 lines); hunks: -0,0 +1,8; `vllm/parser/granite_thinking.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: granite_thinking_config, GraniteThinkingParser, __init__, reasoning_ended, touching `granite_thinking_config, GraniteThinkingParser, __init__`.
- Code diff details:
  - `tests/reasoning/test_granite_thinking_reasoning_parser.py` added +643/-0 (643 lines); hunks: -0,0 +1,643; symbols: ReasoningCase, GraniteThinkingTokenizer, __init__, get_vocab
  - `vllm/reasoning/granite_thinking_engine_reasoning_parser.py` added +8/-0 (8 lines); hunks: -0,0 +1,8
  - `vllm/parser/granite_thinking.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: granite_thinking_config, GraniteThinkingParser, __init__, reasoning_ended
- Key code excerpts:

```diff
diff -- tests/reasoning/test_granite_thinking_reasoning_parser.py
@@ -0,0 +1,643 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import TypedDict
+import pytest
+import regex as re
+from tests.reasoning.utils import run_reasoning_extraction
diff -- vllm/reasoning/granite_thinking_engine_reasoning_parser.py
@@ -0,0 +1,8 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from vllm.parser.engine.registered_adapters import (
+    GraniteThinkingParserReasoningAdapter,
+)
+__all__ = ["GraniteThinkingParserReasoningAdapter"]
diff -- vllm/parser/granite_thinking.py
@@ -0,0 +1,131 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/reasoning/test_granite_thinking_reasoning_parser.py` added +643/-0
  - runtime: `vllm/reasoning/granite_thinking_engine_reasoning_parser.py` added +8/-0; `vllm/parser/granite_thinking.py` added +131/-0
- Risk and verification: The selected diff files include tests in `tests/reasoning/test_granite_thinking_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55939 - [MyPy][3/N] Fix MyPy errors in test groups (part 3)

- Link: https://github.com/vllm-project/vllm/pull/55939
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_granite_thinking_reasoning_parser.py`; associated commits `5225f1bacb90`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 118 files, +948/-605, 5299 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/reasoning/test_granite_thinking_reasoning_parser.py` modified +22/-21 (43 lines); hunks: -1,10 +1,11; -52,8 +53,8 @@ def decode(self, token_ids: list[int]) -> str:; symbols: decode, tokenizer, test_granite_thinking_reasoning, touching `decode, tokenizer, test_granite_thinking_reasoning`.
- Code diff details:
  - `tests/reasoning/test_granite_thinking_reasoning_parser.py` modified +22/-21 (43 lines); hunks: -1,10 +1,11; -52,8 +53,8 @@ def decode(self, token_ids: list[int]) -> str:; symbols: decode, tokenizer, test_granite_thinking_reasoning
- Key code excerpts:

```diff
diff -- tests/reasoning/test_granite_thinking_reasoning_parser.py
@@ -1,10 +1,11 @@
-from typing import TypedDict
+from typing import TypedDict, cast
+from transformers import PreTrainedTokenizerBase
@@ -52,8 +53,8 @@ def decode(self, token_ids: list[int]) -> str:
-def tokenizer():
-    return GraniteThinkingTokenizer()
```

- Extracted files (not manually reviewed):
  - tests: `tests/reasoning/test_granite_thinking_reasoning_parser.py` modified +22/-21
- Risk and verification: The selected diff files include tests in `tests/reasoning/test_granite_thinking_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59762 - [Misc] Remove code paths for Transformers < 5.16.1

- Link: https://github.com/vllm-project/vllm/pull/59762
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_granite.py`; associated commits `5d20979fc90a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +142/-757, 1593 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/language/generation/test_granite.py` modified +7/-10 (17 lines); hunks: -5,16 +5,15; -31,8 +30,6 @@ def test_models(; symbols: test_models, touching `test_models`; `vllm/model_executor/models/transformers/multimodal.py` modified +10/-335 (345 lines); hunks: -23,17 +23,11; -42,26 +36,15; symbols: get_dummy_mm_data, _MultiModalProcessorBase, MultiModalProcessor, _get_modality_field_names, touching `get_dummy_mm_data, _MultiModalProcessorBase, MultiModalProcessor`; `vllm/tokenizers/registry.py` modified +0/-28 (28 lines); hunks: -7,12 +7,6; -32,8 +26,6; symbols: get_tokenizer, touching `get_tokenizer`; `vllm/reasoning/hy_v4_reasoning_parser.py` modified +12/-15 (27 lines); hunks: -48,21 +48,18 @@ def detect_token_suffix(tokenizer: TokenizerLike) -> str:; symbols: detect_token_suffix, touching `detect_token_suffix`.
- Code diff details:
  - `tests/models/language/generation/test_granite.py` modified +7/-10 (17 lines); hunks: -5,16 +5,15; -31,8 +30,6 @@ def test_models(; symbols: test_models
  - `vllm/model_executor/models/transformers/multimodal.py` modified +10/-335 (345 lines); hunks: -23,17 +23,11; -42,26 +36,15; symbols: get_dummy_mm_data, _MultiModalProcessorBase, MultiModalProcessor, _get_modality_field_names
  - `vllm/tokenizers/registry.py` modified +0/-28 (28 lines); hunks: -7,12 +7,6; -32,8 +26,6; symbols: get_tokenizer
  - `vllm/reasoning/hy_v4_reasoning_parser.py` modified +12/-15 (27 lines); hunks: -48,21 +48,18 @@ def detect_token_suffix(tokenizer: TokenizerLike) -> str:; symbols: detect_token_suffix
  - `vllm/tool_parsers/hy_v4_tool_parser.py` modified +12/-15 (27 lines); hunks: -104,21 +104,18 @@ def detect_token_suffix(tokenizer: TokenizerLike) -> str:; symbols: detect_token_suffix
- Key code excerpts:

```diff
diff -- tests/models/language/generation/test_granite.py
@@ -5,16 +5,15 @@
-from ...utils import check_logprobs_close, check_transformers_version
+from ...utils import check_logprobs_close
-# model -> minimum transformers version, or None if unconstrained
-MODELS = {
+MODELS = [
-    "ibm/PowerLM-3b": None,
diff -- vllm/model_executor/models/transformers/multimodal.py
@@ -23,17 +23,11 @@
-from packaging.version import Version
-from vllm.inputs import (
-    MultiModalDataBuiltins,
-    MultiModalDataDict,
-    MultiModalInput,
-    mm_input,
diff -- vllm/tokenizers/registry.py
@@ -7,12 +7,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/language/generation/test_granite.py` modified +7/-10
  - runtime: `vllm/model_executor/models/transformers/multimodal.py` modified +10/-335; `vllm/tokenizers/registry.py` modified +0/-28; `vllm/reasoning/hy_v4_reasoning_parser.py` modified +12/-15; `vllm/tool_parsers/hy_v4_tool_parser.py` modified +12/-15; `vllm/transformers_utils/processors/voxtral.py` modified +2/-12; `vllm/model_executor/models/mistral3.py` modified +0/-13
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59975 - [Bugfix] Fix Mamba page size AssertionError with spec decoding on GraniteMoeHybrid, FalconH1 and Zamba2

- Link: https://github.com/vllm-project/vllm/pull/59975
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `d0d6e5f3a26f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +46/-0, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -647,6 +647,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, touching `get_mamba_state_shape_from_config`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -647,6 +647,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -647,6 +647,7 @@ def get_mamba_state_shape_from_config(
+            num_spec=vllm_config.num_speculative_tokens,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57329 - [Feat][Mamba2] Enable internal prefill checkpoints

- Link: https://github.com/vllm-project/vllm/pull/57329
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py`; associated commits `e11962fc1ce5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +586/-23, 796 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py` modified +4/-0 (4 lines); hunks: -24,6 +24,10 @@ def server():; symbols: server, touching `server`; `vllm/model_executor/layers/mamba/ops/ssd_checkpoint.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: _store_prefill_checkpoint_kernel, store_prefill_checkpoint, touching `_store_prefill_checkpoint_kernel, store_prefill_checkpoint`; `vllm/model_executor/layers/mamba/mamba_mixer2.py` modified +38/-3 (41 lines); hunks: -3,11 +3,12; -39,6 +40,7; symbols: conv_ssm_forward, touching `conv_ssm_forward`; `vllm/model_executor/layers/mamba/checkpoint.py` modified +4/-0 (4 lines); hunks: -70,6 +70,9 @@ def _gather_checkpoint_state_indices(; -139,6 +142,7 @@ def build(; symbols: _gather_checkpoint_state_indices, MambaPrefillCheckpointMetadata, build, touching `_gather_checkpoint_state_indices, MambaPrefillCheckpointMetadata, build`.
- Code diff details:
  - `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py` modified +4/-0 (4 lines); hunks: -24,6 +24,10 @@ def server():; symbols: server
  - `vllm/model_executor/layers/mamba/ops/ssd_checkpoint.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: _store_prefill_checkpoint_kernel, store_prefill_checkpoint
  - `vllm/model_executor/layers/mamba/mamba_mixer2.py` modified +38/-3 (41 lines); hunks: -3,11 +3,12; -39,6 +40,7; symbols: conv_ssm_forward
  - `vllm/model_executor/layers/mamba/checkpoint.py` modified +4/-0 (4 lines); hunks: -70,6 +70,9 @@ def _gather_checkpoint_state_indices(; -139,6 +142,7 @@ def build(; symbols: _gather_checkpoint_state_indices, MambaPrefillCheckpointMetadata, build
  - `vllm/v1/attention/backends/mamba_attn.py` modified +46/-14 (60 lines); hunks: -233,13 +233,14 @@ def build(; -251,20 +252,34 @@ def _compute_chunk_metadata(; symbols: build, _compute_chunk_metadata, _prefill_cpu_metadata
- Key code excerpts:

```diff
diff -- tests/entrypoints/tool_parsers/test_granite4_tool_parser.py
@@ -24,6 +24,10 @@ def server():
+        # Streaming and non-streaming runs must match bitwise; a prefix-cache
+        # hit resumes the second from a mid-prefill Mamba checkpoint, whose
+        # numerics differ slightly from the cold single-pass prefill.
+        "--no-enable-prefix-caching",
diff -- vllm/model_executor/layers/mamba/ops/ssd_checkpoint.py
@@ -0,0 +1,115 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import torch
+from vllm.model_executor.layers.mamba.checkpoint import (
+    MambaPrefillCheckpointMetadata,
+)
diff -- vllm/model_executor/layers/mamba/mamba_mixer2.py
@@ -3,11 +3,12 @@
+from dataclasses import replace
-from vllm.config import CacheConfig, ModelConfig, get_current_vllm_config
```

- Extracted files (not manually reviewed):
  - tests: `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py` modified +4/-0
  - runtime: `vllm/model_executor/layers/mamba/ops/ssd_checkpoint.py` added +115/-0; `vllm/model_executor/layers/mamba/mamba_mixer2.py` modified +38/-3; `vllm/model_executor/layers/mamba/checkpoint.py` modified +4/-0; `vllm/v1/attention/backends/mamba_attn.py` modified +46/-14; `vllm/v1/attention/backends/mamba2_attn.py` modified +53/-6
- Risk and verification: The selected diff files include tests in `tests/entrypoints/tool_parsers/test_granite4_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60623 - [Chore] Remove vendored code made redundant by Transformers 5.16.1

- Link: https://github.com/vllm-project/vllm/pull/60623
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`, `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py`; associated commits `2c99ee933382`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 76 files, +719/-3268, 5165 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite4_vision.py` modified +42/-54 (96 lines); hunks: -493,13 +493,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -517,20 +513,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _pack_and_unpad_image_features, touching `__init__, _pack_and_unpad_image_features`; `vllm/transformers_utils/configs/granite4_vision.py` removed +0/-94 (94 lines); hunks: -1,94 +0,0; symbols: Granite4VisionConfig, __init__, touching `Granite4VisionConfig, __init__`; `vllm/transformers_utils/processors/granite4_vision.py` removed +0/-78 (78 lines); hunks: -1,78 +0,0; symbols: Granite4VisionProcessor, __init__, _get_number_of_features, touching `Granite4VisionProcessor, __init__, _get_number_of_features`; `vllm/model_executor/models/granite_speech.py` modified +2/-5 (7 lines); hunks: -158,9 +158,7 @@ def _get_prompt_updates(; -221,8 +219,7 @@ def get_dummy_mm_data(; symbols: _get_prompt_updates, get_replacement, get_dummy_mm_data, get_dummy_text, touching `_get_prompt_updates, get_replacement, get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/granite4_vision.py` modified +42/-54 (96 lines); hunks: -493,13 +493,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -517,20 +513,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _pack_and_unpad_image_features
  - `vllm/transformers_utils/configs/granite4_vision.py` removed +0/-94 (94 lines); hunks: -1,94 +0,0; symbols: Granite4VisionConfig, __init__
  - `vllm/transformers_utils/processors/granite4_vision.py` removed +0/-78 (78 lines); hunks: -1,78 +0,0; symbols: Granite4VisionProcessor, __init__, _get_number_of_features
  - `vllm/model_executor/models/granite_speech.py` modified +2/-5 (7 lines); hunks: -158,9 +158,7 @@ def _get_prompt_updates(; -221,8 +219,7 @@ def get_dummy_mm_data(; symbols: _get_prompt_updates, get_replacement, get_dummy_mm_data, get_dummy_text
  - `vllm/model_executor/models/granitemoehybrid.py` modified +0/-4 (4 lines); hunks: -320,10 +320,6 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -493,13 +493,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-            # image_newline parameter
-            if config.use_image_newline_parameter:
-                self.image_newline = nn.Parameter(
-                    torch.empty(config.text_config.hidden_size)
-                )
-            else:
diff -- vllm/transformers_utils/configs/granite4_vision.py
@@ -1,94 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-from typing import Any
-import transformers
-class Granite4VisionConfig(transformers.PreTrainedConfig):
-    """Configuration for Granite 4 Vision model.
diff -- vllm/transformers_utils/processors/granite4_vision.py
@@ -1,78 +0,0 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite4_vision.py` modified +42/-54; `vllm/transformers_utils/configs/granite4_vision.py` removed +0/-94; `vllm/transformers_utils/processors/granite4_vision.py` removed +0/-78; `vllm/model_executor/models/granite_speech.py` modified +2/-5; `vllm/model_executor/models/granitemoehybrid.py` modified +0/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite4_vision.py`, `vllm/transformers_utils/configs/granite4_vision.py`, `vllm/transformers_utils/processors/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60855 - [Model] Support EAGLE3/DFlash aux hidden states for Granite

- Link: https://github.com/vllm-project/vllm/pull/60855
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite.py`; associated commits `46fb84c2d4ef`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +22/-5, 70 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite.py` modified +22/-5 (27 lines); hunks: -60,7 +60,13; -307,7 +313,7 @@ def forward(; symbols: forward, GraniteModel, touching `forward, GraniteModel`.
- Code diff details:
  - `vllm/model_executor/models/granite.py` modified +22/-5 (27 lines); hunks: -60,7 +60,13; -307,7 +313,7 @@ def forward(; symbols: forward, GraniteModel
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite.py
@@ -60,7 +60,13 @@
-from .interfaces import SupportsLoRA, SupportsPP, SupportsQuant
+from .interfaces import (
+    EagleModelMixin,
+    SupportsEagle3,
+    SupportsLoRA,
+    SupportsPP,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite.py` modified +22/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60522 - [Misc] mv chat_utils.py to renderers.

- Link: https://github.com/vllm-project/vllm/pull/60522
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; associated commits `c1692c85f162`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +185/-187, 1564 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/granite4_tool_parser.py` modified +1/-1 (2 lines); hunks: -7,7 +7,6; -21,6 +20,7; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +1/-1 (2 lines); hunks: -9,7 +9,6; -22,6 +21,7.
- Code diff details:
  - `vllm/tool_parsers/granite4_tool_parser.py` modified +1/-1 (2 lines); hunks: -7,7 +7,6; -21,6 +20,7
  - `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +1/-1 (2 lines); hunks: -9,7 +9,6; -22,6 +21,7
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/granite4_tool_parser.py
@@ -7,7 +7,6 @@
-from vllm.entrypoints.chat_utils import make_tool_call_id
@@ -21,6 +20,7 @@
+from vllm.renderers.chat_utils import make_tool_call_id
diff -- vllm/tool_parsers/granite_20b_fc_tool_parser.py
@@ -9,7 +9,6 @@
-from vllm.entrypoints.chat_utils import make_tool_call_id
@@ -22,6 +21,7 @@
+from vllm.renderers.chat_utils import make_tool_call_id
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/granite4_tool_parser.py` modified +1/-1; `vllm/tool_parsers/granite_20b_fc_tool_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/granite4_tool_parser.py`, `vllm/tool_parsers/granite_20b_fc_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60043 - [Core][Mamba] Remove leftovers of mamba_cache_mode="all"

- Link: https://github.com/vllm-project/vllm/pull/60043
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `2cc2e68d1c56`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +161/-344, 1211 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +0/-2 (2 lines); hunks: -42,7 +42,6; -587,7 +586,6 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM, touching `GraniteMoeHybridForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +0/-2 (2 lines); hunks: -42,7 +42,6; -587,7 +586,6 @@ class GraniteMoeHybridForCausalLM(; symbols: GraniteMoeHybridForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -42,7 +42,6 @@
-    SupportsMambaPrefixCaching,
@@ -587,7 +586,6 @@ class GraniteMoeHybridForCausalLM(
-    SupportsMambaPrefixCaching,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61110 - [Model] Support EAGLE3/DFlash aux hidden states for GraniteMoe and GraniteMoeShared

- Link: https://github.com/vllm-project/vllm/pull/61110
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; associated commits `9e2b579aabe9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +28/-10, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoe.py` modified +14/-5 (19 lines); hunks: -61,7 +61,7; -301,7 +301,7 @@ def forward(; symbols: forward, GraniteMoeModel, touching `forward, GraniteMoeModel`; `vllm/model_executor/models/granitemoeshared.py` modified +14/-5 (19 lines); hunks: -35,7 +35,7; -151,7 +151,7 @@ def forward(; symbols: forward, GraniteMoeSharedModel, __init__, touching `forward, GraniteMoeSharedModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoe.py` modified +14/-5 (19 lines); hunks: -61,7 +61,7; -301,7 +301,7 @@ def forward(; symbols: forward, GraniteMoeModel
  - `vllm/model_executor/models/granitemoeshared.py` modified +14/-5 (19 lines); hunks: -35,7 +35,7; -151,7 +151,7 @@ def forward(; symbols: forward, GraniteMoeSharedModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoe.py
@@ -61,7 +61,7 @@
-from .interfaces import SupportsLoRA, SupportsPP
+from .interfaces import EagleModelMixin, SupportsEagle3, SupportsLoRA, SupportsPP
@@ -301,7 +301,7 @@ def forward(
-class GraniteMoeModel(nn.Module):
+class GraniteMoeModel(nn.Module, EagleModelMixin):
@@ -353,7 +353,7 @@ def forward(
diff -- vllm/model_executor/models/granitemoeshared.py
@@ -35,7 +35,7 @@
-from .interfaces import SupportsLoRA, SupportsPP
+from .interfaces import EagleModelMixin, SupportsEagle3, SupportsLoRA, SupportsPP
@@ -151,7 +151,7 @@ def forward(
-class GraniteMoeSharedModel(nn.Module):
+class GraniteMoeSharedModel(nn.Module, EagleModelMixin):
@@ -190,7 +190,7 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoe.py` modified +14/-5; `vllm/model_executor/models/granitemoeshared.py` modified +14/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoe.py`, `vllm/model_executor/models/granitemoeshared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml` added +86/-0 (86 lines); hunks: -0,0 +1,86.
- Code diff details:
  - `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml` added +86/-0 (86 lines); hunks: -0,0 +1,86
- Key code excerpts:

```diff
diff -- recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml
@@ -0,0 +1,86 @@
+meta:
+  title: "Granite-3.2-2B-Instruct"
+  slug: "granite-3.2-2b-instruct"
+  provider: "IBM Granite"
+  description: "IBM Granite 3.2 2B instruction-tuned dense language model with long-context support."
+  date_added: 2026-08-19
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml` added +86/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62874 - [Rust Frontend] Pass attributed deltas and the tokenizer to tool parsers

- Link: https://github.com/vllm-project/vllm/pull/62874
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/benches/granite4.rs`, `rust/src/parser/src/tool/json/granite4.rs`; associated commits `6968d8313164`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 47 files, +272/-155, 1618 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/json/granite4.rs` modified +4/-3 (7 lines); hunks: -1,6 +1,7; -152,15 +153,15 @@ impl Granite4ToolParser {; `rust/src/parser/benches/granite4.rs` modified +2/-2 (4 lines); hunks: -8,7 +8,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};; -27,7 +27,7 @@ fn object_args_fixture() -> String {.
- Code diff details:
  - `rust/src/parser/src/tool/json/granite4.rs` modified +4/-3 (7 lines); hunks: -1,6 +1,7; -152,15 +153,15 @@ impl Granite4ToolParser {
  - `rust/src/parser/benches/granite4.rs` modified +2/-2 (4 lines); hunks: -8,7 +8,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};; -27,7 +27,7 @@ fn object_args_fixture() -> String {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -1,6 +1,7 @@
+use vllm_tokenizer::{DecodedText, DynTokenizer};
@@ -152,15 +153,15 @@ impl Granite4ToolParser {
-    fn create(tools: &[Tool]) -> Result<Box<dyn ToolParser>>
+    fn create(tools: &[Tool], _tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>>
-    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
-        self.buffer.push_str(chunk);
diff -- rust/src/parser/benches/granite4.rs
@@ -8,7 +8,7 @@ use vllm_parser::tool::test_utils::{split_by_chars, test_tools};
-use utils::feed_parser;
+use utils::{feed_parser, test_tokenizer};
@@ -27,7 +27,7 @@ fn object_args_fixture() -> String {
-    Granite4ToolParser::create(tools).expect("Granite4 parser should initialize")
+    Granite4ToolParser::create(tools, test_tokenizer()).expect("Granite4 parser should initialize")
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/json/granite4.rs` modified +4/-3; `rust/src/parser/benches/granite4.rs` modified +2/-2
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #63050 - [Bugfix][Model] Load Granite Speech checkpoints saved by Transformers v5

- Link: https://github.com/vllm-project/vllm/pull/63050
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `390836a39366`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +12/-2, 35 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +12/-2 (14 lines); hunks: -72,7 +72,12; -567,6 +572,11 @@ class GraniteSpeechForConditionalGeneration(; symbols: GraniteSpeechForConditionalGeneration, get_placeholder_str, load_weights, get_mm_mapping, touching `GraniteSpeechForConditionalGeneration, get_placeholder_str, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +12/-2 (14 lines); hunks: -72,7 +72,12; -567,6 +572,11 @@ class GraniteSpeechForConditionalGeneration(; symbols: GraniteSpeechForConditionalGeneration, get_placeholder_str, load_weights, get_mm_mapping
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -72,7 +72,12 @@
-from .utils import AutoWeightsLoader, init_vllm_registered_model, maybe_prefix
+from .utils import (
+    AutoWeightsLoader,
+    WeightsMapper,
+    init_vllm_registered_model,
+    maybe_prefix,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +12/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63569 - [Tool Calling] Migrate llama3_json parser to parser engine

- Link: https://github.com/vllm-project/vllm/pull/63569
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_granite.py`, `vllm/parser/granite.py`; associated commits `938be2d83d18`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +695/-660, 1583 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/parser/granite.py` modified +4/-3 (7 lines); hunks: -9,8 +9,8; -24,6 +24,7; symbols: granite_config, touching `granite_config`; `tests/parser/engine/test_granite.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7.
- Code diff details:
  - `vllm/parser/granite.py` modified +4/-3 (7 lines); hunks: -9,8 +9,8; -24,6 +24,7; symbols: granite_config
  - `tests/parser/engine/test_granite.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7
- Key code excerpts:

```diff
diff -- vllm/parser/granite.py
@@ -9,8 +9,8 @@
-and any surrounding prose is content. The engine's ``tool_call_body_array``
-mode splits the array into one call per element and extracts each name via the
+and any surrounding prose is content. The engine's JSON-array collection mode
+splits the array into one call per element and extracts each name via the
@@ -24,6 +24,7 @@
+    ToolCallBodyCollection,
diff -- tests/parser/engine/test_granite.py
@@ -5,7 +5,7 @@
-engine's ``tool_call_body_array`` mode splits the array into one call per
+engine's JSON-array collection mode splits the array into one call per
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/parser/granite.py` modified +4/-3
  - tests: `tests/parser/engine/test_granite.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65216 - [Frontend] Add granite_toolcall_parser for Granite 4.2 tool calling

- Link: https://github.com/vllm-project/vllm/pull/65216
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_parsers/test_granite_toolcall_parser.py`, `vllm/parser/granite_toolcall.py`, `vllm/tool_parsers/granite_toolcall_parser.py`; associated commits `8eff67c67ae0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +199/-0, 230 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_parsers/test_granite_toolcall_parser.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: _tool_call, granite_tokenizer, TestGraniteToolCallParser, test_config, touching `_tool_call, granite_tokenizer, TestGraniteToolCallParser`; `vllm/tool_parsers/granite_toolcall_parser.py` added +11/-0 (11 lines); hunks: -0,0 +1,11; symbols: GraniteToolCallToolParser, touching `GraniteToolCallToolParser`; `vllm/parser/granite_toolcall.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: GraniteToolCallParser, extracts, touching `GraniteToolCallParser, extracts`.
- Code diff details:
  - `tests/tool_parsers/test_granite_toolcall_parser.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: _tool_call, granite_tokenizer, TestGraniteToolCallParser, test_config
  - `vllm/tool_parsers/granite_toolcall_parser.py` added +11/-0 (11 lines); hunks: -0,0 +1,11; symbols: GraniteToolCallToolParser
  - `vllm/parser/granite_toolcall.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: GraniteToolCallParser, extracts
- Key code excerpts:

```diff
diff -- tests/tool_parsers/test_granite_toolcall_parser.py
@@ -0,0 +1,131 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import json
+import pytest
+from tests.tool_parsers.common_tests import ToolParserTestConfig, ToolParserTests
+from tests.tool_parsers.utils import run_tool_extraction
diff -- vllm/tool_parsers/granite_toolcall_parser.py
@@ -0,0 +1,11 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from vllm.parser.engine.registered_adapters import GraniteToolCallParserToolAdapter
+class GraniteToolCallToolParser(GraniteToolCallParserToolAdapter):  # type: ignore[valid-type, misc]
+    # Structural-tag model whose grammar matches Granite 4.2's XML tool-call
+    # format; one of the keys in SUPPORTED_STRUCTURAL_TAG_MODELS. Only consulted
diff -- vllm/parser/granite_toolcall.py
@@ -0,0 +1,41 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_parsers/test_granite_toolcall_parser.py` added +131/-0
  - runtime: `vllm/tool_parsers/granite_toolcall_parser.py` added +11/-0; `vllm/parser/granite_toolcall.py` added +41/-0
- Risk and verification: The selected diff files include tests in `tests/tool_parsers/test_granite_toolcall_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65375 - [Rust Frontend] Drop incomplete tool-call markup at the end of output like Python

- Link: https://github.com/vllm-project/vllm/pull/65375
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/json/granite4.rs`; associated commits `db92777662b2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 25 files, +167/-114, 618 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/json/granite4.rs` modified +3/-4 (7 lines); hunks: -16,7 +16,7 @@ use crate::tool::utils::{; -178,7 +178,7 @@ impl ToolParser for Granite4ToolParser {.
- Code diff details:
  - `rust/src/parser/src/tool/json/granite4.rs` modified +3/-4 (7 lines); hunks: -16,7 +16,7 @@ use crate::tool::utils::{; -178,7 +178,7 @@ impl ToolParser for Granite4ToolParser {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -16,7 +16,7 @@ use crate::tool::utils::{
-use crate::tool::{Result, Tool, ToolCallDelta, ToolParser, ToolParserOutput};
+use crate::tool::{Result, Tool, ToolCallDelta, ToolParser, ToolParserError, ToolParserOutput};
@@ -178,7 +178,7 @@ impl ToolParser for Granite4ToolParser {
-                return Err(parsing_failed!("incomplete Granite4 tool call"));
+                return Err(ToolParserError::IncompleteToolCall { parser: "Granite4" });
@@ -534,8 +534,7 @@ mod tests {
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/json/granite4.rs` modified +3/-4
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #65412 - [Bugfix] Granite4Vision: strip padding tiles for list pixel_values

- Link: https://github.com/vllm-project/vllm/pull/65412
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite4_vision.py`, `vllm/model_executor/models/granite4_vision.py`; associated commits `92b1573ecdff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +87/-7, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite4_vision.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: _prompt, test_mixed_tile_counts_across_requests, touching `_prompt, test_mixed_tile_counts_across_requests`; `vllm/model_executor/models/granite4_vision.py` modified +8/-7 (15 lines); hunks: -660,7 +660,7 @@ def _pack_and_unpad_image_features(; -686,7 +686,8 @@ def _get_all_layer_features(; symbols: _pack_and_unpad_image_features, _get_all_layer_features, embed_multimodal, embed_input_ids, touching `_pack_and_unpad_image_features, _get_all_layer_features, embed_multimodal`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite4_vision.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: _prompt, test_mixed_tile_counts_across_requests
  - `vllm/model_executor/models/granite4_vision.py` modified +8/-7 (15 lines); hunks: -660,7 +660,7 @@ def _pack_and_unpad_image_features(; -686,7 +686,8 @@ def _get_all_layer_features(; symbols: _pack_and_unpad_image_features, _get_all_layer_features, embed_multimodal, embed_input_ids
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite4_vision.py
@@ -0,0 +1,79 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from PIL import Image
+from ...utils import check_logprobs_close
+MODEL = "ibm-granite/granite-vision-4.1-4b"
diff -- vllm/model_executor/models/granite4_vision.py
@@ -660,7 +660,7 @@ def _pack_and_unpad_image_features(
-        pixel_values: torch.Tensor,
+        pixel_values: torch.Tensor | list[torch.Tensor],
@@ -686,7 +686,8 @@ def _get_all_layer_features(
-        if pixel_values.dim() == 5:
+        # Strip per-image padding tiles for both batched and list layouts.
+        if isinstance(pixel_values, list) or pixel_values.dim() == 5:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite4_vision.py` added +79/-0
  - runtime: `vllm/model_executor/models/granite4_vision.py` modified +8/-7
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite4_vision.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66029 - [XPU] increase gpu_memory_utilization for test_granite4_vision.py

- Link: https://github.com/vllm-project/vllm/pull/66029
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_granite4_vision.py`; associated commits `9151e80b2323`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_granite4_vision.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7 @@ def test_mixed_tile_counts_across_requests(; symbols: test_mixed_tile_counts_across_requests, touching `test_mixed_tile_counts_across_requests`.
- Code diff details:
  - `tests/models/multimodal/generation/test_granite4_vision.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7 @@ def test_mixed_tile_counts_across_requests(; symbols: test_mixed_tile_counts_across_requests
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_granite4_vision.py
@@ -53,7 +53,7 @@ def test_mixed_tile_counts_across_requests(
-        gpu_memory_utilization=0.4,
+        gpu_memory_utilization=0.9,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_granite4_vision.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_granite4_vision.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- Link: https://github.com/vllm-project/vllm/pull/64528
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py`; associated commits `690364833e80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 286 files, +1345/-954, 5976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-1 (2 lines); hunks: -907,7 +907,7 @@ def get_generation_prompt(; symbols: get_generation_prompt, get_num_audio_tokens, touching `get_generation_prompt, get_num_audio_tokens`; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -390,7 +390,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-1 (2 lines); hunks: -907,7 +907,7 @@ def get_generation_prompt(; symbols: get_generation_prompt, get_num_audio_tokens
  - `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -390,7 +390,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -907,7 +907,7 @@ def get_generation_prompt(
-    # Adapted from https://github.com/huggingface/transformers/blob/v4.56.0/src/transformers/models/granite_speech/feature_extraction_granite_speech.py#L122 # noqa: E501
+    # Adapted from https://github.com/huggingface/transformers/blob/v4.56.0/src/transformers/models/granite_speech/feature_extraction_granite_speech.py#L122
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -390,7 +390,7 @@ def forward(
-        for i, layer in enumerate(self.layers):
+        for layer in self.layers:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-1; `vllm/model_executor/models/granitemoehybrid.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`, `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_granite.py`, `vllm/parser/granite.py`, `vllm/parser/granite_thinking.py`, `vllm/parser/granite_toolcall.py`; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/parser/granite_thinking.py` modified +9/-9 (18 lines); hunks: -3,13 +3,13; -43,15 +43,15 @@ def granite_thinking_config(thinking: bool = True) -> Parser...; symbols: granite_thinking_config, GraniteThinkingParser, __init__, touching `granite_thinking_config, GraniteThinkingParser, __init__`; `vllm/parser/granite.py` modified +6/-6 (12 lines); hunks: -7,12 +7,12; -38,8 +38,8; symbols: _granite_arg_converter, touching `_granite_arg_converter`; `vllm/parser/granite_toolcall.py` modified +5/-5 (10 lines); hunks: -11,12 +11,12; -33,7 +33,7; symbols: GraniteToolCallParser, extracts, touching `GraniteToolCallParser, extracts`; `tests/parser/engine/test_granite.py` modified +4/-4 (8 lines); hunks: -3,10 +3,10; -34,7 +34,7 @@ def parser(mock_tokenizer):; symbols: parser, _tokenize, touching `parser, _tokenize`.
- Code diff details:
  - `vllm/parser/granite_thinking.py` modified +9/-9 (18 lines); hunks: -3,13 +3,13; -43,15 +43,15 @@ def granite_thinking_config(thinking: bool = True) -> Parser...; symbols: granite_thinking_config, GraniteThinkingParser, __init__
  - `vllm/parser/granite.py` modified +6/-6 (12 lines); hunks: -7,12 +7,12; -38,8 +38,8; symbols: _granite_arg_converter
  - `vllm/parser/granite_toolcall.py` modified +5/-5 (10 lines); hunks: -11,12 +11,12; -33,7 +33,7; symbols: GraniteToolCallParser, extracts
  - `tests/parser/engine/test_granite.py` modified +4/-4 (8 lines); hunks: -3,10 +3,10; -34,7 +34,7 @@ def parser(mock_tokenizer):; symbols: parser, _tokenize
- Key code excerpts:

```diff
diff -- vllm/parser/granite_thinking.py
@@ -3,13 +3,13 @@
-(``<think>``/``</think>`` + ``<tool_call>`` XML).  This config reuses
-:class:`NemotronV3Parser` with two Granite-specific behaviors:
+(`<think>`/`</think>` + `<tool_call>` XML).  This config reuses
+`NemotronV3Parser` with two Granite-specific behaviors:
-   ``\\n</think>\\n``, so the first content character is always ``\\n``.
+   `\\n</think>\\n`, so the first content character is always `\\n`.
diff -- vllm/parser/granite.py
@@ -7,12 +7,12 @@
-``<|tool_call|>`` is a single special token; ``<tool_call>`` is plain text.
-The array may hold several calls, has no closing marker (the ``]`` ends it),
+`<|tool_call|>` is a single special token; `<tool_call>` is plain text.
+The array may hold several calls, has no closing marker (the `]` ends it),
-name-from-args path; ``_granite_arg_converter`` carves the ``arguments`` object
-out of each ``{"name":..,"arguments":{..}}`` element. Granite has no reasoning.
diff -- vllm/parser/granite_toolcall.py
@@ -11,12 +11,12 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/parser/granite_thinking.py` modified +9/-9; `vllm/parser/granite.py` modified +6/-6; `vllm/parser/granite_toolcall.py` modified +5/-5
  - tests: `tests/parser/engine/test_granite.py` modified +4/-4
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_granite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65818 - [Bugfix] Fix Granite 4.1 Vision deepstack handoff between pipeline stages

- Link: https://github.com/vllm-project/vllm/pull/65818
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `8729aad3a233`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +43/-2, 68 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite4_vision.py` modified +7/-2 (9 lines); hunks: -283,10 +283,12 @@ def forward(; -331,9 +333,12 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors, touching `forward, make_empty_intermediate_tensors`.
- Code diff details:
  - `vllm/model_executor/models/granite4_vision.py` modified +7/-2 (9 lines); hunks: -283,10 +283,12 @@ def forward(; -331,9 +333,12 @@ def make_empty_intermediate_tensors(; symbols: forward, make_empty_intermediate_tensors
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -283,10 +283,12 @@ def forward(
+            # Copy the features: on the first rank they are views of buffers the
+            # outer model zeroes right after this forward, before the PP send.
-                    k: v
+                    k: v.clone()
@@ -331,9 +333,12 @@ def make_empty_intermediate_tensors(
-        # Include deepstack buffers so non-first PP ranks receive them.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite4_vision.py` modified +7/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_granite.jinja`, `examples/tool_chat_template_granite_20b_fc.jinja`, `recipes/models/ibm-granite/granite-3.2-2b-instruct.yaml`, `rust/src/parser/benches/granite4.rs`, `rust/src/parser/src/tool/json/granite4.rs` and 31 files; associated commits `1bd28e713bb9`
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

### PR #66007 - [Bugfix][Model] Fix GraniteMoeHybrid pipeline-parallel startup

- Link: https://github.com/vllm-project/vllm/pull/66007
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `63ac0a4ee118`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +52/-18, 121 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +12/-16 (28 lines); hunks: -4,6 +4,7; -389,10 +390,7 @@ def forward(; symbols: forward, _load, _load_shard, _load_expert, touching `forward, _load, _load_shard`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +12/-16 (28 lines); hunks: -4,6 +4,7; -389,10 +390,7 @@ def forward(; symbols: forward, _load, _load_shard, _load_expert
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -4,6 +4,7 @@
+from itertools import islice
@@ -389,10 +390,7 @@ def forward(
-        num_attn = 0
-        for layer in self.layers:
-            if isinstance(layer, GraniteMoeHybridAttentionDecoderLayer):
-                num_attn += 1
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +12/-16
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66348 - [Bugfix] granite_20b_fc: render conversations that carry a system message

- Link: https://github.com/vllm-project/vllm/pull/66348
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_granite_20b_fc.jinja`; associated commits `def41bb0afe6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +94/-4, 114 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/tool_chat_template_granite_20b_fc.jinja` modified +4/-4 (8 lines); hunks: -108,7 +108,7 @@ If none of the functions are relevant or the given question...; -124,7 +124,7 @@ If none of the functions are relevant or the given question....
- Code diff details:
  - `examples/tool_chat_template_granite_20b_fc.jinja` modified +4/-4 (8 lines); hunks: -108,7 +108,7 @@ If none of the functions are relevant or the given question...; -124,7 +124,7 @@ If none of the functions are relevant or the given question...
- Key code excerpts:

```diff
diff -- examples/tool_chat_template_granite_20b_fc.jinja
@@ -108,7 +108,7 @@ If none of the functions are relevant or the given question lacks the parameters
-{% for message in messages %}
+{% for message in loop_messages %}
@@ -124,7 +124,7 @@ If none of the functions are relevant or the given question lacks the parameters
-    {% if loop.last and add_generation_prompt %}
-        {{- '\nASSISTANT: ' }}
-    {% endif %}
```

- Extracted files (not manually reviewed):
  - docs: `examples/tool_chat_template_granite_20b_fc.jinja` modified +4/-4
- Risk and verification: The matched documentation or recipe is in `examples/tool_chat_template_granite_20b_fc.jinja`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #67349 - [Model][PP] Build input embeddings, final norms and LM heads only on the pipeline stages that use them

- Link: https://github.com/vllm-project/vllm/pull/67349
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `a3309b31387d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +242/-115, 666 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +28/-13 (41 lines); hunks: -48,10 +48,12; -340,10 +342,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_layer, embed_input_ids, touching `__init__, get_layer, embed_input_ids`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +28/-13 (41 lines); hunks: -48,10 +48,12; -340,10 +342,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, get_layer, embed_input_ids
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -48,10 +48,12 @@
+    PPMissingLayer,
+    spec_decode_needs_target_embed,
@@ -340,10 +342,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.embed_tokens = VocabParallelEmbedding(
-            self.vocab_size,
-            config.hidden_size,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +28/-13
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66581 - [Model] Add Granite Docling

- Link: https://github.com/vllm-project/vllm/pull/66581
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `examples/generate/multimodal/granite_docling_density_router_online.py`; associated commits `8b014b2cbe30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +328/-34, 528 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/generate/multimodal/granite_docling_density_router_online.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: DensityRouter, __init__, __call__, convert_page, touching `DensityRouter, __init__, __call__`; `vllm/model_executor/models/transformers/mtp.py` modified +10/-2 (12 lines); hunks: -20,13 +20,13; -52,7 +52,15 @@ def _create_model(self) -> "PreTrainedModel":; symbols: _create_model, for, touching `_create_model, for`; `vllm/model_executor/models/registry.py` modified +4/-0 (4 lines); hunks: -840,6 +840,10; `vllm/config/speculative.py` modified +36/-22 (58 lines); hunks: -169,28 +169,6 @@ def _yarn_cache_positions(hf_config: PreTrainedConfig) -> i...; -472,6 +450,12 @@ class SpeculativeConfig:; symbols: _yarn_cache_positions, _get_minimax_m3_dspark_draft, _get_attention_head_dim, SpeculativeConfig, touching `_yarn_cache_positions, _get_minimax_m3_dspark_draft, _get_attention_head_dim`.
- Code diff details:
  - `examples/generate/multimodal/granite_docling_density_router_online.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: DensityRouter, __init__, __call__, convert_page
  - `vllm/model_executor/models/transformers/mtp.py` modified +10/-2 (12 lines); hunks: -20,13 +20,13; -52,7 +52,15 @@ def _create_model(self) -> "PreTrainedModel":; symbols: _create_model, for
  - `vllm/model_executor/models/registry.py` modified +4/-0 (4 lines); hunks: -840,6 +840,10
  - `vllm/config/speculative.py` modified +36/-22 (58 lines); hunks: -169,28 +169,6 @@ def _yarn_cache_positions(hf_config: PreTrainedConfig) -> i...; -472,6 +450,12 @@ class SpeculativeConfig:; symbols: _yarn_cache_positions, _get_minimax_m3_dspark_draft, _get_attention_head_dim, SpeculativeConfig
  - `vllm/transformers_utils/dynamic_module.py` modified +27/-0 (27 lines); hunks: -1,7 +1,9; -10,6 +12,11; symbols: try_get_class_from_dynamic_module, get_transformers_model_class, for
- Key code excerpts:

```diff
diff -- examples/generate/multimodal/granite_docling_density_router_online.py
@@ -0,0 +1,114 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Convert document pages with Granite Docling, choosing the connector route of
+each page with the checkpoint's density router.
+Launch the vLLM server with the following command:
+vllm serve ibm-granite/granite-for-docling-500m \
diff -- vllm/model_executor/models/transformers/mtp.py
@@ -20,13 +20,13 @@
-from transformers import AutoModelForCausalLM
+from vllm.transformers_utils.dynamic_module import get_transformers_model_class
@@ -52,7 +52,15 @@ def _create_model(self) -> "PreTrainedModel":
-        main_model = AutoModelForCausalLM.from_config(**self._from_config_kwargs)
+        # The draft's architectures name the vLLM draft class, so use the target's
+        target = self.vllm_config.model_config
diff -- vllm/model_executor/models/registry.py
@@ -840,6 +840,10 @@
```

- Extracted files (not manually reviewed):
  - docs: `examples/generate/multimodal/granite_docling_density_router_online.py` added +114/-0
  - runtime: `vllm/model_executor/models/transformers/mtp.py` modified +10/-2; `vllm/model_executor/models/registry.py` modified +4/-0; `vllm/config/speculative.py` modified +36/-22; `vllm/transformers_utils/dynamic_module.py` modified +27/-0; `vllm/v1/worker/gpu/spec_decode/dspark/config.py` modified +2/-5; `vllm/v1/worker/gpu/spec_decode/mtp/config.py` modified +0/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/transformers/mtp.py`, `vllm/model_executor/models/registry.py`, `vllm/config/speculative.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70858 - [CI] Add pre-commit dead code check using unref

- Link: https://github.com/vllm-project/vllm/pull/70858
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `0e7d89931640`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 194 files, +1870/-581, 4925 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite4_vision.py` modified +0/-4 (4 lines); hunks: -26,7 +26,6; -59,9 +58,6.
- Code diff details:
  - `vllm/model_executor/models/granite4_vision.py` modified +0/-4 (4 lines); hunks: -26,7 +26,6; -59,9 +58,6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -26,7 +26,6 @@
-from vllm.logger import init_logger
@@ -59,9 +58,6 @@
-logger = init_logger(__name__)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite4_vision.py` modified +0/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- Link: https://github.com/vllm-project/vllm/pull/72092
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite_speech.py`; associated commits `b0372ea0b95e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 130 files, +54/-799, 2348 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granite_speech.py` modified +1/-6 (7 lines); hunks: -128,12 +128,7 @@ def get_supported_mm_limits(self) -> Mapping[str, int | None]:; symbols: get_supported_mm_limits, get_max_audio_tokens, get_max_audio_len, touching `get_supported_mm_limits, get_max_audio_tokens, get_max_audio_len`.
- Code diff details:
  - `vllm/model_executor/models/granite_speech.py` modified +1/-6 (7 lines); hunks: -128,12 +128,7 @@ def get_supported_mm_limits(self) -> Mapping[str, int | None]:; symbols: get_supported_mm_limits, get_max_audio_tokens, get_max_audio_len
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granite_speech.py
@@ -128,12 +128,7 @@ def get_supported_mm_limits(self) -> Mapping[str, int | None]:
-    # encoded as features; we pick ~5000 as a number that is probably higher
-    # than we would expect to encounter. The sequence of length
-    # get_max_audio_len() produces get_max_audio_tokens().
-    def get_max_audio_tokens(self):
-        return 5001
+    # encoded as features; pick a length (~5000 tokens) higher than expected.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granite_speech.py` modified +1/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72173 - [Rust Frontend] Select parsers through a `ModelRegistry`

- Status/date: merged / 2026-12-07T11:10:20Z

The Rust frontend resolves the model's parser selection through a shared registry instead of duplicating model-to-parser decisions at the call sites. Check explicit overrides, default resolution and the exposed support of each API route. A family listed inside a registry test is not itself a new model implementation.

`use crate::registry::ModelRegistry;` · [Changed source: `rust/src/chat/src/backend/hf.rs`](https://github.com/vllm-project/vllm/blob/515a23cd7596df71dd6549451fc83a01e0dd39f3/rust/src/chat/src/backend/hf.rs) · [Full patch, 6,560 lines, 92 files, +1882/−1357](https://github.com/vllm-project/vllm/pull/72173/files)

### PR #71856 - [CI] Fix silently skipped Buildkite jobs and right-size mithril-h100-pool steps

- Status/date: merged / 2026-12-07T20:47:58Z

The Buildkite change restores jobs missed by path filters and moves selected evaluations to appropriately sized H100 workers. Model entries in the CI matrix are evaluation inputs, including explicit few-shot and length settings. Check the job-selection rules and actual job result before using this revision as accuracy evidence.

`num_fewshot: 5` · [Changed source: `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-rocm.yaml`](https://github.com/vllm-project/vllm/blob/ad1d7b40531aad1947864300a96edcfa13918985/.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-rocm.yaml) · [Full patch, 2,472 lines, 59 files, +1034/−176](https://github.com/vllm-project/vllm/pull/71856/files)

### PR #72824 - [Doc] Granite Docling V2: released checkpoint names and MTP example

- Link: https://github.com/vllm-project/vllm/pull/72824
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `examples/generate/multimodal/granite_docling_density_router_online.py`; associated commits `6926f5e08d0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +8/-7, 51 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/generate/multimodal/granite_docling_density_router_online.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7.
- Code diff details:
  - `examples/generate/multimodal/granite_docling_density_router_online.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7
- Key code excerpts:

```diff
diff -- examples/generate/multimodal/granite_docling_density_router_online.py
@@ -5,7 +5,7 @@
-vllm serve ibm-granite/granite-for-docling-500m \
+vllm serve ibm-granite/granite-docling-v2-500m \
```

- Extracted files (not manually reviewed):
  - docs: `examples/generate/multimodal/granite_docling_density_router_online.py` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `examples/generate/multimodal/granite_docling_density_router_online.py`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #52962 - [Mamba] Add INT8/FP8 Mamba2 SSM cache dtypes for FlashInfer ReplaySSM

- Link: https://github.com/vllm-project/vllm/pull/52962
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `07973b48b581`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +948/-98, 1767 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +2/-1 (3 lines); hunks: -625,7 +625,7 @@ def get_mamba_state_dtype_from_config(; -650,6 +650,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_dtype_from_config, get_mamba_state_shape_from_config, touching `get_mamba_state_dtype_from_config, get_mamba_state_shape_from_config`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +2/-1 (3 lines); hunks: -625,7 +625,7 @@ def get_mamba_state_dtype_from_config(; -650,6 +650,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_dtype_from_config, get_mamba_state_shape_from_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -625,7 +625,7 @@ def get_mamba_state_dtype_from_config(
-    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
+    ) -> tuple[tuple[int, ...], ...]:
@@ -650,6 +650,7 @@ def get_mamba_state_shape_from_config(
+            mamba_ssm_cache_dtype=vllm_config.cache_config.mamba_ssm_cache_dtype,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #73017 - [CI] Run the API server tests on both frontends from `tests/entrypoints/e2e`

- Link: https://github.com/vllm-project/vllm/pull/73017
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/entrypoints/e2e/tool_parsers/test_granite4_tool_parser.py`; associated commits `d7530769bbcf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 435 files, +5228/-4497, 11981 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/entrypoints/e2e/tool_parsers/test_granite4_tool_parser.py` renamed +0/-0 (0 lines); `.buildkite/test_areas/entrypoints.yaml` modified +176/-90 (266 lines); hunks: -33,13 +33,15 @@ steps:; -52,6 +54,46 @@ steps:; `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58 (142 lines); hunks: -18,16 +18,15 @@ steps:; -43,16 +42,16 @@ steps:; `.buildkite/test_areas/model_executor.yaml` modified +6/-6 (12 lines); hunks: -17,7 +17,7 @@ steps:; -29,7 +29,7 @@ steps:.
- Code diff details:
  - `tests/entrypoints/e2e/tool_parsers/test_granite4_tool_parser.py` renamed +0/-0 (0 lines)
  - `.buildkite/test_areas/entrypoints.yaml` modified +176/-90 (266 lines); hunks: -33,13 +33,15 @@ steps:; -52,6 +54,46 @@ steps:
  - `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58 (142 lines); hunks: -18,16 +18,15 @@ steps:; -43,16 +42,16 @@ steps:
  - `.buildkite/test_areas/model_executor.yaml` modified +6/-6 (12 lines); hunks: -17,7 +17,7 @@ steps:; -29,7 +29,7 @@ steps:
- Key code excerpts:

```diff
diff -- .buildkite/test_areas/entrypoints.yaml
@@ -33,13 +33,15 @@ steps:
-  - tests/entrypoints/unit_tests
-  - tests/entrypoints/launchers
-  - tests/entrypoints/common
+  - tests/entrypoints/unit_tests/misc
+  - tests/entrypoints/unit_tests/cli
+  - tests/entrypoints/unit_tests/launchers
diff -- .buildkite/intel_jobs/entrypoints_intel.yaml
@@ -18,16 +18,15 @@ steps:
-  - tests/entrypoints/unit_tests
-  - tests/entrypoints/launchers
-  - tests/entrypoints/common
-  - tests/entrypoints/rl/weight_transfer
+  - tests/entrypoints/unit_tests/misc
+  - tests/entrypoints/unit_tests/common
diff -- .buildkite/test_areas/model_executor.yaml
@@ -17,7 +17,7 @@ steps:
```

- Extracted files (not manually reviewed):
  - tests: `tests/entrypoints/e2e/tool_parsers/test_granite4_tool_parser.py` renamed +0/-0
  - runtime: `.buildkite/test_areas/entrypoints.yaml` modified +176/-90; `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58; `.buildkite/test_areas/model_executor.yaml` modified +6/-6
- Risk and verification: The selected diff files include tests in `tests/entrypoints/e2e/tool_parsers/test_granite4_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50303 - [Bugfix] Stop the Granite reasoning marker leaking into streamed reasoning

- Link: https://github.com/vllm-project/vllm/pull/50303
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_granite_reasoning_parser.py`, `vllm/reasoning/granite_reasoning_parser.py`; associated commits `3b7abdbcb331`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +89/-2, 140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/reasoning/test_granite_reasoning_parser.py` modified +79/-0 (79 lines); hunks: -40,6 +40,14; -82,6 +90,11; symbols: test_reasoning, test_streaming_matches_non_streaming_across_straddling_joiners, touching `test_reasoning, test_streaming_matches_non_streaming_across_straddling_joiners`; `vllm/reasoning/granite_reasoning_parser.py` modified +10/-2 (12 lines); hunks: -230,8 +230,16 @@ def _get_delta_message_with_no_response_bounds(; symbols: _get_delta_message_with_no_response_bounds, touching `_get_delta_message_with_no_response_bounds`.
- Code diff details:
  - `tests/reasoning/test_granite_reasoning_parser.py` modified +79/-0 (79 lines); hunks: -40,6 +40,14; -82,6 +90,11; symbols: test_reasoning, test_streaming_matches_non_streaming_across_straddling_joiners
  - `vllm/reasoning/granite_reasoning_parser.py` modified +10/-2 (12 lines); hunks: -230,8 +230,16 @@ def _get_delta_message_with_no_response_bounds(; symbols: _get_delta_message_with_no_response_bounds
- Key code excerpts:

```diff
diff -- tests/reasoning/test_granite_reasoning_parser.py
@@ -40,6 +40,14 @@
+PUNCTUATION_AFTER_START_SEQ = {
+    # BPE merges the marker's ":" with the punctuation that follows it into one
+    # token, so a single delta closes the start of reasoning sequence and opens
+    # the reasoning at the same time.
+    "output": f"{START_REASONING}(thinking){START_RESPONSE}(answer)",
+    "reasoning": "(thinking)",
diff -- vllm/reasoning/granite_reasoning_parser.py
@@ -230,8 +230,16 @@ def _get_delta_message_with_no_response_bounds(
-        # Consider previous / current text only within context of the reasoning
-        previous_text = reasoning[: -len(delta_text)]
+        # Consider previous / current text only within context of the reasoning.
+        # A delta can straddle the end of the start of reasoning sequence, e.g.
+        # ":(" closing "Here is my thought process:", so only its tail is
+        # reasoning; clamp to what reasoning actually holds instead of assuming
```

- Extracted files (not manually reviewed):
  - tests: `tests/reasoning/test_granite_reasoning_parser.py` modified +79/-0
  - runtime: `vllm/reasoning/granite_reasoning_parser.py` modified +10/-2
- Risk and verification: The selected diff files include tests in `tests/reasoning/test_granite_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71719 - [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters

- Link: https://github.com/vllm-project/vllm/pull/71719
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granitemoehybrid.py`; associated commits `6bd44f0c26e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +167/-203, 901 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/granitemoehybrid.py` modified +2/-5 (7 lines); hunks: -53,7 +53,6; -342,10 +341,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/granitemoehybrid.py` modified +2/-5 (7 lines); hunks: -53,7 +53,6; -342,10 +341,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/granitemoehybrid.py
@@ -53,7 +53,6 @@
-    spec_decode_needs_target_embed,
@@ -342,10 +341,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        if (
-            get_pp_group().is_first_rank
-            or (config.tie_word_embeddings and get_pp_group().is_last_rank)
-            or spec_decode_needs_target_embed(vllm_config)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/granitemoehybrid.py` modified +2/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #74859 - [MM] Support mm_device_do_normalize for Granite 4 Vision

- Link: https://github.com/vllm-project/vllm/pull/74859
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `c53584c5214f`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +10/-1, 53 patch lines available.

- `vllm/model_executor/models/granite4_vision.py` modified +7/-1 (8 lines); hunks: -26,6 +26,7; -438,6 +439,8 @@ class Granite4VisionForConditionalGeneration(; symbols: Granite4VisionForConditionalGeneration, attributes, __init__, _get_vision_hidden_states

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -26,6 +26,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -438,6 +439,8 @@ class Granite4VisionForConditionalGeneration(
+    supports_mm_device_do_normalize = True
@@ -483,6 +486,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+            self.input_norm = build_mm_input_norm(
+                vllm_config.model_config, layout="bchw"
```

### PR #74873 - [Rust Frontend] Carry `DecodedText` through the tool and unified parsers

- Link: https://github.com/vllm-project/vllm/pull/74873
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/json/granite4.rs`; associated commits `6fb37ae06061`
- Generated inventory (not a manual audit): GitHub files API, 59 files, +652/-418, 3194 patch lines available.

- `rust/src/parser/src/tool/json/granite4.rs` modified +18/-12 (30 lines); hunks: -79,7 +79,7 @@ enum Granite4Event {; -89,7 +89,7 @@ impl Granite4ToolParser {
- `rust/src/tokenizer/src/incremental/attribution.rs` modified +71/-9 (80 lines); hunks: -21,6 +21,16 @@ impl TokenAnchor {; -68,7 +78,10 @@ impl DecodedText {
- `rust/src/tokenizer/src/incremental/attribution/tests.rs` modified +37/-1 (38 lines); hunks: -286,6 +286,42 @@ fn decoded_text_drain_prefix_preserves_order_across_anchor_...; -312,7 +348,7 @@ fn decoded_text_drain_prefix_then_append_reconstructs_origin...
- `rust/src/parser/src/reasoning/delimited.rs` modified +2/-2 (4 lines); hunks: -283,7 +283,7 @@ impl DelimitedReasoningParser {; -322,7 +322,7 @@ impl DelimitedReasoningParser {
- `rust/src/parser/src/reasoning/minimax_m3.rs` modified +2/-2 (4 lines); hunks: -56,7 +56,7 @@ impl MiniMaxM3ReasoningParser {; -104,7 +104,7 @@ impl ReasoningParser for MiniMaxM3ReasoningParser {
- `rust/src/parser/src/reasoning/mod.rs` modified +2/-2 (4 lines); hunks: -95,7 +95,7 @@ impl ReasoningDelta {; -109,7 +109,7 @@ impl ReasoningDelta {
- `rust/src/tokenizer/src/incremental/tests.rs` modified +1/-1 (2 lines); hunks: -169,7 +169,7 @@ fn flush_without_push_token_does_not_leak_prompt() {

```diff
diff -- rust/src/parser/src/tool/json/granite4.rs
@@ -79,7 +79,7 @@ enum Granite4Event {
-    buffer: String,
+    buffer: DecodedText,
@@ -89,7 +89,7 @@ impl Granite4ToolParser {
-            buffer: String::new(),
+            buffer: DecodedText::default(),
@@ -99,7 +99,7 @@ impl Granite4ToolParser {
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

### PR #70083 - [Security] Clear DeepStack scratch before preparing each batch

- Link: https://github.com/vllm-project/vllm/pull/70083
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `3af0e73ca639`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +266/-89, 651 patch lines available.

- `vllm/model_executor/models/granite4_vision.py` modified +14/-22 (36 lines); hunks: -56,6 +56,7; -280,8 +281,7 @@ def forward(; symbols: forward, embed_input_ids

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -56,6 +56,7 @@
+from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset
@@ -280,8 +281,7 @@ def forward(
-            # Copy the features: on the first rank they are views of buffers the
-            # outer model zeroes right after this forward, before the PP send.
+            # The first rank reuses these buffers for the next batch.
@@ -808,8 +808,14 @@ def embed_input_ids(
```

### PR #74973 - [MM][CG] Support ViT encoder CUDA Graph for Granite 4 Vision

- Link: https://github.com/vllm-project/vllm/pull/74973
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/granite4_vision.py`; associated commits `1d8d99ef0641`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +548/-68, 741 patch lines available.

- `vllm/model_executor/models/granite4_vision.py` modified +340/-68 (408 lines); hunks: -9,9 +9,11; -33,6 +35,7; symbols: _get_mm_fields_config, Granite4VisionForConditionalGeneration, _get_vision_hidden_states, _downsampled_grid_side

```diff
diff -- vllm/model_executor/models/granite4_vision.py
@@ -9,9 +9,11 @@
-from collections.abc import Iterable, Mapping
+from collections.abc import Hashable, Iterable, Mapping
+from functools import cached_property
+from typing import Any
@@ -33,6 +35,7 @@
+    SupportsEncoderCudaGraph,
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
