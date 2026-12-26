# vLLM LiquidAI LFM2/LFM3 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/LiquidAI/LFM2.5-1.2B-Base.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-230M.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-350M.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-8B-A1B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-VL-1.6B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/LiquidAI/LFM2.5-VL-450M.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `tests/model_executor/test_lfm3.py` | [#65826](https://github.com/vllm-project/vllm/pull/65826), [#72798](https://github.com/vllm-project/vllm/pull/72798), [#73930](https://github.com/vllm-project/vllm/pull/73930) |
| `tests/models/multimodal/generation_ppl_test/test_lfm2_vl.py` | [#73662](https://github.com/vllm-project/vllm/pull/73662) |
| `tests/models/multimodal/processing/test_lfm2_vl.py` | [#68055](https://github.com/vllm-project/vllm/pull/68055) |
| `tests/models/multimodal/processing/test_lfm3_audio.py` | [#65828](https://github.com/vllm-project/vllm/pull/65828) |
| `tests/models/multimodal/processing/test_lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829) |
| `tests/tool_parsers/test_lfm2_tool_parser.py` | [#39243](https://github.com/vllm-project/vllm/pull/39243), [#48171](https://github.com/vllm-project/vllm/pull/48171), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#57212](https://github.com/vllm-project/vllm/pull/57212), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#64528](https://github.com/vllm-project/vllm/pull/64528), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/model_executor/models/lfm2.py` | [#16229](https://github.com/vllm-project/vllm/pull/16229), [#19497](https://github.com/vllm-project/vllm/pull/19497), [#22845](https://github.com/vllm-project/vllm/pull/22845), [#25345](https://github.com/vllm-project/vllm/pull/25345), [#25400](https://github.com/vllm-project/vllm/pull/25400), [#26247](https://github.com/vllm-project/vllm/pull/26247), [#26344](https://github.com/vllm-project/vllm/pull/26344), [#26633](https://github.com/vllm-project/vllm/pull/26633), [#27583](https://github.com/vllm-project/vllm/pull/27583), [#28382](https://github.com/vllm-project/vllm/pull/28382), [#28542](https://github.com/vllm-project/vllm/pull/28542), [#29063](https://github.com/vllm-project/vllm/pull/29063), ... (28 total) |
| `vllm/model_executor/models/lfm2_moe.py` | [#25311](https://github.com/vllm-project/vllm/pull/25311), [#26344](https://github.com/vllm-project/vllm/pull/26344), [#26425](https://github.com/vllm-project/vllm/pull/26425), [#26633](https://github.com/vllm-project/vllm/pull/26633), [#27583](https://github.com/vllm-project/vllm/pull/27583), [#28382](https://github.com/vllm-project/vllm/pull/28382), [#28542](https://github.com/vllm-project/vllm/pull/28542), [#29063](https://github.com/vllm-project/vllm/pull/29063), [#29342](https://github.com/vllm-project/vllm/pull/29342), [#29611](https://github.com/vllm-project/vllm/pull/29611), [#30389](https://github.com/vllm-project/vllm/pull/30389), [#30877](https://github.com/vllm-project/vllm/pull/30877), ... (33 total) |
| `vllm/model_executor/models/lfm2_siglip2.py` | [#31972](https://github.com/vllm-project/vllm/pull/31972), [#32064](https://github.com/vllm-project/vllm/pull/32064), [#32815](https://github.com/vllm-project/vllm/pull/32815), [#33370](https://github.com/vllm-project/vllm/pull/33370), [#36281](https://github.com/vllm-project/vllm/pull/36281), [#37345](https://github.com/vllm-project/vllm/pull/37345), [#42280](https://github.com/vllm-project/vllm/pull/42280), [#47058](https://github.com/vllm-project/vllm/pull/47058), [#51498](https://github.com/vllm-project/vllm/pull/51498), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#53106](https://github.com/vllm-project/vllm/pull/53106), [#57212](https://github.com/vllm-project/vllm/pull/57212), ... (16 total) |
| `vllm/model_executor/models/lfm2_vl.py` | [#31758](https://github.com/vllm-project/vllm/pull/31758), [#31972](https://github.com/vllm-project/vllm/pull/31972), [#32327](https://github.com/vllm-project/vllm/pull/32327), [#32650](https://github.com/vllm-project/vllm/pull/32650), [#32815](https://github.com/vllm-project/vllm/pull/32815), [#33063](https://github.com/vllm-project/vllm/pull/33063), [#33260](https://github.com/vllm-project/vllm/pull/33260), [#33310](https://github.com/vllm-project/vllm/pull/33310), [#33376](https://github.com/vllm-project/vllm/pull/33376), [#33408](https://github.com/vllm-project/vllm/pull/33408), [#34330](https://github.com/vllm-project/vllm/pull/34330), [#34334](https://github.com/vllm-project/vllm/pull/34334), ... (35 total) |
| `vllm/model_executor/models/lfm3.py` | [#65826](https://github.com/vllm-project/vllm/pull/65826), [#66323](https://github.com/vllm-project/vllm/pull/66323), [#72798](https://github.com/vllm-project/vllm/pull/72798) |
| `vllm/model_executor/models/lfm3_audio.py` | [#65828](https://github.com/vllm-project/vllm/pull/65828), [#67295](https://github.com/vllm-project/vllm/pull/67295) |
| `vllm/model_executor/models/lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829), [#68099](https://github.com/vllm-project/vllm/pull/68099), [#68200](https://github.com/vllm-project/vllm/pull/68200), [#70521](https://github.com/vllm-project/vllm/pull/70521) |
| `vllm/model_executor/models/lfm3_vl.py` | [#65827](https://github.com/vllm-project/vllm/pull/65827), [#67976](https://github.com/vllm-project/vllm/pull/67976), [#70521](https://github.com/vllm-project/vllm/pull/70521), [#71637](https://github.com/vllm-project/vllm/pull/71637), [#71736](https://github.com/vllm-project/vllm/pull/71736) |
| `vllm/tool_parsers/lfm2_tool_parser.py` | [#30960](https://github.com/vllm-project/vllm/pull/30960), [#39243](https://github.com/vllm-project/vllm/pull/39243), [#48171](https://github.com/vllm-project/vllm/pull/48171), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#57212](https://github.com/vllm-project/vllm/pull/57212), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/transformers_utils/configs/lfm3.py` | [#65826](https://github.com/vllm-project/vllm/pull/65826) |
| `vllm/transformers_utils/configs/lfm3_audio.py` | [#65828](https://github.com/vllm-project/vllm/pull/65828) |
| `vllm/transformers_utils/configs/lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829) |
| `vllm/transformers_utils/configs/lfm3_vl.py` | [#65827](https://github.com/vllm-project/vllm/pull/65827) |
| `vllm/transformers_utils/processors/lfm3_audio.py` | [#65828](https://github.com/vllm-project/vllm/pull/65828) |
| `vllm/transformers_utils/processors/lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829) |
| `vllm/transformers_utils/processors/lfm3_vl.py` | [#65827](https://github.com/vllm-project/vllm/pull/65827), [#70521](https://github.com/vllm-project/vllm/pull/70521) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 105
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 106
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2025-08-21 | [#22845](https://github.com/vllm-project/vllm/pull/22845) | merged | [Model] Add LFM2 architecture | `vllm/model_executor/models/lfm2.py` |
| 2025-08-29 | [#19497](https://github.com/vllm-project/vllm/pull/19497) | merged | [Models] Improve iteration over layers | `vllm/model_executor/models/lfm2.py` |
| 2025-09-21 | [#25345](https://github.com/vllm-project/vllm/pull/25345) | merged | [V0 Deprecation] Remove V0 sampling metadata | `vllm/model_executor/models/lfm2.py` |
| 2025-09-23 | [#25400](https://github.com/vllm-project/vllm/pull/25400) | merged | [V1] Remove V0 code paths for Hybrid models | `vllm/model_executor/models/lfm2.py` |
| 2025-09-27 | [#16229](https://github.com/vllm-project/vllm/pull/16229) | merged | [Bugfix] Merge MM embeddings by index instead of token IDs | `vllm/model_executor/models/lfm2.py` |
| 2025-10-05 | [#26247](https://github.com/vllm-project/vllm/pull/26247) | merged | Convert formatting to use `ruff` instead of `yapf` + `isort` | `vllm/model_executor/models/lfm2.py` |
| 2025-10-07 | [#26344](https://github.com/vllm-project/vllm/pull/26344) | merged | [Model] Lfm2Moe | `vllm/model_executor/models/lfm2_moe.py`, `vllm/transformers_utils/configs/lfm2_moe.py`, `vllm/model_executor/models/lfm2.py` |
| 2025-10-08 | [#26425](https://github.com/vllm-project/vllm/pull/26425) | merged | [Models] Improve iteration over layers | `vllm/model_executor/models/lfm2_moe.py` |
| 2025-10-12 | [#26633](https://github.com/vllm-project/vllm/pull/26633) | merged | Update `Optional[x]` -> `x \| None` and `Union[x, y]` to `x \| y` | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/transformers_utils/configs/lfm2_moe.py` |
| 2025-11-05 | [#25311](https://github.com/vllm-project/vllm/pull/25311) | merged | [BugFix] Support EP/DP + EPLB with MTP | `vllm/model_executor/models/lfm2_moe.py` |
| 2025-11-11 | [#28382](https://github.com/vllm-project/vllm/pull/28382) | merged | [LoRA][1/N]Remove LoRA extra vocab | `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2.py` |
| 2025-11-13 | [#27583](https://github.com/vllm-project/vllm/pull/27583) | merged | Rename clashing method names for vLLM model protocol | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2025-11-19 | [#28542](https://github.com/vllm-project/vllm/pull/28542) | merged | Update `rope_scaling` to `rope_parameters` in preparation for Transformers v5 | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/transformers_utils/configs/lfm2_moe.py` |
| 2025-11-26 | [#29342](https://github.com/vllm-project/vllm/pull/29342) | merged | [Attention] Remove imports from `vllm/attention/__init__.py` | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2025-11-29 | [#29611](https://github.com/vllm-project/vllm/pull/29611) | merged | [LoRA] Cleanup LoRA unused code | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2025-12-11 | [#30389](https://github.com/vllm-project/vllm/pull/30389) | merged | Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim` | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-01-07 | [#31104](https://github.com/vllm-project/vllm/pull/31104) | merged | [BugFix] LoRA: Support loading base_layer of experts | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-01-08 | [#31758](https://github.com/vllm-project/vllm/pull/31758) | merged | [Model] Add LFM2-VL model support | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-14 | [#32327](https://github.com/vllm-project/vllm/pull/32327) | merged | [1/N] Reorganize multimodal processing code | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-17 | [#29063](https://github.com/vllm-project/vllm/pull/29063) | merged | [Models] Lfm2Moe: minor name changes for resolving lora conflicts | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-01-20 | [#32650](https://github.com/vllm-project/vllm/pull/32650) | merged | [3/N] Initialize MM components in context managers (I-L) | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-23 | [#32815](https://github.com/vllm-project/vllm/pull/32815) | merged | [Feature]: Remove DtoH Copy for lfm2_vl On Default Stream | `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-23 | [#30877](https://github.com/vllm-project/vllm/pull/30877) | merged | [V1][Hybrid] Mamba Prefix Caching with align mode | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-01-24 | [#31972](https://github.com/vllm-project/vllm/pull/31972) | merged | [Models]: Make Multimodal config implicit in ViT implementation | `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-01-29 | [#33260](https://github.com/vllm-project/vllm/pull/33260) | merged | [Refactor] Define MM data parser in processing info instead of processor itself | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-29 | [#33310](https://github.com/vllm-project/vllm/pull/33310) | merged | [Chore] Remove `use_data_parallel` kwargs from ViT implementation | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-30 | [#33376](https://github.com/vllm-project/vllm/pull/33376) | merged | fix: allow LFM2 MoE prefix caching (align) | `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_vl.py` |
| 2026-01-31 | [#33408](https://github.com/vllm-project/vllm/pull/33408) | merged | [Refactor] Move MM data parsing outside processor | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-02-01 | [#33370](https://github.com/vllm-project/vllm/pull/33370) | merged | [Models]: lfm2_siglip2 return intermediate encoder layers | `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-02-11 | [#34330](https://github.com/vllm-project/vllm/pull/34330) | merged | [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder` | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-02-11 | [#34334](https://github.com/vllm-project/vllm/pull/34334) | merged | [Bugfix] Fix more multimodal tests for transformers V5 | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-02-13 | [#34358](https://github.com/vllm-project/vllm/pull/34358) | merged | [Bugfix] Standardize getting number of image patches/tokens | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-02-14 | [#34510](https://github.com/vllm-project/vllm/pull/34510) | merged | [Renderer] Move InputPreprocessor into Renderer (1/2) | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-02-20 | [#34921](https://github.com/vllm-project/vllm/pull/34921) | merged | [Models] LFM2: Support LoRA | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-02-23 | [#35025](https://github.com/vllm-project/vllm/pull/35025) | merged | [Refactor] Simplify dummy data generation | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-03-09 | [#36281](https://github.com/vllm-project/vllm/pull/36281) | merged | [BE] Rename `should_torch_compile_mm_vit` to `should_torch_compile_mm_encoder` | `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-03-11 | [#36707](https://github.com/vllm-project/vllm/pull/36707) | merged | fix: align lfm2 thumbnail token counting with HF | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-03-19 | [#37560](https://github.com/vllm-project/vllm/pull/37560) | merged | [Misc] Cleanup more configs and processors | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-03-19 | [#37345](https://github.com/vllm-project/vllm/pull/37345) | merged | [torch.compile][BE][Multimodal] Remove requirement to set_model_tag to avoid cache conflict | `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-03-25 | [#38090](https://github.com/vllm-project/vllm/pull/38090) | merged | Fix Plamo 2/3 & LFM2 for Transformers v5 | `vllm/model_executor/models/lfm2.py` |
| 2026-03-25 | [#35182](https://github.com/vllm-project/vllm/pull/35182) | merged | [Misc] Reorganize inputs | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-04-20 | [#35949](https://github.com/vllm-project/vllm/pull/35949) | merged | [MoE Refactor] Move the shared/fused expert output sum into MoERunnerBase | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-04-23 | [#40671](https://github.com/vllm-project/vllm/pull/40671) | merged | [MoE Refactor] Rename FusedMoE.make_expert_params_mapping to fused_moe_make_expert_params_mapping | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-05-08 | [#39243](https://github.com/vllm-project/vllm/pull/39243) | merged | add: LFM2/2.5 Tool Parser | `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/tool_parsers/lfm2_tool_parser.py` |
| 2026-05-11 | [#42280](https://github.com/vllm-project/vllm/pull/42280) | merged | [Model] Fix missing `maybe_prefix` | `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-06-10 | [#45047](https://github.com/vllm-project/vllm/pull/45047) | merged | [Bugfix] Fix Llama4 weight loading | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-06-12 | [#44930](https://github.com/vllm-project/vllm/pull/44930) | merged | [Model] Add encoder CUDA graph support to Lfm2VL | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-06-16 | [#43586](https://github.com/vllm-project/vllm/pull/43586) | merged | [MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-06-26 | [#46820](https://github.com/vllm-project/vllm/pull/46820) | merged | Fix Transformers backend FP8 MoE and remove some boilerplate | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-06-30 | [#47058](https://github.com/vllm-project/vllm/pull/47058) | merged | Remove more unnecessary `load_weights` methods | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-07-18 | [#48496](https://github.com/vllm-project/vllm/pull/48496) | merged | Remove even more unnecessary `load_weights` methods | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-07-21 | [#48917](https://github.com/vllm-project/vllm/pull/48917) | merged | [Bugfix] Propagate quant_config to LFM2 ShortConv projections | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-07-29 | [#49750](https://github.com/vllm-project/vllm/pull/49750) | merged | [Perf] RMSNorm uncontiguous support, 1.2~3.1x kernel performance improvement | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-07-31 | [#44941](https://github.com/vllm-project/vllm/pull/44941) | merged | [MoE Refactor] Rename FusedMoE to FusedMoEFactory | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-08-08 | [#51495](https://github.com/vllm-project/vllm/pull/51495) | merged | [Bugfix] Fix LFM2 ShortConv prefix breaking quant ignore list | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-08-10 | [#48171](https://github.com/vllm-project/vllm/pull/48171) | merged | [Bugfix] Fix lfm2 tool parser dropping calls with brackets or newline… | `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/tool_parsers/lfm2_tool_parser.py` |
| 2026-08-11 | [#51838](https://github.com/vllm-project/vllm/pull/51838) | merged | [Refactor] Delete dead code in models | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-08-20 | [#51665](https://github.com/vllm-project/vllm/pull/51665) | merged | Fix weight tying | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-08-20 | [#51498](https://github.com/vllm-project/vllm/pull/51498) | merged | [Model] Add tower and connector LoRA support for LFM2-VL | `vllm/model_executor/models/lfm2_vl.py`, `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-08-20 | [#53106](https://github.com/vllm-project/vllm/pull/53106) | merged | Reduce `AutoWeightsLoader` kwargs | `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-08-21 | [#53093](https://github.com/vllm-project/vllm/pull/53093) | merged | [MM] Remove text components from ProcessorInputs | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-08-22 | [#53275](https://github.com/vllm-project/vllm/pull/53275) | merged | [MM] Simplify _apply_hf_processor_main | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-08-23 | [#53372](https://github.com/vllm-project/vllm/pull/53372) | merged | [MM] Simplify prompt updates: replace `PromptSeq` with `list[int]` | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-08-25 | [#53519](https://github.com/vllm-project/vllm/pull/53519) | merged | [Bugfix][LoRA] Restore tower and connector LoRA support for LFM2-VL | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-08-31 | [#54492](https://github.com/vllm-project/vllm/pull/54492) | merged | [Frontend] Move engine/protocol.py out openai folder | `vllm/tool_parsers/lfm2_tool_parser.py`, `tests/tool_parsers/test_lfm2_tool_parser.py` |
| 2026-09-04 | [#54177](https://github.com/vllm-project/vllm/pull/54177) | merged | [Mypy] Fix mypy typing for L models | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-09-10 | [#42785](https://github.com/vllm-project/vllm/pull/42785) | merged | [MM][CG] Enable encoder CUDA Graph for MiniCPM-V | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-09-14 | [#55071](https://github.com/vllm-project/vllm/pull/55071) | merged | [LoRA][Refactor] Unify multimodal LoRA token count hooks | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/lfm2_siglip2.py`, `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/model_executor/models/lfm2_vl.py` |
| 2026-09-16 | [#53610](https://github.com/vllm-project/vllm/pull/53610) | merged | [MM] Further cleanup _apply_hf_processor_main | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-09-16 | [#57212](https://github.com/vllm-project/vllm/pull/57212) | merged | [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings | `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/tool_parsers/lfm2_tool_parser.py` |
| 2026-09-18 | [#57576](https://github.com/vllm-project/vllm/pull/57576) | merged | [Multimodal] Type dummy options per modality | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-09-23 | [#58234](https://github.com/vllm-project/vllm/pull/58234) | merged | [MoE] Use GateLinear for all MoE models | `vllm/model_executor/models/lfm2_moe.py` |
| 2026-09-24 | [#58550](https://github.com/vllm-project/vllm/pull/58550) | merged | [Chore] Use Transformers v5 names and drop redundant processor `use_fast` | `vllm/model_executor/models/lfm2_vl.py`, `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-10-01 | [#58997](https://github.com/vllm-project/vllm/pull/58997) | merged | [Core] Remove deprecated mamba_cache_mode "all" | `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-10-09 | [#60623](https://github.com/vllm-project/vllm/pull/60623) | merged | [Chore] Remove vendored code made redundant by Transformers 5.16.1 | `vllm/transformers_utils/configs/lfm2_moe.py`, `vllm/model_executor/models/lfm2_moe.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/LiquidAI/LFM2.5-8B-A1B.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml`, `recipes/models/LiquidAI/LFM2.5-230M.yaml` |
| 2026-10-22 | [#62622](https://github.com/vllm-project/vllm/pull/62622) | merged | [Model][ROCm] Add Muse Spark Open support on ROCm | `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/models/muse_spark/amd/model.py`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` |
| 2026-10-26 | [#62201](https://github.com/vllm-project/vllm/pull/62201) | merged | [Model] Add native support for Lfm2BidirectionalModel | `vllm/model_executor/models/lfm2.py` |
| 2026-11-06 | [#65826](https://github.com/vllm-project/vllm/pull/65826) | merged | [Model] Add LFM3-Text | `vllm/model_executor/models/lfm3.py`, `vllm/transformers_utils/configs/lfm3.py`, `tests/model_executor/test_lfm3.py` |
| 2026-11-06 | [#65827](https://github.com/vllm-project/vllm/pull/65827) | merged | [Model] Add LFM3-VL | `vllm/model_executor/models/lfm3_vl.py`, `vllm/transformers_utils/configs/lfm3_vl.py`, `vllm/transformers_utils/processors/lfm3_vl.py` |
| 2026-11-06 | [#65828](https://github.com/vllm-project/vllm/pull/65828) | merged | [Model] Add LFM3-Audio | `vllm/model_executor/models/lfm3_audio.py`, `vllm/transformers_utils/processors/lfm3_audio.py`, `tests/models/multimodal/processing/test_lfm3_audio.py` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/model_executor/layers/quantization/utils/config_utils.py`, `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/tool_parsers/lfm2_tool_parser.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-12 | [#67071](https://github.com/vllm-project/vllm/pull/67071) | merged | [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases | `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml` |
| 2026-11-13 | [#67295](https://github.com/vllm-project/vllm/pull/67295) | merged | [Misc] Fix override and context manager type annotations | `vllm/model_executor/models/lfm3_audio.py` |
| 2026-11-14 | [#65453](https://github.com/vllm-project/vllm/pull/65453) | merged | [Bugfix][Multimodal] Repeat-last default padding for `cu_seqlens` in multimodal CG | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-11-16 | [#66323](https://github.com/vllm-project/vllm/pull/66323) | merged | [Model] Add EAGLE-3 / DSpark support (aux hidden states) for Lfm3ForCausalLM | `vllm/model_executor/models/lfm3.py` |
| 2026-11-16 | [#65829](https://github.com/vllm-project/vllm/pull/65829) | merged | [Model] Add LFM3-Omni | `vllm/model_executor/models/lfm3_omni.py`, `tests/models/multimodal/processing/test_lfm3_omni.py`, `vllm/transformers_utils/processors/lfm3_omni.py` |
| 2026-11-17 | [#68099](https://github.com/vllm-project/vllm/pull/68099) | merged | [Bugfix][Multimodal] Skip the Omni audio-in-video host read without audio and video | `vllm/model_executor/models/lfm3_omni.py` |
| 2026-11-19 | [#68200](https://github.com/vllm-project/vllm/pull/68200) | merged | [Multimodal] Pass placement with Omni embeddings to drop the audio-in-video host read | `vllm/model_executor/models/lfm3_omni.py` |
| 2026-11-19 | [#68055](https://github.com/vllm-project/vllm/pull/68055) | merged | [Bugfix][Multimodal] LFM2-VL: honor do_image_splitting and use_thumbnail | `tests/models/multimodal/processing/test_lfm2_vl.py`, `vllm/model_executor/models/lfm2_vl.py` |
| 2026-11-19 | [#67976](https://github.com/vllm-project/vllm/pull/67976) | merged | [MM][CG] Add encoder CUDA graph support for LFM3-VL | `vllm/model_executor/models/lfm3_vl.py` |
| 2026-11-30 | [#70521](https://github.com/vllm-project/vllm/pull/70521) | merged | [Bugfix] Qwen3-VL video: replace the placeholder transformers replaces (huggingface/transformers#51229) | `vllm/model_executor/models/lfm3_vl.py`, `vllm/transformers_utils/processors/lfm3_vl.py`, `vllm/model_executor/models/lfm3_omni.py` |
| 2026-12-04 | [#71736](https://github.com/vllm-project/vllm/pull/71736) | merged | [LoRA] Support language-backbone LoRA for LFM3-VL | `vllm/model_executor/models/lfm3_vl.py` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/model_executor/models/lfm2_vl.py` |
| 2026-12-07 | [#69223](https://github.com/vllm-project/vllm/pull/69223) | merged | [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision | `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-12-07 | [#30960](https://github.com/vllm-project/vllm/pull/30960) | merged | Migrate from `mypy` to `ty` | `vllm/tool_parsers/lfm2_tool_parser.py` |
| 2026-12-11 | [#71637](https://github.com/vllm-project/vllm/pull/71637) | merged | [MM] Support mm_device_do_normalize for the rest of the Qwen-VL family | `vllm/model_executor/models/lfm3_vl.py` |
| 2026-12-11 | [#72798](https://github.com/vllm-project/vllm/pull/72798) | merged | [Model] Enable manual activation quantization fusion for LFM3 | `tests/model_executor/test_lfm3.py`, `vllm/model_executor/models/lfm3.py` |
| 2026-12-14 | [#73930](https://github.com/vllm-project/vllm/pull/73930) | merged | [Bugfix] Apply the RoPE scaling factor in proportional RoPE | `tests/model_executor/test_lfm3.py`, `vllm/model_executor/layers/rotary_embedding/gemma4_rope.py`, `vllm/model_executor/layers/rotary_embedding/__init__.py` |
| 2026-12-17 | [#73662](https://github.com/vllm-project/vllm/pull/73662) | merged | [MM] Support mm_device_do_normalize for the SigLIP2 NaFlex family | `tests/models/multimodal/generation_ppl_test/test_lfm2_vl.py`, `vllm/model_executor/models/lfm2_vl.py`, `vllm/model_executor/models/lfm2_siglip2.py` |
| 2026-12-21 | [#74909](https://github.com/vllm-project/vllm/pull/74909) | merged | [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder | `vllm/model_executor/models/lfm2_siglip2.py` |

## 逐 PR diff 审计卡

### PR #22845 - [Model] Add LFM2 architecture

- 链接: https://github.com/vllm-project/vllm/pull/22845
- 状态/时间: merged / 2025-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `2e2000f352d8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+960/-8，可读 patch 1106 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` added +557/-0 (557 lines); hunks: -0,0 +1,557; symbols: Lfm2MLP, __init__, forward, Lfm2Attention，涉及 `Lfm2MLP, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` added +557/-0 (557 lines); hunks: -0,0 +1,557; symbols: Lfm2MLP, __init__, forward, Lfm2Attention
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -0,0 +1,557 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Iterable
+from typing import Any, Optional
+import torch
+import torch.nn as nn
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` added +557/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19497 - [Models] Improve iteration over layers

- 链接: https://github.com/vllm-project/vllm/pull/19497
- 状态/时间: merged / 2025-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `de533ab2a141`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 65 个文件，+129/-83，可读 patch 1109 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +3/-2 (5 lines); hunks: -1,6 +1,7; -374,7 +375,7 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +3/-2 (5 lines); hunks: -1,6 +1,7; -374,7 +375,7 @@ def forward(; symbols: forward, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -1,6 +1,7 @@
+from itertools import islice
@@ -374,7 +375,7 @@ def forward(
-        for layer in self.layers[self.start_layer:self.end_layer]:
+        for layer in islice(self.layers, self.start_layer, self.end_layer):
@@ -554,4 +555,4 @@ def load_weights(self, weights: Iterable[tuple[str,
-        return loader.load_weights(weights)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25345 - [V0 Deprecation] Remove V0 sampling metadata

- 链接: https://github.com/vllm-project/vllm/pull/25345
- 状态/时间: merged / 2025-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `1c3ffdbeccaf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 141 个文件，+172/-583，可读 patch 2888 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +2/-5 (7 lines); hunks: -27,7 +27,6; -542,10 +541,8 @@ def forward(; symbols: forward, compute_logits, load_weights，涉及 `forward, compute_logits, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +2/-5 (7 lines); hunks: -27,7 +27,6; -542,10 +541,8 @@ def forward(; symbols: forward, compute_logits, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -27,7 +27,6 @@
-from vllm.model_executor.sampling_metadata import SamplingMetadata
@@ -542,10 +541,8 @@ def forward(
-    def compute_logits(self, hidden_states: torch.Tensor,
-                       sampling_metadata: SamplingMetadata) -> torch.Tensor:
-        logits = self.logits_processor(self.lm_head, hidden_states,
-                                       sampling_metadata)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +2/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25400 - [V1] Remove V0 code paths for Hybrid models

- 链接: https://github.com/vllm-project/vllm/pull/25400
- 状态/时间: merged / 2025-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `a903669e10cc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+359/-2303，可读 patch 4380 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +0/-7 (7 lines); hunks: -8,7 +8,6; -297,7 +296,6 @@ def forward(; symbols: forward, get_mamba_state_dtype_from_config, get_mamba_state_shape_from_config, __init__，涉及 `forward, get_mamba_state_dtype_from_config, get_mamba_state_shape_from_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +0/-7 (7 lines); hunks: -8,7 +8,6; -297,7 +296,6 @@ def forward(; symbols: forward, get_mamba_state_dtype_from_config, get_mamba_state_shape_from_config, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -8,7 +8,6 @@
-from vllm import envs
@@ -297,7 +296,6 @@ def forward(
-            conv_metadata=None,
@@ -459,13 +457,11 @@ def get_mamba_state_dtype_from_config(
-        use_v1: bool = True,
-            use_v1: Get shapes for V1 (or V0)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +0/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16229 - [Bugfix] Merge MM embeddings by index instead of token IDs

- 链接: https://github.com/vllm-project/vllm/pull/16229
- 状态/时间: merged / 2025-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `27d7638b9476`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 80 个文件，+965/-1138，可读 patch 3818 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +3/-0 (3 lines); hunks: -522,6 +522,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, forward，涉及 `__init__, get_input_embeddings, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +3/-0 (3 lines); hunks: -522,6 +522,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -522,6 +522,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        return self.model.get_input_embeddings(input_ids)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26247 - Convert formatting to use `ruff` instead of `yapf` + `isort`

- 链接: https://github.com/vllm-project/vllm/pull/26247
- 状态/时间: merged / 2025-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `d6953beb91da`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1508 个文件，+83935/-68959，可读 patch 272044 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +0/-0 (0 lines)。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +0/-0 (0 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +0/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26344 - [Model] Lfm2Moe

- 链接: https://github.com/vllm-project/vllm/pull/26344
- 状态/时间: merged / 2025-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `320feae6f506`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+967/-7，可读 patch 1044 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` added +797/-0 (797 lines); hunks: -0,0 +1,797; symbols: Lfm2MoeMlp, __init__, forward, Lfm2MoeSparseMoeBlock，涉及 `Lfm2MoeMlp, __init__, forward`；`vllm/transformers_utils/configs/lfm2_moe.py` added +160/-0 (160 lines); hunks: -0,0 +1,160; symbols: Lfm2MoeConfig, to, __init__，涉及 `Lfm2MoeConfig, to, __init__`；`vllm/model_executor/models/lfm2.py` modified +2/-7 (9 lines); hunks: -71,14 +71,14 @@ def __init__(; -484,17 +484,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` added +797/-0 (797 lines); hunks: -0,0 +1,797; symbols: Lfm2MoeMlp, __init__, forward, Lfm2MoeSparseMoeBlock
  - `vllm/transformers_utils/configs/lfm2_moe.py` added +160/-0 (160 lines); hunks: -0,0 +1,160; symbols: Lfm2MoeConfig, to, __init__
  - `vllm/model_executor/models/lfm2.py` modified +2/-7 (9 lines); hunks: -71,14 +71,14 @@ def __init__(; -484,17 +484,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -0,0 +1,797 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Iterable
+from typing import Any, Optional
+import torch
+import torch.nn as nn
diff -- vllm/transformers_utils/configs/lfm2_moe.py
@@ -0,0 +1,160 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import Optional
+from transformers.configuration_utils import PretrainedConfig
+class Lfm2MoeConfig(PretrainedConfig):
+    r"""
diff -- vllm/model_executor/models/lfm2.py
@@ -71,14 +71,14 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` added +797/-0; `vllm/transformers_utils/configs/lfm2_moe.py` added +160/-0; `vllm/model_executor/models/lfm2.py` modified +2/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`, `vllm/transformers_utils/configs/lfm2_moe.py`, `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26425 - [Models] Improve iteration over layers

- 链接: https://github.com/vllm-project/vllm/pull/26425
- 状态/时间: merged / 2025-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `93f2c0aa0831`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+23/-22，可读 patch 166 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +2/-1 (3 lines); hunks: -1,6 +1,7; -492,7 +493,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +2/-1 (3 lines); hunks: -1,6 +1,7; -492,7 +493,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -1,6 +1,7 @@
+from itertools import islice
@@ -492,7 +493,7 @@ def forward(
-        for layer in self.layers[self.start_layer : self.end_layer]:
+        for layer in islice(self.layers, self.start_layer, self.end_layer):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26633 - Update `Optional[x]` -> `x | None` and `Union[x, y]` to `x | y`

- 链接: https://github.com/vllm-project/vllm/pull/26633
- 状态/时间: merged / 2025-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `8fcaaf6a165e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 944 个文件，+9491/-10122，可读 patch 61484 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +18/-18 (36 lines); hunks: -2,7 +2,7; -54,8 +54,8 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`vllm/model_executor/models/lfm2_moe.py` modified +18/-18 (36 lines); hunks: -2,7 +2,7; -65,7 +65,7 @@ def __init__(; symbols: __init__, Lfm2MoeSparseMoeBlock，涉及 `__init__, Lfm2MoeSparseMoeBlock`；`vllm/transformers_utils/configs/lfm2_moe.py` modified +1/-2 (3 lines); hunks: -1,6 +1,5; -115,7 +114,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +18/-18 (36 lines); hunks: -2,7 +2,7; -54,8 +54,8 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/lfm2_moe.py` modified +18/-18 (36 lines); hunks: -2,7 +2,7; -65,7 +65,7 @@ def __init__(; symbols: __init__, Lfm2MoeSparseMoeBlock
  - `vllm/transformers_utils/configs/lfm2_moe.py` modified +1/-2 (3 lines); hunks: -1,6 +1,5; -115,7 +114,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -2,7 +2,7 @@
-from typing import Any, Optional
+from typing import Any
@@ -54,8 +54,8 @@ def __init__(
-        ffn_dim_multiplier: Optional[float],
-        quant_config: Optional[QuantizationConfig] = None,
+        ffn_dim_multiplier: float | None,
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -2,7 +2,7 @@
-from typing import Any, Optional
+from typing import Any
@@ -65,7 +65,7 @@ def __init__(
-        quant_config: Optional[QuantizationConfig] = None,
+        quant_config: QuantizationConfig | None = None,
@@ -96,7 +96,7 @@ class Lfm2MoeSparseMoeBlock(nn.Module):
diff -- vllm/transformers_utils/configs/lfm2_moe.py
@@ -1,6 +1,5 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +18/-18; `vllm/model_executor/models/lfm2_moe.py` modified +18/-18; `vllm/transformers_utils/configs/lfm2_moe.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/transformers_utils/configs/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25311 - [BugFix] Support EP/DP + EPLB with MTP

- 链接: https://github.com/vllm-project/vllm/pull/25311
- 状态/时间: merged / 2025-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `e50c45467215`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 27 个文件，+956/-528，可读 patch 2347 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +2/-18 (20 lines); hunks: -105,7 +105,7 @@ def __init__(; -707,7 +707,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, set_eplb_state，涉及 `__init__, get_input_embeddings, set_eplb_state`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +2/-18 (20 lines); hunks: -105,7 +105,7 @@ def __init__(; -707,7 +707,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, get_input_embeddings, set_eplb_state
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -105,7 +105,7 @@ def __init__(
-        self.ep_rank = self.ep_group.rank()
+        self.ep_rank = get_ep_group().rank_in_group
@@ -707,7 +707,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.moe_layers: list[FusedMoE] = []
+        self.moe_layers = []
@@ -737,22 +737,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +2/-18
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28382 - [LoRA][1/N]Remove LoRA extra vocab

- 链接: https://github.com/vllm-project/vllm/pull/28382
- 状态/时间: merged / 2025-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `9d1c47470430`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 65 个文件，+197/-754，可读 patch 2645 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +6/-26 (32 lines); hunks: -33,7 +33,6; -423,20 +422,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/lfm2.py` modified +5/-26 (31 lines); hunks: -28,7 +28,6; -316,16 +315,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +6/-26 (32 lines); hunks: -33,7 +33,6; -423,20 +422,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/model_executor/models/lfm2.py` modified +5/-26 (31 lines); hunks: -28,7 +28,6; -316,16 +315,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -33,7 +33,6 @@
-    DEFAULT_VOCAB_PADDING_SIZE,
@@ -423,20 +422,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        lora_config = vllm_config.lora_config
-        lora_vocab = (
-            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
-            if lora_config
diff -- vllm/model_executor/models/lfm2.py
@@ -28,7 +28,6 @@
-    DEFAULT_VOCAB_PADDING_SIZE,
@@ -316,16 +315,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        lora_config = vllm_config.lora_config
-        lora_vocab = (
-            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
-            if lora_config
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +6/-26; `vllm/model_executor/models/lfm2.py` modified +5/-26
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27583 - Rename clashing method names for vLLM model protocol

- 链接: https://github.com/vllm-project/vllm/pull/27583
- 状态/时间: merged / 2025-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `97d1c99302df`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+574/-583，可读 patch 4116 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +4/-4 (8 lines); hunks: -351,7 +351,7 @@ def get_layer(prefix: str):; -365,7 +365,7 @@ def forward(; symbols: get_layer, get_input_embeddings, embed_input_ids, forward，涉及 `get_layer, get_input_embeddings, embed_input_ids`；`vllm/model_executor/models/lfm2_moe.py` modified +4/-4 (8 lines); hunks: -466,7 +466,7 @@ def get_layer(prefix: str):; -480,7 +480,7 @@ def forward(; symbols: get_layer, get_input_embeddings, embed_input_ids, forward，涉及 `get_layer, get_input_embeddings, embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +4/-4 (8 lines); hunks: -351,7 +351,7 @@ def get_layer(prefix: str):; -365,7 +365,7 @@ def forward(; symbols: get_layer, get_input_embeddings, embed_input_ids, forward
  - `vllm/model_executor/models/lfm2_moe.py` modified +4/-4 (8 lines); hunks: -466,7 +466,7 @@ def get_layer(prefix: str):; -480,7 +480,7 @@ def forward(; symbols: get_layer, get_input_embeddings, embed_input_ids, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -351,7 +351,7 @@ def get_layer(prefix: str):
-    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
@@ -365,7 +365,7 @@ def forward(
-                hidden_states = self.get_input_embeddings(input_ids)
+                hidden_states = self.embed_input_ids(input_ids)
@@ -504,8 +504,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -466,7 +466,7 @@ def get_layer(prefix: str):
-    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
@@ -480,7 +480,7 @@ def forward(
-                hidden_states = self.get_input_embeddings(input_ids)
+                hidden_states = self.embed_input_ids(input_ids)
@@ -714,8 +714,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +4/-4; `vllm/model_executor/models/lfm2_moe.py` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28542 - Update `rope_scaling` to `rope_parameters` in preparation for Transformers v5

- 链接: https://github.com/vllm-project/vllm/pull/28542
- 状态/时间: merged / 2025-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `a8b70304d684`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 104 个文件，+544/-912，可读 patch 4603 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +1/-16 (17 lines); hunks: -2,7 +2,6; -96,8 +95,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/lfm2_moe.py` modified +1/-16 (17 lines); hunks: -2,7 +2,6; -189,8 +188,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/transformers_utils/configs/lfm2_moe.py` modified +8/-4 (12 lines); hunks: -1,5 +1,6; -35,8 +36,8 @@ class Lfm2MoeConfig(PretrainedConfig):; symbols: Lfm2MoeConfig, __init__，涉及 `Lfm2MoeConfig, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +1/-16 (17 lines); hunks: -2,7 +2,6; -96,8 +95,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-16 (17 lines); hunks: -2,7 +2,6; -189,8 +188,6 @@ def __init__(; symbols: __init__
  - `vllm/transformers_utils/configs/lfm2_moe.py` modified +8/-4 (12 lines); hunks: -1,5 +1,6; -35,8 +36,8 @@ class Lfm2MoeConfig(PretrainedConfig):; symbols: Lfm2MoeConfig, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -2,7 +2,6 @@
-from typing import Any
@@ -96,8 +95,6 @@ def __init__(
-        rope_theta: float = 10000,
-        rope_scaling: dict[str, Any] | None = None,
@@ -126,7 +123,6 @@ def __init__(
-        self.rope_theta = rope_theta
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -2,7 +2,6 @@
-from typing import Any
@@ -189,8 +188,6 @@ def __init__(
-        rope_theta: float = 10000,
-        rope_scaling: dict[str, Any] | None = None,
@@ -219,7 +216,6 @@ def __init__(
-        self.rope_theta = rope_theta
diff -- vllm/transformers_utils/configs/lfm2_moe.py
@@ -1,5 +1,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +1/-16; `vllm/model_executor/models/lfm2_moe.py` modified +1/-16; `vllm/transformers_utils/configs/lfm2_moe.py` modified +8/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/transformers_utils/configs/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29342 - [Attention] Remove imports from `vllm/attention/__init__.py`

- 链接: https://github.com/vllm-project/vllm/pull/29342
- 状态/时间: merged / 2025-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `430dd4d9eb7e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+120/-121，可读 patch 923 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7；`vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -7,7 +7,7 @@
-from vllm.attention import Attention
+from vllm.attention.layer import Attention
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -6,7 +6,7 @@
-from vllm.attention import Attention
+from vllm.attention.layer import Attention
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +1/-1; `vllm/model_executor/models/lfm2_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29611 - [LoRA] Cleanup LoRA unused code

- 链接: https://github.com/vllm-project/vllm/pull/29611
- 状态/时间: merged / 2025-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `39e63dec7c75`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 46 个文件，+126/-173，可读 patch 1002 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +0/-1 (1 lines); hunks: -422,7 +422,6 @@ class Lfm2ForCausalLM(; symbols: Lfm2ForCausalLM, get_mamba_state_dtype_from_config，涉及 `Lfm2ForCausalLM, get_mamba_state_dtype_from_config`；`vllm/model_executor/models/lfm2_moe.py` modified +0/-1 (1 lines); hunks: -602,7 +602,6 @@ class Lfm2MoeForCausalLM(; symbols: Lfm2MoeForCausalLM, get_mamba_state_dtype_from_config，涉及 `Lfm2MoeForCausalLM, get_mamba_state_dtype_from_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +0/-1 (1 lines); hunks: -422,7 +422,6 @@ class Lfm2ForCausalLM(; symbols: Lfm2ForCausalLM, get_mamba_state_dtype_from_config
  - `vllm/model_executor/models/lfm2_moe.py` modified +0/-1 (1 lines); hunks: -602,7 +602,6 @@ class Lfm2MoeForCausalLM(; symbols: Lfm2MoeForCausalLM, get_mamba_state_dtype_from_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -422,7 +422,6 @@ class Lfm2ForCausalLM(
-    embedding_padding_modules = ["lm_head"]
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -602,7 +602,6 @@ class Lfm2MoeForCausalLM(
-    embedding_padding_modules = ["lm_head"]
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +0/-1; `vllm/model_executor/models/lfm2_moe.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30389 - Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim`

- 链接: https://github.com/vllm-project/vllm/pull/30389
- 状态/时间: merged / 2025-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `cf3eacfe58fa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 83 个文件，+238/-292，可读 patch 1379 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +0/-1 (1 lines); hunks: -143,7 +143,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/lfm2_moe.py` modified +0/-1 (1 lines); hunks: -236,7 +236,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +0/-1 (1 lines); hunks: -143,7 +143,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/lfm2_moe.py` modified +0/-1 (1 lines); hunks: -236,7 +236,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -143,7 +143,6 @@ def __init__(
-            rotary_dim=self.head_dim,
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -236,7 +236,6 @@ def __init__(
-            rotary_dim=self.head_dim,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +0/-1; `vllm/model_executor/models/lfm2_moe.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31104 - [BugFix] LoRA: Support loading base_layer of experts

- 链接: https://github.com/vllm-project/vllm/pull/31104
- 状态/时间: merged / 2026-01-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `482914849cf9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+46/-3，可读 patch 319 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -486,6 +486,7 @@ def forward(; symbols: forward, get_expert_mapping，涉及 `forward, get_expert_mapping`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -486,6 +486,7 @@ def forward(; symbols: forward, get_expert_mapping
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -486,6 +486,7 @@ def forward(
+            self,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31758 - [Model] Add LFM2-VL model support

- 链接: https://github.com/vllm-project/vllm/pull/31758
- 状态/时间: merged / 2026-01-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `03fd76c57002`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1266/-1，可读 patch 1311 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` added +732/-0 (732 lines); hunks: -0,0 +1,732; symbols: Lfm2VLImagePixelInputs, Lfm2VLProcessingInfo, get_hf_config, get_hf_processor，涉及 `Lfm2VLImagePixelInputs, Lfm2VLProcessingInfo, get_hf_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` added +732/-0 (732 lines); hunks: -0,0 +1,732; symbols: Lfm2VLImagePixelInputs, Lfm2VLProcessingInfo, get_hf_config, get_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -0,0 +1,732 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import itertools
+import math
+from collections.abc import Iterable, Mapping, Sequence
+from typing import Annotated, Literal
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` added +732/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32327 - [1/N] Reorganize multimodal processing code

- 链接: https://github.com/vllm-project/vllm/pull/32327
- 状态/时间: merged / 2026-01-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `9ea07b41da16`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 76 个文件，+717/-670，可读 patch 2419 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -34,12 +34,12。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -34,12 +34,12
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -34,12 +34,12 @@
+    BaseDummyInputsBuilder,
-from vllm.multimodal.profiling import BaseDummyInputsBuilder
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29063 - [Models] Lfm2Moe: minor name changes for resolving lora conflicts

- 链接: https://github.com/vllm-project/vllm/pull/29063
- 状态/时间: merged / 2026-01-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `d3317bbba44e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+12/-4，可读 patch 72 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +6/-2 (8 lines); hunks: -248,7 +248,7 @@ def __init__(; -281,7 +281,7 @@ def forward(; symbols: __init__, forward, load_weights, Lfm2ForCausalLM，涉及 `__init__, forward, load_weights`；`vllm/model_executor/models/lfm2_moe.py` modified +6/-2 (8 lines); hunks: -349,7 +349,7 @@ def __init__(; -388,7 +388,7 @@ def forward(; symbols: __init__, forward, load_weights, Lfm2MoeForCausalLM，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +6/-2 (8 lines); hunks: -248,7 +248,7 @@ def __init__(; -281,7 +281,7 @@ def forward(; symbols: __init__, forward, load_weights, Lfm2ForCausalLM
  - `vllm/model_executor/models/lfm2_moe.py` modified +6/-2 (8 lines); hunks: -349,7 +349,7 @@ def __init__(; -388,7 +388,7 @@ def forward(; symbols: __init__, forward, load_weights, Lfm2MoeForCausalLM
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -248,7 +248,7 @@ def __init__(
-        self.conv = ShortConv(
+        self.short_conv = ShortConv(
@@ -281,7 +281,7 @@ def forward(
-        self.conv(
+        self.short_conv(
@@ -380,6 +380,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -349,7 +349,7 @@ def __init__(
-        self.conv = ShortConv(
+        self.short_conv = ShortConv(
@@ -388,7 +388,7 @@ def forward(
-        self.conv(
+        self.short_conv(
@@ -508,6 +508,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +6/-2; `vllm/model_executor/models/lfm2_moe.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32650 - [3/N] Initialize MM components in context managers (I-L)

- 链接: https://github.com/vllm-project/vllm/pull/32650
- 状态/时间: merged / 2026-01-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `7f1bcd18ffd9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+202/-388，可读 patch 867 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +25/-27 (52 lines); hunks: -546,38 +546,37 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -714,8 +713,7 @@ def compute_logits(; symbols: __init__, get_language_model, _parse_and_validate_image_input, compute_logits，涉及 `__init__, get_language_model, _parse_and_validate_image_input`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +25/-27 (52 lines); hunks: -546,38 +546,37 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -714,8 +713,7 @@ def compute_logits(; symbols: __init__, get_language_model, _parse_and_validate_image_input, compute_logits
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -546,38 +546,37 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
-        if vision_config.model_type == "siglip2_vision_model":
-            self.vision_tower = Siglip2Model(
-                config=vision_config,
-                quant_config=quant_config,
-                multimodal_config=multimodal_config,
-                prefix=maybe_prefix(prefix, "vision_tower"),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +25/-27
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32815 - [Feature]: Remove DtoH Copy for lfm2_vl On Default Stream

- 链接: https://github.com/vllm-project/vllm/pull/32815
- 状态/时间: merged / 2026-01-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `13d8746c5455`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+260/-158，可读 patch 606 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` renamed +89/-92 (181 lines); hunks: -40,99 +40,111 @@ def __init__(self, config: Siglip2VisionConfig):; -402,36 +414,23 @@ def get_input_embeddings(self):; symbols: __init__, forward, resize_positional_embeddings, resize_positional_embeddings_packed，涉及 `__init__, forward, resize_positional_embeddings`；`vllm/model_executor/models/lfm2_vl.py` modified +129/-51 (180 lines); hunks: -50,7 +50,7; -450,29 +450,78 @@ def __init__(; symbols: __init__, forward, pixel_unshuffle, image_pixels_to_features，涉及 `__init__, forward, pixel_unshuffle`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` renamed +89/-92 (181 lines); hunks: -40,99 +40,111 @@ def __init__(self, config: Siglip2VisionConfig):; -402,36 +414,23 @@ def get_input_embeddings(self):; symbols: __init__, forward, resize_positional_embeddings, resize_positional_embeddings_packed
  - `vllm/model_executor/models/lfm2_vl.py` modified +129/-51 (180 lines); hunks: -50,7 +50,7; -450,29 +450,78 @@ def __init__(; symbols: __init__, forward, pixel_unshuffle, image_pixels_to_features
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -40,99 +40,111 @@ def __init__(self, config: Siglip2VisionConfig):
+    def forward(
+        self,
+        pixel_values_packed: torch.FloatTensor,
+        spatial_shapes: torch.LongTensor,
+    ) -> torch.Tensor:
+        """Embed patchified pixel values in packed (unpadded) form.
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -50,7 +50,7 @@
-from .siglip2 import Siglip2Model
+from .lfm2_siglip2 import Siglip2Model
@@ -450,29 +450,78 @@ def __init__(
-    def forward(self, image_features: torch.Tensor):
-        image_features = self.pixel_unshuffle(image_features)
-        if self.projector_use_layernorm:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` renamed +89/-92; `vllm/model_executor/models/lfm2_vl.py` modified +129/-51
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30877 - [V1][Hybrid] Mamba Prefix Caching with align mode

- 链接: https://github.com/vllm-project/vllm/pull/30877
- 状态/时间: merged / 2026-01-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `5206e5e28c25`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+1775/-129，可读 patch 2824 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +11/-4 (15 lines); hunks: -20,6 +20,8; -459,14 +461,19 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__，涉及 `get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__`；`vllm/model_executor/models/lfm2_moe.py` modified +6/-0 (6 lines); hunks: -25,6 +25,8; -640,6 +642,10 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__，涉及 `get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +11/-4 (15 lines); hunks: -20,6 +20,8; -459,14 +461,19 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__
  - `vllm/model_executor/models/lfm2_moe.py` modified +6/-0 (6 lines); hunks: -25,6 +25,8; -640,6 +642,10 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -20,6 +20,8 @@
+    MambaStateCopyFunc,
+    MambaStateCopyFuncCalculator,
@@ -459,14 +461,19 @@ def get_mamba_state_shape_from_config(
+    @classmethod
+    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc]:
+        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -25,6 +25,8 @@
+    MambaStateCopyFunc,
+    MambaStateCopyFuncCalculator,
@@ -640,6 +642,10 @@ def get_mamba_state_shape_from_config(
+    @classmethod
+    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc]:
+        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +11/-4; `vllm/model_executor/models/lfm2_moe.py` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31972 - [Models]: Make Multimodal config implicit in ViT implementation

- 链接: https://github.com/vllm-project/vllm/pull/31972
- 状态/时间: merged / 2026-01-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `9ad7f89f55b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+118/-470，可读 patch 2781 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` modified +3/-22 (25 lines); hunks: -11,7 +11,6; -23,7 +22,7; symbols: Siglip2VisionEmbeddings, __init__, forward，涉及 `Siglip2VisionEmbeddings, __init__, forward`；`vllm/model_executor/models/lfm2_vl.py` modified +0/-1 (1 lines); hunks: -600,7 +600,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +3/-22 (25 lines); hunks: -11,7 +11,6; -23,7 +22,7; symbols: Siglip2VisionEmbeddings, __init__, forward
  - `vllm/model_executor/models/lfm2_vl.py` modified +0/-1 (1 lines); hunks: -600,7 +600,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -11,7 +11,6 @@
-from vllm.config import MultiModalConfig
@@ -23,7 +22,7 @@
-from .vision import should_torch_compile_mm_vit
+from .vision import is_vit_use_data_parallel, should_torch_compile_mm_vit
@@ -154,7 +153,6 @@ def __init__(
-        multimodal_config: MultiModalConfig | None = None,
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -600,7 +600,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
-                    multimodal_config=multimodal_config,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +3/-22; `vllm/model_executor/models/lfm2_vl.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- 链接: https://github.com/vllm-project/vllm/pull/33063
- 状态/时间: merged / 2026-01-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `dcd80206b7a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+243/-241，可读 patch 2158 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +2/-2 (4 lines); hunks: -342,7 +342,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -503,7 +503,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward，涉及 `embed_input_ids, forward`；`vllm/model_executor/models/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -457,7 +457,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -730,7 +730,7 @@ def update_physical_experts_metadata(; symbols: embed_input_ids, forward, update_physical_experts_metadata，涉及 `embed_input_ids, forward, update_physical_experts_metadata`；`vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -769,7 +769,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModalEm...; symbols: embed_multimodal, forward，涉及 `embed_multimodal, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +2/-2 (4 lines); hunks: -342,7 +342,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -503,7 +503,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward
  - `vllm/model_executor/models/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -457,7 +457,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -730,7 +730,7 @@ def update_physical_experts_metadata(; symbols: embed_input_ids, forward, update_physical_experts_metadata
  - `vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -769,7 +769,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModalEm...; symbols: embed_multimodal, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -342,7 +342,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
@@ -503,7 +503,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -457,7 +457,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
@@ -730,7 +730,7 @@ def update_physical_experts_metadata(
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -769,7 +769,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +2/-2; `vllm/model_executor/models/lfm2_moe.py` modified +2/-2; `vllm/model_executor/models/lfm2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- 链接: https://github.com/vllm-project/vllm/pull/32064
- 状态/时间: merged / 2026-01-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `a608b4c6c2b9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 151 个文件，+585/-527，可读 patch 2850 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +1/-1 (2 lines); hunks: -7,11 +7,11；`vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -6,7 +6,6; -15,6 +14,7；`vllm/model_executor/models/lfm2_siglip2.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +1/-1 (2 lines); hunks: -7,11 +7,11
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -6,7 +6,6; -15,6 +14,7
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -7,11 +7,11 @@
-from vllm.attention.layer import Attention
+from vllm.model_executor.layers.attention import Attention
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -6,7 +6,6 @@
-from vllm.attention.layer import Attention
@@ -15,6 +14,7 @@
+from vllm.model_executor.layers.attention import Attention
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -13,7 +13,7 @@
-from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
+from vllm.model_executor.layers.attention import MMEncoderAttention
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +1/-1; `vllm/model_executor/models/lfm2_moe.py` modified +1/-1; `vllm/model_executor/models/lfm2_siglip2.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33260 - [Refactor] Define MM data parser in processing info instead of processor itself

- 链接: https://github.com/vllm-project/vllm/pull/33260
- 状态/时间: merged / 2026-01-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `51550179fc04`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+399/-347，可读 patch 1284 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +2/-4 (6 lines); hunks: -354,10 +354,8 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +2/-4 (6 lines); hunks: -354,10 +354,8 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -354,10 +354,8 @@ def _call_hf_processor(
-        parsed_images = (
-            self._get_data_parser()
-            .parse_mm_data({"image": images})
-            .get_items("image", ImageProcessorItems)
+        parsed_images = self.data_parser.parse_mm_data({"image": images}).get_items(
+            "image", ImageProcessorItems
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33310 - [Chore] Remove `use_data_parallel` kwargs from ViT implementation

- 链接: https://github.com/vllm-project/vllm/pull/33310
- 状态/时间: merged / 2026-01-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `5400014d55b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+36/-89，可读 patch 686 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +5/-3 (8 lines); hunks: -57,6 +57,7; -428,10 +429,12 @@ def get_image_replacement_lfm2vl(item_idx: int):; symbols: Lfm2VLImagePixelInputs, get_image_replacement_lfm2vl, Lfm2VLMultiModalProjector, __init__，涉及 `Lfm2VLImagePixelInputs, get_image_replacement_lfm2vl, Lfm2VLMultiModalProjector`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +5/-3 (8 lines); hunks: -57,6 +57,7; -428,10 +429,12 @@ def get_image_replacement_lfm2vl(item_idx: int):; symbols: Lfm2VLImagePixelInputs, get_image_replacement_lfm2vl, Lfm2VLMultiModalProjector, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -57,6 +57,7 @@
+from .vision import is_vit_use_data_parallel
@@ -428,10 +429,12 @@ def get_image_replacement_lfm2vl(item_idx: int):
-        self, config: Lfm2VlConfig, use_data_parallel: bool = False, prefix: str = ""
+        self,
+        config: Lfm2VlConfig,
+        prefix: str = "",
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33376 - fix: allow LFM2 MoE prefix caching (align)

- 链接: https://github.com/vllm-project/vllm/pull/33376
- 状态/时间: merged / 2026-01-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `f45870b53fc4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+11/-3，可读 patch 35 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +5/-3 (8 lines); hunks: -651,9 +651,11 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/lfm2_vl.py` modified +6/-0 (6 lines); hunks: -22,6 +22,8; -584,6 +586,10 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__，涉及 `get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +5/-3 (8 lines); hunks: -651,9 +651,11 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/model_executor/models/lfm2_vl.py` modified +6/-0 (6 lines); hunks: -22,6 +22,8; -584,6 +586,10 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, get_mamba_state_copy_func, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -651,9 +651,11 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        assert not cache_config.enable_prefix_caching, (
-            "Lfm2Moe currently does not support prefix caching"
-        )
+        if cache_config.mamba_cache_mode == "all":
+            raise NotImplementedError(
+                "Lfm2Moe currently does not support 'all' prefix caching, "
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -22,6 +22,8 @@
+    MambaStateCopyFunc,
+    MambaStateCopyFuncCalculator,
@@ -584,6 +586,10 @@ def get_mamba_state_shape_from_config(
+    @classmethod
+    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc]:
+        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +5/-3; `vllm/model_executor/models/lfm2_vl.py` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33408 - [Refactor] Move MM data parsing outside processor

- 链接: https://github.com/vllm-project/vllm/pull/33408
- 状态/时间: merged / 2026-01-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `88c3e114d8f5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+228/-139，可读 patch 959 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -357,9 +357,8 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -357,9 +357,8 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -357,9 +357,8 @@ def _call_hf_processor(
-        parsed_images = self.data_parser.parse_mm_data({"image": images}).get_items(
-            "image", ImageProcessorItems
-        )
+        mm_items = self.info.parse_mm_data({"image": images}, validate=False)
+        parsed_images = mm_items.get_items("image", ImageProcessorItems)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33370 - [Models]: lfm2_siglip2 return intermediate encoder layers

- 链接: https://github.com/vllm-project/vllm/pull/33370
- 状态/时间: merged / 2026-02-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `302ecf64ff22`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+76/-7，可读 patch 197 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` modified +76/-7 (83 lines); hunks: -22,7 +22,11; -331,18 +335,25 @@ def __init__(; symbols: Siglip2VisionEmbeddings, __init__, forward，涉及 `Siglip2VisionEmbeddings, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +76/-7 (83 lines); hunks: -22,7 +22,11; -331,18 +335,25 @@ def __init__(; symbols: Siglip2VisionEmbeddings, __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -22,7 +22,11 @@
-from .vision import is_vit_use_data_parallel, should_torch_compile_mm_vit
+from .vision import (
+    is_vit_use_data_parallel,
+    resolve_visual_encoder_outputs,
+    should_torch_compile_mm_vit,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +76/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34330 - [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder`

- 链接: https://github.com/vllm-project/vllm/pull/34330
- 状态/时间: merged / 2026-02-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `0ab06100f469`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 72 个文件，+131/-27，可读 patch 784 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -319,6 +319,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -319,6 +319,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -319,6 +319,7 @@ def get_dummy_mm_data(
+        mm_processor_kwargs: Mapping[str, object] | None = None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34334 - [Bugfix] Fix more multimodal tests for transformers V5

- 链接: https://github.com/vllm-project/vllm/pull/34334
- 状态/时间: merged / 2026-02-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `527ca32197b3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+18/-11，可读 patch 77 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +3/-1 (4 lines); hunks: -346,7 +346,9 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +3/-1 (4 lines); hunks: -346,7 +346,9 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -346,7 +346,9 @@ def _call_hf_processor(
-            prompt_ids = self.info.get_tokenizer().encode(prompt)
+            prompt_ids = self.info.get_tokenizer().encode(
+                prompt, add_special_tokens=False
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34358 - [Bugfix] Standardize getting number of image patches/tokens

- 链接: https://github.com/vllm-project/vllm/pull/34358
- 状态/时间: merged / 2026-02-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `372b2e762aee`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+320/-332，可读 patch 1617 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +44/-21 (65 lines); hunks: -176,7 +176,7 @@ def _get_grid_layout(; -190,18 +190,27 @@ def _get_image_feature_grid_size(; symbols: _get_grid_layout, _get_image_feature_grid_size, get_num_patches, get_image_repl，涉及 `_get_grid_layout, _get_image_feature_grid_size, get_num_patches`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +44/-21 (65 lines); hunks: -176,7 +176,7 @@ def _get_grid_layout(; -190,18 +190,27 @@ def _get_image_feature_grid_size(; symbols: _get_grid_layout, _get_image_feature_grid_size, get_num_patches, get_image_repl
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -176,7 +176,7 @@ def _get_grid_layout(
-    ) -> tuple[int, int]:
+    ) -> tuple[int, int, int]:
@@ -190,18 +190,27 @@ def _get_image_feature_grid_size(
-        processor: Lfm2VlProcessor | None,
-    ) -> tuple[int, int]:
-        if processor is None:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +44/-21
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34510 - [Renderer] Move InputPreprocessor into Renderer (1/2)

- 链接: https://github.com/vllm-project/vllm/pull/34510
- 状态/时间: merged / 2026-02-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `73391a1baa45`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+456/-458，可读 patch 1767 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +4/-0 (4 lines); hunks: -42,6 +42,7; -90,6 +91,9 @@ def get_hf_processor(self, **kwargs):; symbols: get_hf_processor, get_image_processor, get_default_tok_params, get_supported_mm_limits，涉及 `get_hf_processor, get_image_processor, get_default_tok_params`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +4/-0 (4 lines); hunks: -42,6 +42,7; -90,6 +91,9 @@ def get_hf_processor(self, **kwargs):; symbols: get_hf_processor, get_image_processor, get_default_tok_params, get_supported_mm_limits
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -42,6 +42,7 @@
+from vllm.renderers import TokenizeParams
@@ -90,6 +91,9 @@ def get_hf_processor(self, **kwargs):
+    def get_default_tok_params(self) -> TokenizeParams:
+        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34921 - [Models] LFM2: Support LoRA

- 链接: https://github.com/vllm-project/vllm/pull/34921
- 状态/时间: merged / 2026-02-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `ea37530b474f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+36/-16，可读 patch 161 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +18/-8 (26 lines); hunks: -39,6 +39,7; -66,12 +67,12 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`；`vllm/model_executor/models/lfm2_moe.py` modified +18/-8 (26 lines); hunks: -52,6 +52,7; -69,12 +70,12 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +18/-8 (26 lines); hunks: -39,6 +39,7; -66,12 +67,12 @@ def __init__(; symbols: __init__, forward, load_weights
  - `vllm/model_executor/models/lfm2_moe.py` modified +18/-8 (26 lines); hunks: -52,6 +52,7; -69,12 +70,12 @@ def __init__(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -39,6 +39,7 @@
+    WeightsMapper,
@@ -66,12 +67,12 @@ def __init__(
-        self.w1 = MergedColumnParallelLinear(
+        self.w13 = MergedColumnParallelLinear(
-            prefix=f"{prefix}.w1",
+            prefix=f"{prefix}.w13",
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -52,6 +52,7 @@
+    WeightsMapper,
@@ -69,12 +70,12 @@ def __init__(
-        self.w1 = MergedColumnParallelLinear(
+        self.w13 = MergedColumnParallelLinear(
-            prefix=f"{prefix}.w1",
+            prefix=f"{prefix}.w13",
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +18/-8; `vllm/model_executor/models/lfm2_moe.py` modified +18/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35025 - [Refactor] Simplify dummy data generation

- 链接: https://github.com/vllm-project/vllm/pull/35025
- 状态/时间: merged / 2026-02-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `987506bca63d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 78 个文件，+282/-367，可读 patch 1791 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -343,14 +343,13 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -343,14 +343,13 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -343,14 +343,13 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions] | None = None,
-        mm_processor_kwargs: Mapping[str, object] | None = None,
+        mm_options: Mapping[str, BaseDummyOptions],
-        image_overrides = mm_options.get("image") if mm_options else None
+        image_overrides = mm_options.get("image")
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36281 - [BE] Rename `should_torch_compile_mm_vit` to `should_torch_compile_mm_encoder`

- 链接: https://github.com/vllm-project/vllm/pull/36281
- 状态/时间: merged / 2026-03-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `3fd03f1ec29c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+23/-17，可读 patch 138 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-3 (8 lines); hunks: -10,7 +10,10; -25,7 +28,6; symbols: forward, Siglip2EncoderLayer, __init__，涉及 `forward, Siglip2EncoderLayer, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-3 (8 lines); hunks: -10,7 +10,10; -25,7 +28,6; symbols: forward, Siglip2EncoderLayer, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -10,7 +10,10 @@
-from vllm.compilation.decorators import support_torch_compile
+from vllm.compilation.decorators import (
+    should_torch_compile_mm_encoder,
+    support_torch_compile,
+)
@@ -25,7 +28,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36707 - fix: align lfm2 thumbnail token counting with HF

- 链接: https://github.com/vllm-project/vllm/pull/36707
- 状态/时间: merged / 2026-03-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `741f4e046bb7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+19/-1，可读 patch 27 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +19/-1 (20 lines); hunks: -324,7 +324,25 @@ def get_num_image_tokens(; symbols: get_num_image_tokens，涉及 `get_num_image_tokens`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +19/-1 (20 lines); hunks: -324,7 +324,25 @@ def get_num_image_tokens(; symbols: get_num_image_tokens
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -324,7 +324,25 @@ def get_num_image_tokens(
-        num_thumbnail_tokens = spatial_shapes[-1].prod() // (downsample_factor**2)
+        thumbnail_height_patches = int(spatial_shapes[-1][0].item())
+        thumbnail_width_patches = int(spatial_shapes[-1][1].item())
+        # HF computes thumbnail tokens as
+        # ceil(h_patches / downsample_factor) * ceil(w_patches / downsample_factor).
+        # We assert divisibility here so any processor/model drift is surfaced
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +19/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37560 - [Misc] Cleanup more configs and processors

- 链接: https://github.com/vllm-project/vllm/pull/37560
- 状态/时间: merged / 2026-03-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `657855ab4179`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 27 个文件，+1062/-1141，可读 patch 2664 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -39,7 +39,7 @@
-from vllm.transformers_utils.configs import Lfm2MoeConfig
+from vllm.transformers_utils.configs.lfm2_moe import Lfm2MoeConfig
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37345 - [torch.compile][BE][Multimodal] Remove requirement to set_model_tag to avoid cache conflict

- 链接: https://github.com/vllm-project/vllm/pull/37345
- 状态/时间: merged / 2026-03-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `7769b58307c9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+86/-69，可读 patch 312 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` modified +7/-10 (17 lines); hunks: -272,6 +272,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -395,16 +396,12 @@ def __init__(; symbols: forward, Siglip2EncoderLayer, __init__，涉及 `forward, Siglip2EncoderLayer, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +7/-10 (17 lines); hunks: -272,6 +272,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -395,16 +396,12 @@ def __init__(; symbols: forward, Siglip2EncoderLayer, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -272,6 +272,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+    is_encoder=True,
@@ -395,16 +396,12 @@ def __init__(
-        # Keep the import local to avoid circular dependencies during model init.
-        from vllm.compilation.backends import set_model_tag
-        with set_model_tag("Siglip2Encoder", is_encoder=True):
-            self.encoder = Siglip2Encoder(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +7/-10
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38090 - Fix Plamo 2/3 & LFM2 for Transformers v5

- 链接: https://github.com/vllm-project/vllm/pull/38090
- 状态/时间: merged / 2026-03-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `d6bb2a9d9a34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+60/-55，可读 patch 197 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +10/-8 (18 lines); hunks: -52,7 +52,7 @@ class Lfm2MLP(nn.Module):; -61,21 +61,23 @@ def __init__(; symbols: Lfm2MLP, __init__，涉及 `Lfm2MLP, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +10/-8 (18 lines); hunks: -52,7 +52,7 @@ class Lfm2MLP(nn.Module):; -61,21 +61,23 @@ def __init__(; symbols: Lfm2MLP, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -52,7 +52,7 @@ class Lfm2MLP(nn.Module):
-        ff_dim: int,
+        intermediate_size: int,
@@ -61,21 +61,23 @@ def __init__(
-            ff_dim = int(2 * ff_dim / 3)
+            intermediate_size = int(2 * intermediate_size / 3)
-                ff_dim = int(ffn_dim_multiplier * ff_dim)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +10/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35182 - [Misc] Reorganize inputs

- 链接: https://github.com/vllm-project/vllm/pull/35182
- 状态/时间: merged / 2026-03-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `ba2f0acc2d69`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 142 个文件，+1212/-1342，可读 patch 6002 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -30,7 +31,6。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -30,7 +31,6
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -21,6 +21,7 @@
+from vllm.inputs import MultiModalDataDict
@@ -30,7 +31,6 @@
-    MultiModalDataDict,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35949 - [MoE Refactor] Move the shared/fused expert output sum into MoERunnerBase

- 链接: https://github.com/vllm-project/vllm/pull/35949
- 状态/时间: merged / 2026-04-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `726efe177bf2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+325/-702，可读 patch 2430 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +3/-9 (12 lines); hunks: -150,7 +150,6 @@ def __init__(; -161,6 +160,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +3/-9 (12 lines); hunks: -150,7 +150,6 @@ def __init__(; -161,6 +160,7 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -150,7 +150,6 @@ def __init__(
-            reduce_results=False,
@@ -161,6 +160,7 @@ def __init__(
+            routed_scaling_factor=self.routed_scaling_factor,
@@ -170,16 +170,10 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        final_hidden_states = (
-            self.experts(hidden_states=hidden_states, router_logits=router_logits)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +3/-9
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40671 - [MoE Refactor] Rename FusedMoE.make_expert_params_mapping to fused_moe_make_expert_params_mapping

- 链接: https://github.com/vllm-project/vllm/pull/40671
- 状态/时间: merged / 2026-04-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `1c2c1eb8b9fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+254/-98，可读 patch 1073 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +5/-2 (7 lines); hunks: -15,7 +15,10; -482,7 +485,7 @@ def forward(; symbols: forward, get_expert_mapping，涉及 `forward, get_expert_mapping`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +5/-2 (7 lines); hunks: -15,7 +15,10; -482,7 +485,7 @@ def forward(; symbols: forward, get_expert_mapping
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -15,7 +15,10 @@
-from vllm.model_executor.layers.fused_moe import FusedMoE
+from vllm.model_executor.layers.fused_moe import (
+    FusedMoE,
+    fused_moe_make_expert_params_mapping,
+)
@@ -482,7 +485,7 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +5/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #39243 - add: LFM2/2.5 Tool Parser

- 链接: https://github.com/vllm-project/vllm/pull/39243
- 状态/时间: merged / 2026-05-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/tool_parsers/lfm2_tool_parser.py`；关联提交 `50f2db25554a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+864/-5，可读 patch 902 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_lfm2_tool_parser.py` added +468/-0 (468 lines); hunks: -0,0 +1,468; symbols: lfm2_tokenizer, _wrap, test_no_tool_call, test_tool_call，涉及 `lfm2_tokenizer, _wrap, test_no_tool_call`；`vllm/tool_parsers/lfm2_tool_parser.py` added +343/-0 (343 lines); hunks: -0,0 +1,343; symbols: Lfm2ToolParser, __init__, adjust_request, current_tool_index，涉及 `Lfm2ToolParser, __init__, adjust_request`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_lfm2_tool_parser.py` added +468/-0 (468 lines); hunks: -0,0 +1,468; symbols: lfm2_tokenizer, _wrap, test_no_tool_call, test_tool_call
  - `vllm/tool_parsers/lfm2_tool_parser.py` added +343/-0 (343 lines); hunks: -0,0 +1,343; symbols: Lfm2ToolParser, __init__, adjust_request, current_tool_index
- 关键代码摘录:

```diff
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -0,0 +1,468 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from unittest.mock import MagicMock, patch
+import pytest
+from transformers import AutoTokenizer
+from tests.tool_parsers.utils import (
diff -- vllm/tool_parsers/lfm2_tool_parser.py
@@ -0,0 +1,343 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import ast
+from collections.abc import Sequence
+import regex as re
+import vllm.envs as envs
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` added +468/-0
  - runtime: `vllm/tool_parsers/lfm2_tool_parser.py` added +343/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42280 - [Model] Fix missing `maybe_prefix`

- 链接: https://github.com/vllm-project/vllm/pull/42280
- 状态/时间: merged / 2026-05-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `9efdddca283c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+49/-29，可读 patch 302 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` modified +2/-1 (3 lines); hunks: -25,6 +25,7; -472,7 +473,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +2/-1 (3 lines); hunks: -25,6 +25,7; -472,7 +473,7 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -25,6 +25,7 @@
+from .utils import maybe_prefix
@@ -472,7 +473,7 @@ def __init__(
-            prefix=f"{prefix}.vision_model",
+            prefix=maybe_prefix(prefix, "vision_model"),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45047 - [Bugfix] Fix Llama4 weight loading

- 链接: https://github.com/vllm-project/vllm/pull/45047
- 状态/时间: merged / 2026-06-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `fa8c868a3c64`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+18/-6，可读 patch 92 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +5/-1 (6 lines); hunks: -40,7 +40,10; -572,6 +575,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +5/-1 (6 lines); hunks: -40,7 +40,10; -572,6 +575,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -40,7 +40,10 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
+from vllm.model_executor.model_loader.weight_utils import (
+    default_weight_loader,
+    maybe_remap_moe_expert_param_name,
+)
@@ -572,6 +575,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44930 - [Model] Add encoder CUDA graph support to Lfm2VL

- 链接: https://github.com/vllm-project/vllm/pull/44930
- 状态/时间: merged / 2026-06-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `053e7daa7920`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+416/-18，可读 patch 506 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +416/-18 (434 lines); hunks: -4,7 +4,7; -49,6 +49,7; symbols: _pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, forward, forward_with_gather_idx，涉及 `_pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +416/-18 (434 lines); hunks: -4,7 +4,7; -49,6 +49,7; symbols: _pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, forward, forward_with_gather_idx
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -4,7 +4,7 @@
-from typing import Annotated, Literal
+from typing import Annotated, Any, Literal
@@ -49,6 +49,7 @@
+    SupportsEncoderCudaGraph,
@@ -63,6 +64,17 @@
+def _pad_cumulative_seqlens_buffer(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +416/-18
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43586 - [MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR

- 链接: https://github.com/vllm-project/vllm/pull/43586
- 状态/时间: merged / 2026-06-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `ad32608e24c9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+809/-69，可读 patch 1559 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +4/-0 (4 lines); hunks: -1122,6 +1122,7 @@ def prepare_encoder_cudagraph_capture_inputs(; -1167,6 +1168,7 @@ def prepare_encoder_cudagraph_replay_buffers(; symbols: prepare_encoder_cudagraph_capture_inputs, prepare_encoder_cudagraph_replay_buffers, encoder_cudagraph_forward，涉及 `prepare_encoder_cudagraph_capture_inputs, prepare_encoder_cudagraph_replay_buffers, encoder_cudagraph_forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +4/-0 (4 lines); hunks: -1122,6 +1122,7 @@ def prepare_encoder_cudagraph_capture_inputs(; -1167,6 +1168,7 @@ def prepare_encoder_cudagraph_replay_buffers(; symbols: prepare_encoder_cudagraph_capture_inputs, prepare_encoder_cudagraph_replay_buffers, encoder_cudagraph_forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -1122,6 +1122,7 @@ def prepare_encoder_cudagraph_capture_inputs(
+        path: str = "default",
@@ -1167,6 +1168,7 @@ def prepare_encoder_cudagraph_replay_buffers(
+        path: str = "default",
@@ -1181,6 +1183,7 @@ def prepare_encoder_cudagraph_replay_buffers(
+        path: str = "default",
@@ -1208,6 +1211,7 @@ def encoder_cudagraph_forward(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46820 - Fix Transformers backend FP8 MoE and remove some boilerplate

- 链接: https://github.com/vllm-project/vllm/pull/46820
- 状态/时间: merged / 2026-06-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `d8eb734d94fe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+80/-156，可读 patch 748 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +0/-1 (1 lines); hunks: -692,7 +692,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +0/-1 (1 lines); hunks: -692,7 +692,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -692,7 +692,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.expert_weights = []
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47058 - Remove more unnecessary `load_weights` methods

- 链接: https://github.com/vllm-project/vllm/pull/47058
- 状态/时间: merged / 2026-06-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `1ab952293587`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 63 个文件，+1028/-3778，可读 patch 6594 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +18/-42 (60 lines); hunks: -32,7 +32,6; -41,7 +40,6; symbols: forward, Lfm2Model, __init__, load_weights，涉及 `forward, Lfm2Model, __init__`；`vllm/model_executor/models/lfm2_siglip2.py` modified +23/-37 (60 lines); hunks: -23,9 +23,8; -458,6 +457,14 @@ def forward(; symbols: forward, Siglip2Model, __init__, load_weights，涉及 `forward, Siglip2Model, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +18/-42 (60 lines); hunks: -32,7 +32,6; -41,7 +40,6; symbols: forward, Lfm2Model, __init__, load_weights
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +23/-37 (60 lines); hunks: -23,9 +23,8; -458,6 +457,14 @@ def forward(; symbols: forward, Siglip2Model, __init__, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -32,7 +32,6 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
@@ -41,7 +40,6 @@
-    is_pp_missing_parameter,
@@ -297,6 +295,20 @@ def forward(
+    # HF uses .conv. but vLLM uses .short_conv. to avoid LoRA regex collision
+    # with the inner .conv.conv child (ShortConv has a child self.conv, so
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -23,9 +23,8 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
-from .utils import maybe_prefix
+from .utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
@@ -458,6 +457,14 @@ def forward(
+    hf_to_vllm_mapper = WeightsMapper(
+        orig_to_new_stacked={
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +18/-42; `vllm/model_executor/models/lfm2_siglip2.py` modified +23/-37
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48496 - Remove even more unnecessary `load_weights` methods

- 链接: https://github.com/vllm-project/vllm/pull/48496
- 状态/时间: merged / 2026-07-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `c233d90aa826`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+639/-2076，可读 patch 3797 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +20/-107 (127 lines); hunks: -15,10 +15,7; -40,10 +37,6; symbols: __init__, forward, Lfm2MoeModel，涉及 `__init__, forward, Lfm2MoeModel`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +20/-107 (127 lines); hunks: -15,10 +15,7; -40,10 +37,6; symbols: __init__, forward, Lfm2MoeModel
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -15,10 +15,7 @@
-from vllm.model_executor.layers.fused_moe import (
-    FusedMoE,
-    fused_moe_make_expert_params_mapping,
-)
+from vllm.model_executor.layers.fused_moe import FusedMoE
@@ -40,10 +37,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +20/-107
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48917 - [Bugfix] Propagate quant_config to LFM2 ShortConv projections

- 链接: https://github.com/vllm-project/vllm/pull/48917
- 状态/时间: merged / 2026-07-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `8def3cdde2a0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+6/-0，可读 patch 47 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +1/-0 (1 lines); hunks: -257,6 +257,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -351,6 +351,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +1/-0 (1 lines); hunks: -257,6 +257,7 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -351,6 +351,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -257,6 +257,7 @@ def __init__(
+            quant_config=quant_config,
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -351,6 +351,7 @@ def __init__(
+            quant_config=quant_config,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +1/-0; `vllm/model_executor/models/lfm2_moe.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49750 - [Perf] RMSNorm uncontiguous support, 1.2~3.1x kernel performance improvement

- 链接: https://github.com/vllm-project/vllm/pull/49750
- 状态/时间: merged / 2026-07-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `82642d7d6c33`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+31/-29，可读 patch 211 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +2/-2 (4 lines); hunks: -169,8 +169,8 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/model_executor/models/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -255,8 +255,8 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +2/-2 (4 lines); hunks: -169,8 +169,8 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -255,8 +255,8 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -169,8 +169,8 @@ def forward(
-        q = q.view(n_tokens, self.num_heads, self.head_dim).contiguous()
-        k = k.view(n_tokens, self.num_kv_heads, self.head_dim).contiguous()
+        q = q.view(n_tokens, self.num_heads, self.head_dim)
+        k = k.view(n_tokens, self.num_kv_heads, self.head_dim)
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -255,8 +255,8 @@ def forward(
-        q = q.view(n_tokens, self.num_heads, self.head_dim).contiguous()
-        k = k.view(n_tokens, self.num_kv_heads, self.head_dim).contiguous()
+        q = q.view(n_tokens, self.num_heads, self.head_dim)
+        k = k.view(n_tokens, self.num_kv_heads, self.head_dim)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +2/-2; `vllm/model_executor/models/lfm2_moe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44941 - [MoE Refactor] Rename FusedMoE to FusedMoEFactory

- 链接: https://github.com/vllm-project/vllm/pull/44941
- 状态/时间: merged / 2026-07-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `6e311c6e2014`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 80 个文件，+243/-234，可读 patch 1837 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +4/-2 (6 lines); hunks: -15,7 +15,9; -143,7 +145,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +4/-2 (6 lines); hunks: -15,7 +15,9; -143,7 +145,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -15,7 +15,9 @@
-from vllm.model_executor.layers.fused_moe import FusedMoE
+from vllm.model_executor.layers.fused_moe import (
+    FusedMoEFactory,
+)
@@ -143,7 +145,7 @@ def __init__(
-        self.experts = FusedMoE(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51495 - [Bugfix] Fix LFM2 ShortConv prefix breaking quant ignore list

- 链接: https://github.com/vllm-project/vllm/pull/51495
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `0fe9a916e88e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +1/-1 (2 lines); hunks: -258,7 +258,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -354,7 +354,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +1/-1 (2 lines); hunks: -258,7 +258,7 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -354,7 +354,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -258,7 +258,7 @@ def __init__(
-            prefix=f"{prefix}.conv",
+            prefix=f"{prefix}.short_conv",
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -354,7 +354,7 @@ def __init__(
-            prefix=f"{prefix}.conv",
+            prefix=f"{prefix}.short_conv",
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +1/-1; `vllm/model_executor/models/lfm2_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48171 - [Bugfix] Fix lfm2 tool parser dropping calls with brackets or newline…

- 链接: https://github.com/vllm-project/vllm/pull/48171
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/tool_parsers/lfm2_tool_parser.py`；关联提交 `7303c66f68ea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+1186/-24，可读 patch 1368 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +198/-0 (198 lines); hunks: -54,6 +54,34; -74,6 +102,29; symbols: test_no_tool_call, test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token，涉及 `test_no_tool_call, test_tool_call, test_empty_tool_call_block`；`vllm/tool_parsers/lfm2_tool_parser.py` modified +99/-7 (106 lines); hunks: -2,6 +2,7; -24,8 +25,14; symbols: current_tool_index, _restore_reserved, _strip_echo, extract_tool_calls，涉及 `current_tool_index, _restore_reserved, _strip_echo`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_lfm2_tool_parser.py` modified +198/-0 (198 lines); hunks: -54,6 +54,34; -74,6 +102,29; symbols: test_no_tool_call, test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token
  - `vllm/tool_parsers/lfm2_tool_parser.py` modified +99/-7 (106 lines); hunks: -2,6 +2,7; -24,8 +25,14; symbols: current_tool_index, _restore_reserved, _strip_echo, extract_tool_calls
- 关键代码摘录:

```diff
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -54,6 +54,34 @@
+SET_ARG_FUNCTION_OUTPUT = "label(tags={'urgent', 'bug'})"
+SET_ARG_FUNCTION_CALL = FunctionCall(
+    name="label",
+    arguments='{"tags": ["urgent", "bug"]}',
+)
+LEADING_ZERO_FUNCTION_OUTPUT = "set_date(month=07, day=05)"
diff -- vllm/tool_parsers/lfm2_tool_parser.py
@@ -2,6 +2,7 @@
+import json
@@ -24,8 +25,14 @@
+    contains_broken_string_literal,
+    escape_ctrl_chars_in_strings,
+    escape_nested_quotes_in_strings,
+    normalize_leading_zero_ints,
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +198/-0
  - runtime: `vllm/tool_parsers/lfm2_tool_parser.py` modified +99/-7
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51838 - [Refactor] Delete dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/51838
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `fd04edef3e62`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+34/-223，可读 patch 593 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +0/-6 (6 lines); hunks: -106,7 +106,6 @@ def __init__(; -126,11 +125,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +0/-6 (6 lines); hunks: -106,7 +106,6 @@ def __init__(; -126,11 +125,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -106,7 +106,6 @@ def __init__(
-        self.ep_rank = get_ep_group().rank_in_group
@@ -126,11 +125,6 @@ def __init__(
-        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
-        self.physical_expert_end = (
-            self.physical_expert_start + self.n_local_physical_experts
-        )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +0/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51665 - Fix weight tying

- 链接: https://github.com/vllm-project/vllm/pull/51665
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `f0c14b4f776b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 70 个文件，+526/-238，可读 patch 1287 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +1/-4 (5 lines); hunks: -508,8 +508,5 @@ def compute_logits(self, hidden_states: torch.Tensor) -> tor...; symbols: compute_logits, load_weights，涉及 `compute_logits, load_weights`；`vllm/model_executor/models/lfm2_moe.py` modified +1/-4 (5 lines); hunks: -671,8 +671,5 @@ def compute_logits(self, hidden_states: torch.Tensor) -> tor...; symbols: compute_logits, load_weights，涉及 `compute_logits, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +1/-4 (5 lines); hunks: -508,8 +508,5 @@ def compute_logits(self, hidden_states: torch.Tensor) -> tor...; symbols: compute_logits, load_weights
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-4 (5 lines); hunks: -671,8 +671,5 @@ def compute_logits(self, hidden_states: torch.Tensor) -> tor...; symbols: compute_logits, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -508,8 +508,5 @@ def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        loader = AutoWeightsLoader(
-            self,
-            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
-        )
+        loader = AutoWeightsLoader(self)
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -671,8 +671,5 @@ def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        loader = AutoWeightsLoader(
-            self,
-            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
-        )
+        loader = AutoWeightsLoader(self)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +1/-4; `vllm/model_executor/models/lfm2_moe.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51498 - [Model] Add tower and connector LoRA support for LFM2-VL

- 链接: https://github.com/vllm-project/vllm/pull/51498
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `df1376907b16`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+22/-5，可读 patch 67 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +17/-2 (19 lines); hunks: -22,6 +22,7; -499,16 +500,20 @@ def __init__(; symbols: __init__, forward, get_mm_mapping, get_num_mm_encoder_tokens，涉及 `__init__, forward, get_mm_mapping`；`vllm/model_executor/models/lfm2_siglip2.py` modified +5/-3 (8 lines); hunks: -20,6 +20,7; -37,9 +38,10 @@ def __init__(self, config: Siglip2VisionConfig):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +17/-2 (19 lines); hunks: -22,6 +22,7; -499,16 +500,20 @@ def __init__(; symbols: __init__, forward, get_mm_mapping, get_num_mm_encoder_tokens
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-3 (8 lines); hunks: -20,6 +20,7; -37,9 +38,10 @@ def __init__(self, config: Siglip2VisionConfig):; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -22,6 +22,7 @@
+from vllm.model_executor.layers.linear import ReplicatedLinear
@@ -499,16 +500,20 @@ def __init__(
-        self.linear_1 = nn.Linear(
+        self.linear_1 = ReplicatedLinear(
+            prefix=maybe_prefix(prefix, "linear_1"),
+            return_bias=False,
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -20,6 +20,7 @@
+    ReplicatedLinear,
@@ -37,9 +38,10 @@ def __init__(self, config: Siglip2VisionConfig):
-        self.patch_embedding = nn.Linear(
-            in_features=config.num_channels * self.patch_size * self.patch_size,
-            out_features=self.embed_dim,
+        self.patch_embedding = ReplicatedLinear(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +17/-2; `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`, `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53106 - Reduce `AutoWeightsLoader` kwargs

- 链接: https://github.com/vllm-project/vllm/pull/53106
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `1fe3a1571ac6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 84 个文件，+578/-569，可读 patch 2465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-4 (9 lines); hunks: -484,6 +484,10 @@ def __init__(; -510,10 +514,7 @@ def forward(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-4 (9 lines); hunks: -484,6 +484,10 @@ def __init__(; -510,10 +514,7 @@ def forward(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -484,6 +484,10 @@ def __init__(
+        if self.vision_model.post_layernorm is None:
+            self.hf_to_vllm_mapper = self.hf_to_vllm_mapper | WeightsMapper(
+                orig_to_new_prefix={"vision_model.post_layernorm.": None}
+            )
@@ -510,10 +514,7 @@ def forward(
-        skip_prefixes = []
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +5/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53093 - [MM] Remove text components from ProcessorInputs

- 链接: https://github.com/vllm-project/vllm/pull/53093
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `b00f475f09b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 92 个文件，+220/-806，可读 patch 2780 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +0/-2 (2 lines); hunks: -397,7 +397,6 @@ def _call_hf_processor(; -411,7 +410,6 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +0/-2 (2 lines); hunks: -397,7 +397,6 @@ def _call_hf_processor(; -411,7 +410,6 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -397,7 +397,6 @@ def _call_hf_processor(
-        tok_kwargs: Mapping[str, object],
@@ -411,7 +410,6 @@ def _call_hf_processor(
-            tok_kwargs,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53275
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `0b19ebcacd0e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 90 个文件，+1810/-1668，可读 patch 5614 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +13/-20 (33 lines); hunks: -393,45 +393,38 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, Lfm2VLMultiModalProcessor, _call_hf_processor, _get_hf_processor_text，涉及 `get_dummy_mm_data, Lfm2VLMultiModalProcessor, _call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +13/-20 (33 lines); hunks: -393,45 +393,38 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, Lfm2VLMultiModalProcessor, _call_hf_processor, _get_hf_processor_text
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -393,45 +393,38 @@ def get_dummy_mm_data(
-    def _call_hf_processor(
+    def _get_hf_processor_text(self, mm_counts: Mapping[str, int]) -> str:
+        return self.dummy_inputs.get_dummy_text(mm_counts)
+    def _postprocess_hf_mm_data(
-        prompt: str,
-        mm_kwargs: Mapping[str, object],
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +13/-20
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53372 - [MM] Simplify prompt updates: replace `PromptSeq` with `list[int]`

- 链接: https://github.com/vllm-project/vllm/pull/53372
- 状态/时间: merged / 2026-08-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `ebcd60646741`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+830/-854，可读 patch 3481 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +10/-5 (15 lines); hunks: -42,6 +42,7; -448,7 +449,8 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_image_replacement_lfm2vl，涉及 `_get_prompt_updates, get_image_replacement_lfm2vl`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +10/-5 (15 lines); hunks: -42,6 +42,7; -448,7 +449,8 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_image_replacement_lfm2vl
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -42,6 +42,7 @@
+    cached_encode,
@@ -448,7 +449,8 @@ def _get_prompt_updates(
-        image_token = hf_processor.image_token
+        image_token_id = hf_processor.image_token_id
+        tokenizer = self.info.get_tokenizer()
@@ -463,15 +465,18 @@ def get_image_replacement_lfm2vl(item_idx: int):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +10/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53519 - [Bugfix][LoRA] Restore tower and connector LoRA support for LFM2-VL

- 链接: https://github.com/vllm-project/vllm/pull/53519
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `7b7e5cbfcd99`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -612,6 +612,7 @@ class Lfm2VLForConditionalGeneration(; symbols: Lfm2VLForConditionalGeneration，涉及 `Lfm2VLForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -612,6 +612,7 @@ class Lfm2VLForConditionalGeneration(; symbols: Lfm2VLForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -612,6 +612,7 @@ class Lfm2VLForConditionalGeneration(
+    supports_tower_connector_lora = True
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54492 - [Frontend] Move engine/protocol.py out openai folder

- 链接: https://github.com/vllm-project/vllm/pull/54492
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/tool_parsers/lfm2_tool_parser.py`；关联提交 `eeb549a74dbf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 194 个文件，+550/-585，可读 patch 3199 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/tool_parsers/lfm2_tool_parser.py` modified +4/-4 (8 lines); hunks: -8,13 +8,13；`tests/tool_parsers/test_lfm2_tool_parser.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7。
- 代码 diff 细节:
  - `vllm/tool_parsers/lfm2_tool_parser.py` modified +4/-4 (8 lines); hunks: -8,13 +8,13
  - `tests/tool_parsers/test_lfm2_tool_parser.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7
- 关键代码摘录:

```diff
diff -- vllm/tool_parsers/lfm2_tool_parser.py
@@ -8,13 +8,13 @@
-from vllm.entrypoints.openai.chat_completion.protocol import (
-    ChatCompletionRequest,
-)
-from vllm.entrypoints.openai.engine.protocol import (
+from vllm.entrypoints.generate.base.protocol import (
+from vllm.entrypoints.openai.chat_completion.protocol import (
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -10,7 +10,7 @@
-from vllm.entrypoints.openai.engine.protocol import FunctionCall
+from vllm.entrypoints.generate.base.protocol import FunctionCall
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/tool_parsers/lfm2_tool_parser.py` modified +4/-4
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54177 - [Mypy] Fix mypy typing for L models

- 链接: https://github.com/vllm-project/vllm/pull/54177
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `c615b1fd67f5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+255/-89，可读 patch 901 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +21/-0 (21 lines); hunks: -3,6 +3,7; -17,6 +18,7; symbols: _get_image_feature_grid_size, get_num_image_tokens, __init__, _get_lfm2vl_min_image_tokens，涉及 `_get_image_feature_grid_size, get_num_image_tokens, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +21/-0 (21 lines); hunks: -3,6 +3,7; -17,6 +18,7; symbols: _get_image_feature_grid_size, get_num_image_tokens, __init__, _get_lfm2vl_min_image_tokens
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -3,6 +3,7 @@
+import typing
@@ -17,6 +18,7 @@
+from typing_extensions import Buffer
@@ -229,6 +231,13 @@ def _get_image_feature_grid_size(
+        assert isinstance(downsample_factor, int)
+        assert isinstance(encoder_patch_size, int)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +21/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42785 - [MM][CG] Enable encoder CUDA Graph for MiniCPM-V

- 链接: https://github.com/vllm-project/vllm/pull/42785
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `442d36031ce7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+843/-103，可读 patch 1555 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +2/-1 (3 lines); hunks: -4,7 +4,7; -1146,6 +1146,7 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: prepare_encoder_cudagraph_capture_inputs，涉及 `prepare_encoder_cudagraph_capture_inputs`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +2/-1 (3 lines); hunks: -4,7 +4,7; -1146,6 +1146,7 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: prepare_encoder_cudagraph_capture_inputs
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -4,7 +4,7 @@
-from collections.abc import Iterable, Mapping, Sequence
+from collections.abc import Hashable, Iterable, Mapping, Sequence
@@ -1146,6 +1146,7 @@ def prepare_encoder_cudagraph_capture_inputs(
+        axis_keys: tuple[Hashable, ...] | None = None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55071 - [LoRA][Refactor] Unify multimodal LoRA token count hooks

- 链接: https://github.com/vllm-project/vllm/pull/55071
- 状态/时间: merged / 2026-09-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `9d4d9aa5bced`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+279/-298，可读 patch 959 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +10/-8 (18 lines); hunks: -35,6 +35,7; -1284,12 +1285,13 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_num_mm_encoder_tokens, get_num_mm_connector_tokens, get_mm_lora_token_counts，涉及 `get_mm_mapping, get_num_mm_encoder_tokens, get_num_mm_connector_tokens`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +10/-8 (18 lines); hunks: -35,6 +35,7; -1284,12 +1285,13 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: get_mm_mapping, get_num_mm_encoder_tokens, get_num_mm_connector_tokens, get_mm_lora_token_counts
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -35,6 +35,7 @@
+    MultiModalKwargsItem,
@@ -1284,12 +1285,13 @@ def get_mm_mapping(self) -> MultiModelKeys:
-    def get_num_mm_encoder_tokens(self, num_image_tokens: int) -> int:
-        downsample_factor = self.config.downsample_factor
-        return num_image_tokens * downsample_factor**2
-    def get_num_mm_connector_tokens(self, num_vision_tokens: int) -> int:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +10/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- 链接: https://github.com/vllm-project/vllm/pull/52136
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`, `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py` 等 6 个文件；关联提交 `8c1557a79c53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2002 个文件，+15050/-14295，可读 patch 84301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_siglip2.py` modified +18/-11 (29 lines); hunks: -1,7 +1,8; -61,6 +62,7 @@ def forward(; symbols: forward, resize_positional_embeddings_packed, Siglip2Attention, __init__，涉及 `forward, resize_positional_embeddings_packed, Siglip2Attention`；`tests/tool_parsers/test_lfm2_tool_parser.py` modified +18/-9 (27 lines); hunks: -416,7 +416,8 @@ def test_tool_call(; -436,7 +437,8 @@ def test_whitespace_after_start_token(lfm2_tokenizer: Tokeni...; symbols: test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token, test_streaming_full_block_and_trailing_in_single_delta，涉及 `test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token`；`vllm/model_executor/models/lfm2_vl.py` modified +8/-9 (17 lines); hunks: -81,12 +81,11 @@ def _pad_cumulative_seqlens_buffer(; -538,6 +537,7 @@ def forward(; symbols: _pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, forward, get_mamba_state_shape_from_config，涉及 `_pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, forward`；`vllm/transformers_utils/configs/lfm2_moe.py` modified +4/-3 (7 lines); hunks: -6,8 +6,7; -85,7 +84,9 @@ class Lfm2MoeConfig(PretrainedConfig):; symbols: Lfm2MoeConfig, to，涉及 `Lfm2MoeConfig, to`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +18/-11 (29 lines); hunks: -1,7 +1,8; -61,6 +62,7 @@ def forward(; symbols: forward, resize_positional_embeddings_packed, Siglip2Attention, __init__
  - `tests/tool_parsers/test_lfm2_tool_parser.py` modified +18/-9 (27 lines); hunks: -416,7 +416,8 @@ def test_tool_call(; -436,7 +437,8 @@ def test_whitespace_after_start_token(lfm2_tokenizer: Tokeni...; symbols: test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token, test_streaming_full_block_and_trailing_in_single_delta
  - `vllm/model_executor/models/lfm2_vl.py` modified +8/-9 (17 lines); hunks: -81,12 +81,11 @@ def _pad_cumulative_seqlens_buffer(; -538,6 +537,7 @@ def forward(; symbols: _pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, forward, get_mamba_state_shape_from_config
  - `vllm/transformers_utils/configs/lfm2_moe.py` modified +4/-3 (7 lines); hunks: -6,8 +6,7; -85,7 +84,9 @@ class Lfm2MoeConfig(PretrainedConfig):; symbols: Lfm2MoeConfig, to
  - `vllm/tool_parsers/lfm2_tool_parser.py` modified +3/-3 (6 lines); hunks: -42,8 +42,7; -115,7 +114,8 @@ def _strip_echo(raw_after: str) -> str:; symbols: Lfm2ToolParser, _strip_echo
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -1,7 +1,8 @@
-within a vision language model."""
+within a vision language model.
+"""
@@ -61,6 +62,7 @@ def forward(
@@ -113,6 +115,7 @@ def resize_positional_embeddings_packed(
@@ -155,7 +158,7 @@ def resize_positional_embeddings_packed(
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -416,7 +416,8 @@ def test_tool_call(
-    run_tool_extraction asserts)."""
+    run_tool_extraction asserts).
+    """
@@ -436,7 +437,8 @@ def test_whitespace_after_start_token(lfm2_tokenizer: TokenizerLike):
-    stripped it and succeeded)."""
+    stripped it and succeeded).
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -81,12 +81,11 @@ def _pad_cumulative_seqlens_buffer(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +18/-11; `vllm/model_executor/models/lfm2_vl.py` modified +8/-9; `vllm/transformers_utils/configs/lfm2_moe.py` modified +4/-3; `vllm/tool_parsers/lfm2_tool_parser.py` modified +3/-3; `vllm/model_executor/models/lfm2.py` modified +1/-0; `vllm/model_executor/models/lfm2_moe.py` modified +1/-0
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +18/-9
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53610
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `0b9e018fb941`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 74 个文件，+1056/-1331，可读 patch 4358 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -406,7 +406,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, Lfm2VLMultiModalProcessor, _get_hf_processor_text, _get_hf_mm_text，涉及 `get_dummy_mm_data, Lfm2VLMultiModalProcessor, _get_hf_processor_text`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -406,7 +406,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, Lfm2VLMultiModalProcessor, _get_hf_processor_text, _get_hf_mm_text
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -406,7 +406,7 @@ def get_dummy_mm_data(
-    def _get_hf_processor_text(self, mm_counts: Mapping[str, int]) -> str:
+    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57212 - [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings

- 链接: https://github.com/vllm-project/vllm/pull/57212
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/tool_parsers/lfm2_tool_parser.py`；关联提交 `651a88c09ac6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 693 个文件，+2088/-4171，可读 patch 20776 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +9/-18 (27 lines); hunks: -416,8 +416,7 @@ def test_tool_call(; -437,8 +436,7 @@ def test_whitespace_after_start_token(lfm2_tokenizer: Tokeni...; symbols: test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token, test_streaming_full_block_and_trailing_in_single_delta，涉及 `test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token`；`vllm/model_executor/models/lfm2_siglip2.py` modified +1/-2 (3 lines); hunks: -1,8 +1,7；`vllm/tool_parsers/lfm2_tool_parser.py` modified +1/-2 (3 lines); hunks: -114,8 +114,7 @@ def _strip_echo(raw_after: str) -> str:; symbols: _strip_echo，涉及 `_strip_echo`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_lfm2_tool_parser.py` modified +9/-18 (27 lines); hunks: -416,8 +416,7 @@ def test_tool_call(; -437,8 +436,7 @@ def test_whitespace_after_start_token(lfm2_tokenizer: Tokeni...; symbols: test_tool_call, test_empty_tool_call_block, test_whitespace_after_start_token, test_streaming_full_block_and_trailing_in_single_delta
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +1/-2 (3 lines); hunks: -1,8 +1,7
  - `vllm/tool_parsers/lfm2_tool_parser.py` modified +1/-2 (3 lines); hunks: -114,8 +114,7 @@ def _strip_echo(raw_after: str) -> str:; symbols: _strip_echo
- 关键代码摘录:

```diff
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -416,8 +416,7 @@ def test_tool_call(
-    run_tool_extraction asserts).
-    """
+    run_tool_extraction asserts)."""
@@ -437,8 +436,7 @@ def test_whitespace_after_start_token(lfm2_tokenizer: TokenizerLike):
-    stripped it and succeeded).
-    """
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -1,8 +1,7 @@
-within a vision language model.
-"""
+within a vision language model."""
diff -- vllm/tool_parsers/lfm2_tool_parser.py
@@ -114,8 +114,7 @@ def _strip_echo(raw_after: str) -> str:
-        through the last such orphan is model garbage, not user content.
-        """
+        through the last such orphan is model garbage, not user content."""
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +9/-18
  - runtime: `vllm/model_executor/models/lfm2_siglip2.py` modified +1/-2; `vllm/tool_parsers/lfm2_tool_parser.py` modified +1/-2
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57576 - [Multimodal] Type dummy options per modality

- 链接: https://github.com/vllm-project/vllm/pull/57576
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `8a5cf5438728`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 93 个文件，+461/-720，可读 patch 3441 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +4/-8 (12 lines); hunks: -21,7 +21,7; -387,20 +387,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +4/-8 (12 lines); hunks: -21,7 +21,7; -387,20 +387,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -21,7 +21,7 @@
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import MultiModalDummyOptions
@@ -387,20 +387,16 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions],
+        mm_options: MultiModalDummyOptions,
-        num_images = mm_counts.get("image", 0)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +4/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58234 - [MoE] Use GateLinear for all MoE models

- 链接: https://github.com/vllm-project/vllm/pull/58234
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `de6674b0023b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+221/-225，可读 patch 1257 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_moe.py` modified +2/-3 (5 lines); hunks: -17,12 +17,12; -125,10 +125,9 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_moe.py` modified +2/-3 (5 lines); hunks: -17,12 +17,12; -125,10 +125,9 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -17,12 +17,12 @@
+    GateLinear,
-    ReplicatedLinear,
@@ -125,10 +125,9 @@ def __init__(
-        self.gate = ReplicatedLinear(
+        self.gate = GateLinear(
-            bias=False,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_moe.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58550 - [Chore] Use Transformers v5 names and drop redundant processor `use_fast`

- 链接: https://github.com/vllm-project/vllm/pull/58550
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `d881812500b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 218 个文件，+869/-813，可读 patch 6698 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +5/-5 (10 lines); hunks: -13,8 +13,8; -104,7 +104,7 @@ def get_hf_config(self):; symbols: get_hf_config, get_hf_processor, get_image_processor, get_default_tok_params，涉及 `get_hf_config, get_hf_processor, get_image_processor`；`vllm/model_executor/models/lfm2_siglip2.py` modified +1/-1 (2 lines); hunks: -334,7 +334,7 @@ class Siglip2Encoder(nn.Module):; symbols: Siglip2Encoder，涉及 `Siglip2Encoder`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +5/-5 (10 lines); hunks: -13,8 +13,8; -104,7 +104,7 @@ def get_hf_config(self):; symbols: get_hf_config, get_hf_processor, get_image_processor, get_default_tok_params
  - `vllm/model_executor/models/lfm2_siglip2.py` modified +1/-1 (2 lines); hunks: -334,7 +334,7 @@ class Siglip2Encoder(nn.Module):; symbols: Siglip2Encoder
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -13,8 +13,8 @@
-from transformers.models.lfm2_vl.image_processing_lfm2_vl_fast import (
-    Lfm2VlImageProcessorFast,
+from transformers.models.lfm2_vl.image_processing_lfm2_vl import (
+    Lfm2VlImageProcessor,
@@ -104,7 +104,7 @@ def get_hf_config(self):
-    def get_image_processor(self, **kwargs: object) -> Lfm2VlImageProcessorFast:
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -334,7 +334,7 @@ class Siglip2Encoder(nn.Module):
-        config: PretrainedConfig
+        config: PreTrainedConfig
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +5/-5; `vllm/model_executor/models/lfm2_siglip2.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`, `vllm/model_executor/models/lfm2_siglip2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58997 - [Core] Remove deprecated mamba_cache_mode "all"

- 链接: https://github.com/vllm-project/vllm/pull/58997
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；关联提交 `cb6458c5ce61`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+201/-1476，可读 patch 2589 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +0/-7 (7 lines); hunks: -458,13 +458,6 @@ def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyF...; symbols: get_mamba_state_copy_func, __init__，涉及 `get_mamba_state_copy_func, __init__`；`vllm/model_executor/models/lfm2_moe.py` modified +0/-7 (7 lines); hunks: -573,13 +573,6 @@ def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyF...; symbols: get_mamba_state_copy_func, __init__，涉及 `get_mamba_state_copy_func, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +0/-7 (7 lines); hunks: -458,13 +458,6 @@ def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyF...; symbols: get_mamba_state_copy_func, __init__
  - `vllm/model_executor/models/lfm2_moe.py` modified +0/-7 (7 lines); hunks: -573,13 +573,6 @@ def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyF...; symbols: get_mamba_state_copy_func, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -458,13 +458,6 @@ def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc]:
-        cache_config = vllm_config.cache_config
-        if cache_config.mamba_cache_mode == "all":
-            raise NotImplementedError(
-                "Lfm2 currently does not support 'all' prefix caching, "
-                "please use '--mamba-cache-mode=align' instead"
-            )
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -573,13 +573,6 @@ def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc]:
-        cache_config = vllm_config.cache_config
-        if cache_config.mamba_cache_mode == "all":
-            raise NotImplementedError(
-                "Lfm2Moe currently does not support 'all' prefix caching, "
-                "please use '--mamba-cache-mode=align' instead"
-            )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +0/-7; `vllm/model_executor/models/lfm2_moe.py` modified +0/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #60623 - [Chore] Remove vendored code made redundant by Transformers 5.16.1

- 链接: https://github.com/vllm-project/vllm/pull/60623
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_moe.py`；关联提交 `2c99ee933382`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 76 个文件，+719/-3268，可读 patch 5165 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/transformers_utils/configs/lfm2_moe.py` removed +0/-164 (164 lines); hunks: -1,164 +0,0; symbols: Lfm2MoeConfig, to, __init__，涉及 `Lfm2MoeConfig, to, __init__`；`vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -5,6 +5,7; -40,7 +41,6。
- 代码 diff 细节:
  - `vllm/transformers_utils/configs/lfm2_moe.py` removed +0/-164 (164 lines); hunks: -1,164 +0,0; symbols: Lfm2MoeConfig, to, __init__
  - `vllm/model_executor/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -5,6 +5,7; -40,7 +41,6
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/configs/lfm2_moe.py
@@ -1,164 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-from typing import Any
-from transformers.configuration_utils import PreTrainedConfig
-class Lfm2MoeConfig(PreTrainedConfig):
-    r"""This is the configuration class to store the configuration of a [`Lfm2MoeModel`]. It is used to instantiate a LFM2 Moe
diff -- vllm/model_executor/models/lfm2_moe.py
@@ -5,6 +5,7 @@
+from transformers import Lfm2MoeConfig
@@ -40,7 +41,6 @@
-from vllm.transformers_utils.configs.lfm2_moe import Lfm2MoeConfig
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/transformers_utils/configs/lfm2_moe.py` removed +0/-164; `vllm/model_executor/models/lfm2_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/transformers_utils/configs/lfm2_moe.py`, `vllm/model_executor/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #61302 - [Doc] Host model recipes in recipes/

- 链接: https://github.com/vllm-project/vllm/pull/61302
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/LiquidAI/LFM2.5-1.2B-Base.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` 等 10 个文件；关联提交 `b51564864122`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 193 个文件，+44859/-6，可读 patch 45089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/LiquidAI/LFM2.5-8B-A1B.yaml` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: quality，涉及 `quality`；`recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml` added +186/-0 (186 lines); hunks: -0,0 +1,186；`recipes/models/LiquidAI/LFM2.5-230M.yaml` added +184/-0 (184 lines); hunks: -0,0 +1,184；`recipes/models/LiquidAI/LFM2.5-350M.yaml` added +181/-0 (181 lines); hunks: -0,0 +1,181。
- 代码 diff 细节:
  - `recipes/models/LiquidAI/LFM2.5-8B-A1B.yaml` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: quality
  - `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml` added +186/-0 (186 lines); hunks: -0,0 +1,186
  - `recipes/models/LiquidAI/LFM2.5-230M.yaml` added +184/-0 (184 lines); hunks: -0,0 +1,184
  - `recipes/models/LiquidAI/LFM2.5-350M.yaml` added +181/-0 (181 lines); hunks: -0,0 +1,181
  - `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` added +180/-0 (180 lines); hunks: -0,0 +1,180; symbols: while
- 关键代码摘录:

```diff
diff -- recipes/models/LiquidAI/LFM2.5-8B-A1B.yaml
@@ -0,0 +1,189 @@
+meta:
+  title: "LFM2.5 8B A1B"
+  slug: "lfm2.5-8b-a1b"
+  provider: "LiquidAI"
+  description: "Liquid AI's 8B mixture-of-experts model (~1B active) on the LFM2 hybrid conv+attention backbone, with <think> reasoning and tool calling at ~1B decode cost."
+  date_added: 2026-06-25
diff -- recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml
@@ -0,0 +1,186 @@
+meta:
+  title: "LFM2.5 1.2B Instruct"
+  slug: "lfm2.5-1.2b-instruct"
+  provider: "LiquidAI"
+  description: "Liquid AI's 1.2B instruction-tuned model on the LFM2 hybrid conv+attention backbone, with tool calling and a 32K context window on a single small GPU."
+  date_added: 2026-06-25
diff -- recipes/models/LiquidAI/LFM2.5-230M.yaml
@@ -0,0 +1,184 @@
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/LiquidAI/LFM2.5-8B-A1B.yaml` added +189/-0; `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml` added +186/-0; `recipes/models/LiquidAI/LFM2.5-230M.yaml` added +184/-0; `recipes/models/LiquidAI/LFM2.5-350M.yaml` added +181/-0; `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` added +180/-0; `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml` added +158/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/LiquidAI/LFM2.5-8B-A1B.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml`, `recipes/models/LiquidAI/LFM2.5-230M.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #62622 - [Model][ROCm] Add Muse Spark Open support on ROCm

- 链接: https://github.com/vllm-project/vllm/pull/62622
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`；关联提交 `6ab6bff1b6c7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 91 个文件，+12799/-234，可读 patch 14112 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +18/-3 (21 lines); hunks: -634,15 +634,30 @@ def test_adjust_request_disables_skip_special_tokens(; symbols: test_adjust_request_disables_skip_special_tokens，涉及 `test_adjust_request_disables_skip_special_tokens`；`vllm/models/muse_spark/amd/model.py` added +1164/-0 (1164 lines); hunks: -0,0 +1,1164; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod, apply，涉及 `_supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod`；`rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0 (946 lines); hunks: -0,0 +1,946；`vllm/models/muse_spark/common/processor.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: PreprocessConfig, token_patch_height, token_patch_width, NativeVariableSizeImageTransformError，涉及 `PreprocessConfig, token_patch_height, token_patch_width`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_lfm2_tool_parser.py` modified +18/-3 (21 lines); hunks: -634,15 +634,30 @@ def test_adjust_request_disables_skip_special_tokens(; symbols: test_adjust_request_disables_skip_special_tokens
  - `vllm/models/muse_spark/amd/model.py` added +1164/-0 (1164 lines); hunks: -0,0 +1,1164; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod, apply
  - `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0 (946 lines); hunks: -0,0 +1,946
  - `vllm/models/muse_spark/common/processor.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: PreprocessConfig, token_patch_height, token_patch_width, NativeVariableSizeImageTransformError
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` added +826/-0 (826 lines); hunks: -0,0 +1,826; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment, validate_fp8_deployment
- 关键代码摘录:

```diff
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -634,15 +634,30 @@ def test_adjust_request_disables_skip_special_tokens(
-    assert request_with_tools.skip_special_tokens is True
+    assert (
+        request_with_tools.to_sampling_params(
+            1, default_sampling_params={}
+        ).skip_special_tokens
+        is True
diff -- vllm/models/muse_spark/amd/model.py
@@ -0,0 +1,1164 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MuseSpark1x text model for AMD ROCm GPUs."""
+import functools
+import math
+from collections.abc import Iterable
diff -- rust/src/chat/src/multimodal/models/muse_spark/processor.rs
@@ -0,0 +1,946 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +18/-3
  - runtime: `vllm/models/muse_spark/amd/model.py` added +1164/-0; `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0; `vllm/models/muse_spark/common/processor.py` added +899/-0; `vllm/models/muse_spark/amd/muse_moe_runner.py` added +826/-0; `vllm/models/muse_spark/common/vision.py` added +783/-0; `rust/src/chat/src/multimodal/models/muse_spark.rs` added +624/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #62201 - [Model] Add native support for Lfm2BidirectionalModel

- 链接: https://github.com/vllm-project/vllm/pull/62201
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2.py`；关联提交 `0abec7309ecf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+231/-17，可读 patch 396 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2.py` modified +142/-17 (159 lines); hunks: -1,19 +1,25; -26,6 +32,7; symbols: Lfm2MLP, __init__，涉及 `Lfm2MLP, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2.py` modified +142/-17 (159 lines); hunks: -1,19 +1,25; -26,6 +32,7; symbols: Lfm2MLP, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2.py
@@ -1,19 +1,25 @@
+import os
+import torch.nn.functional as F
+import vllm.envs as envs
+from vllm.forward_context import get_forward_context
+from vllm.logger import init_logger
-from vllm.model_executor.layers.attention import Attention
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2.py` modified +142/-17
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65826 - [Model] Add LFM3-Text

- 链接: https://github.com/vllm-project/vllm/pull/65826
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_lfm3.py`, `vllm/model_executor/models/lfm3.py`, `vllm/transformers_utils/configs/lfm3.py`；关联提交 `c96e5f60bbdd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+838/-4，可读 patch 1003 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: get_rotary_embedding, Lfm3MLP, __init__, forward，涉及 `get_rotary_embedding, Lfm3MLP, __init__`；`vllm/transformers_utils/configs/lfm3.py` added +96/-0 (96 lines); hunks: -0,0 +1,96; symbols: Lfm3Config, __init__，涉及 `Lfm3Config, __init__`；`tests/model_executor/test_lfm3.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: cpu_vllm_config, _reference_rope, test_hub_config, test_rotary_embedding_matches_hub，涉及 `cpu_vllm_config, _reference_rope, test_hub_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: get_rotary_embedding, Lfm3MLP, __init__, forward
  - `vllm/transformers_utils/configs/lfm3.py` added +96/-0 (96 lines); hunks: -0,0 +1,96; symbols: Lfm3Config, __init__
  - `tests/model_executor/test_lfm3.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: cpu_vllm_config, _reference_rope, test_hub_config, test_rotary_embedding_matches_hub
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3.py
@@ -0,0 +1,457 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only LFM3 model compatible with HuggingFace weights."""
+from collections.abc import Iterable
+from itertools import islice
+import torch
diff -- vllm/transformers_utils/configs/lfm3.py
@@ -0,0 +1,96 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import Any
+from transformers.configuration_utils import PreTrainedConfig
+class Lfm3Config(PreTrainedConfig):
+    model_type = "lfm3"
diff -- tests/model_executor/test_lfm3.py
@@ -0,0 +1,89 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3.py` added +457/-0; `vllm/transformers_utils/configs/lfm3.py` added +96/-0
  - tests: `tests/model_executor/test_lfm3.py` added +89/-0
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_lfm3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65827 - [Model] Add LFM3-VL

- 链接: https://github.com/vllm-project/vllm/pull/65827
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_vl.py`, `vllm/transformers_utils/configs/lfm3_vl.py`, `vllm/transformers_utils/processors/lfm3_vl.py`；关联提交 `389975502844`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+723/-0，可读 patch 796 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_vl.py` added +560/-0 (560 lines); hunks: -0,0 +1,560; symbols: Lfm3VlVisionAttention, __init__, forward, Lfm3VlVisionConv2d，涉及 `Lfm3VlVisionAttention, __init__, forward`；`vllm/transformers_utils/configs/lfm3_vl.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: Lfm3VlVisionConfig, __init__, Lfm3VlConfig，涉及 `Lfm3VlVisionConfig, __init__, Lfm3VlConfig`；`vllm/transformers_utils/processors/lfm3_vl.py` added +49/-0 (49 lines); hunks: -0,0 +1,49; symbols: Lfm3VlProcessorKwargs, Lfm3VlProcessor, from_pretrained, _process_videos，涉及 `Lfm3VlProcessorKwargs, Lfm3VlProcessor, from_pretrained`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_vl.py` added +560/-0 (560 lines); hunks: -0,0 +1,560; symbols: Lfm3VlVisionAttention, __init__, forward, Lfm3VlVisionConv2d
  - `vllm/transformers_utils/configs/lfm3_vl.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: Lfm3VlVisionConfig, __init__, Lfm3VlConfig
  - `vllm/transformers_utils/processors/lfm3_vl.py` added +49/-0 (49 lines); hunks: -0,0 +1,49; symbols: Lfm3VlProcessorKwargs, Lfm3VlProcessor, from_pretrained, _process_videos
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_vl.py
@@ -0,0 +1,560 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only LFM3-VL model: images and videos in, text out."""
+from collections.abc import Iterable, Mapping
+import numpy as np
+import torch
diff -- vllm/transformers_utils/configs/lfm3_vl.py
@@ -0,0 +1,92 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import Any
+from transformers.configuration_utils import PreTrainedConfig
+from vllm.transformers_utils.configs.lfm3 import Lfm3Config
+class Lfm3VlVisionConfig(PreTrainedConfig):
diff -- vllm/transformers_utils/processors/lfm3_vl.py
@@ -0,0 +1,49 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_vl.py` added +560/-0; `vllm/transformers_utils/configs/lfm3_vl.py` added +92/-0; `vllm/transformers_utils/processors/lfm3_vl.py` added +49/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_vl.py`, `vllm/transformers_utils/configs/lfm3_vl.py`, `vllm/transformers_utils/processors/lfm3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65828 - [Model] Add LFM3-Audio

- 链接: https://github.com/vllm-project/vllm/pull/65828
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_lfm3_audio.py`, `vllm/model_executor/models/lfm3_audio.py`, `vllm/transformers_utils/configs/lfm3_audio.py`, `vllm/transformers_utils/processors/lfm3_audio.py`；关联提交 `11199bcb7872`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+743/-0，可读 patch 803 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_audio.py` added +411/-0 (411 lines); hunks: -0,0 +1,411; symbols: Lfm3AudioFeatureInputs, Lfm3AudioEmbeddingInputs, split_audio_features, suppress_speech_mode，涉及 `Lfm3AudioFeatureInputs, Lfm3AudioEmbeddingInputs, split_audio_features`；`vllm/transformers_utils/processors/lfm3_audio.py` added +148/-0 (148 lines); hunks: -0,0 +1,148; symbols: Lfm3AudioFeatureExtractor, __init__, num_frames, num_encoder_tokens，涉及 `Lfm3AudioFeatureExtractor, __init__, num_frames`；`tests/models/multimodal/processing/test_lfm3_audio.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: test_config_layouts, test_feature_extractor_lengths，涉及 `test_config_layouts, test_feature_extractor_lengths`；`vllm/transformers_utils/configs/lfm3_audio.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: _lfm2_config, Lfm3AudioEncoderConfig, __init__, Lfm3AudioConfig，涉及 `_lfm2_config, Lfm3AudioEncoderConfig, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_audio.py` added +411/-0 (411 lines); hunks: -0,0 +1,411; symbols: Lfm3AudioFeatureInputs, Lfm3AudioEmbeddingInputs, split_audio_features, suppress_speech_mode
  - `vllm/transformers_utils/processors/lfm3_audio.py` added +148/-0 (148 lines); hunks: -0,0 +1,148; symbols: Lfm3AudioFeatureExtractor, __init__, num_frames, num_encoder_tokens
  - `tests/models/multimodal/processing/test_lfm3_audio.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: test_config_layouts, test_feature_extractor_lengths
  - `vllm/transformers_utils/configs/lfm3_audio.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: _lfm2_config, Lfm3AudioEncoderConfig, __init__, Lfm3AudioConfig
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_audio.py
@@ -0,0 +1,411 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only LFM3-Audio model: speech in, text out.
+The speech output head (codebook embedding, depth decoder) is not served and its
+weights are skipped on load.
+"""
diff -- vllm/transformers_utils/processors/lfm3_audio.py
@@ -0,0 +1,148 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import numpy as np
+import torch
+from transformers import AutoTokenizer, BatchFeature
+from transformers.audio_utils import mel_filter_bank
diff -- tests/models/multimodal/processing/test_lfm3_audio.py
@@ -0,0 +1,89 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_audio.py` added +411/-0; `vllm/transformers_utils/processors/lfm3_audio.py` added +148/-0; `vllm/transformers_utils/configs/lfm3_audio.py` added +84/-0
  - tests: `tests/models/multimodal/processing/test_lfm3_audio.py` added +89/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_lfm3_audio.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- 链接: https://github.com/vllm-project/vllm/pull/64528
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`；关联提交 `690364833e80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 286 个文件，+1345/-954，可读 patch 5976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +5/-3 (8 lines); hunks: -456,9 +456,11 @@ def test_whitespace_after_start_token(lfm2_tokenizer: Token...; symbols: test_whitespace_after_start_token, test_streaming_tool_call_with_large_steps，涉及 `test_whitespace_after_start_token, test_streaming_tool_call_with_large_steps`；`vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21 (60 lines); hunks: -217,18 +217,22 @@ def is_shared_expert_quant_fse_compatible(; -351,17 +355,21 @@ def get_projection_quant_configs(layer_name: str) -> list[...; symbols: is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored，涉及 `is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored`；`vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19 (54 lines); hunks: -54,9 +54,11 @@ def is_supported(; -136,9 +138,11 @@ def is_supported(; symbols: is_supported, can_implement，涉及 `is_supported, can_implement`；`vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15 (42 lines); hunks: -61,12 +61,16 @@ def _make_top16_bf16_finalize_asm() -> str:; -80,11 +84,15 @@ def _make_top16_bf16_finalize_asm() -> str:; symbols: _make_top16_bf16_finalize_asm，涉及 `_make_top16_bf16_finalize_asm`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_lfm2_tool_parser.py` modified +5/-3 (8 lines); hunks: -456,9 +456,11 @@ def test_whitespace_after_start_token(lfm2_tokenizer: Token...; symbols: test_whitespace_after_start_token, test_streaming_tool_call_with_large_steps
  - `vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21 (60 lines); hunks: -217,18 +217,22 @@ def is_shared_expert_quant_fse_compatible(; -351,17 +355,21 @@ def get_projection_quant_configs(layer_name: str) -> list[...; symbols: is_shared_expert_quant_fse_compatible, get_projection_quant_configs, is_ignored
  - `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19 (54 lines); hunks: -54,9 +54,11 @@ def is_supported(; -136,9 +138,11 @@ def is_supported(; symbols: is_supported, can_implement
  - `vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15 (42 lines); hunks: -61,12 +61,16 @@ def _make_top16_bf16_finalize_asm() -> str:; -80,11 +84,15 @@ def _make_top16_bf16_finalize_asm() -> str:; symbols: _make_top16_bf16_finalize_asm
  - `vllm/model_executor/kernels/mhc/__init__.py` modified +16/-17 (33 lines); hunks: -1,36 +1,35
- 关键代码摘录:

```diff
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -456,9 +456,11 @@ def test_whitespace_after_start_token(lfm2_tokenizer: TokenizerLike):
-        f"{TOOL_CALL_START}[get_candidate_status(candidate_id='12345'), "
-        f"{PARAMETERLESS_FUNCTION_OUTPUT}, "
-        f"{EMPTY_LIST_FUNCTION_OUTPUT}]{TOOL_CALL_END}",
+        (
+            f"{TOOL_CALL_START}[get_candidate_status(candidate_id='12345'), "
+            f"{PARAMETERLESS_FUNCTION_OUTPUT}, "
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
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +5/-3
  - runtime: `vllm/model_executor/layers/quantization/utils/config_utils.py` modified +39/-21; `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` modified +35/-19; `vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py` modified +27/-15; `vllm/model_executor/kernels/mhc/__init__.py` modified +16/-17; `vllm/model_executor/kernels/linear/mixed_precision/exllama.py` modified +19/-11; `vllm/model_executor/kernels/linear/mixed_precision/cpu.py` modified +17/-9
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65158
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_parsers/test_lfm2_tool_parser.py`, `vllm/tool_parsers/lfm2_tool_parser.py`；关联提交 `9b9bd049a736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1847 个文件，+15690/-15306，可读 patch 84674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +2/-2 (4 lines); hunks: -596,7 +596,7 @@ def test_streaming_char_by_char_multi_dict_list(lfm2_tokeniz...; -611,7 +611,7 @@ def test_adjust_request_disables_skip_special_tokens(; symbols: test_streaming_char_by_char_multi_dict_list, test_streaming_dotted_name_in_single_delta, test_adjust_request_disables_skip_special_tokens，涉及 `test_streaming_char_by_char_multi_dict_list, test_streaming_dotted_name_in_single_delta, test_adjust_request_disables_skip_special_tokens`；`vllm/tool_parsers/lfm2_tool_parser.py` modified +1/-1 (2 lines); hunks: -102,7 +102,7 @@ def current_tool_index(self, value: int) -> None:; symbols: current_tool_index, _restore_reserved，涉及 `current_tool_index, _restore_reserved`。
- 代码 diff 细节:
  - `tests/tool_parsers/test_lfm2_tool_parser.py` modified +2/-2 (4 lines); hunks: -596,7 +596,7 @@ def test_streaming_char_by_char_multi_dict_list(lfm2_tokeniz...; -611,7 +611,7 @@ def test_adjust_request_disables_skip_special_tokens(; symbols: test_streaming_char_by_char_multi_dict_list, test_streaming_dotted_name_in_single_delta, test_adjust_request_disables_skip_special_tokens
  - `vllm/tool_parsers/lfm2_tool_parser.py` modified +1/-1 (2 lines); hunks: -102,7 +102,7 @@ def current_tool_index(self, value: int) -> None:; symbols: current_tool_index, _restore_reserved
- 关键代码摘录:

```diff
diff -- tests/tool_parsers/test_lfm2_tool_parser.py
@@ -596,7 +596,7 @@ def test_streaming_char_by_char_multi_dict_list(lfm2_tokenizer: TokenizerLike):
-    ``domain.method(arg=...)``) must be parsed correctly in streaming mode
+    `domain.method(arg=...)`) must be parsed correctly in streaming mode
@@ -611,7 +611,7 @@ def test_adjust_request_disables_skip_special_tokens(
-    ``skip_special_tokens=False`` so the engine does not strip the
+    `skip_special_tokens=False` so the engine does not strip the
diff -- vllm/tool_parsers/lfm2_tool_parser.py
@@ -102,7 +102,7 @@ def current_tool_index(self, value: int) -> None:
-        """Restore parameter names renamed by ``rename_reserved_kwargs``."""
+        """Restore parameter names renamed by `rename_reserved_kwargs`."""
```

- 提取文件（未人工审阅）:
  - tests: `tests/tool_parsers/test_lfm2_tool_parser.py` modified +2/-2
  - runtime: `vllm/tool_parsers/lfm2_tool_parser.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/tool_parsers/test_lfm2_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/LiquidAI/LFM2.5-1.2B-Base.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` 等 26 个文件；关联提交 `1bd28e713bb9`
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

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- 链接: https://github.com/vllm-project/vllm/pull/67071
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml`, `recipes/models/LiquidAI/LFM2.5-230M.yaml` 等 8 个文件；关联提交 `3b95523ed904`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 153 个文件，+199/-462，可读 patch 2952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml` modified +0/-1 (1 lines); hunks: -175,7 +175,6 @@ guide: |；`recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml` modified +0/-1 (1 lines); hunks: -148,7 +148,6 @@ guide: |；`recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml` modified +0/-1 (1 lines); hunks: -127,7 +127,6 @@ guide: |；`recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` modified +0/-1 (1 lines); hunks: -170,7 +170,6 @@ guide: |。
- 代码 diff 细节:
  - `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml` modified +0/-1 (1 lines); hunks: -175,7 +175,6 @@ guide: |
  - `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml` modified +0/-1 (1 lines); hunks: -148,7 +148,6 @@ guide: |
  - `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml` modified +0/-1 (1 lines); hunks: -127,7 +127,6 @@ guide: |
  - `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` modified +0/-1 (1 lines); hunks: -170,7 +170,6 @@ guide: |
  - `recipes/models/LiquidAI/LFM2.5-230M.yaml` modified +0/-1 (1 lines); hunks: -173,7 +173,6 @@ guide: |
- 关键代码摘录:

```diff
diff -- recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml
@@ -175,7 +175,6 @@ guide: |
-  - `--gpu-memory-utilization 0.90–0.95` maximizes KV cache capacity.
diff -- recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml
@@ -148,7 +148,6 @@ guide: |
-  - `--gpu-memory-utilization 0.90–0.95` maximizes KV cache capacity.
diff -- recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml
@@ -127,7 +127,6 @@ guide: |
-  - `--gpu-memory-utilization 0.90–0.95` maximizes KV cache capacity.
diff -- recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml
@@ -170,7 +170,6 @@ guide: |
-  - `--gpu-memory-utilization 0.90–0.95` maximizes KV cache capacity.
diff -- recipes/models/LiquidAI/LFM2.5-230M.yaml
@@ -173,7 +173,6 @@ guide: |
-  - `--gpu-memory-utilization 0.90–0.95` maximizes KV cache capacity.
diff -- recipes/models/LiquidAI/LFM2.5-350M.yaml
@@ -171,7 +171,6 @@ guide: |
-  - `--gpu-memory-utilization 0.90–0.95` maximizes KV cache capacity.
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml` modified +0/-1; `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml` modified +0/-1; `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml` modified +0/-1; `recipes/models/LiquidAI/LFM2.5-1.2B-Thinking.yaml` modified +0/-1; `recipes/models/LiquidAI/LFM2.5-230M.yaml` modified +0/-1; `recipes/models/LiquidAI/LFM2.5-350M.yaml` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/LiquidAI/LFM2.5-1.2B-Instruct.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP-202606.yaml`, `recipes/models/LiquidAI/LFM2.5-1.2B-JP.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #67295 - [Misc] Fix override and context manager type annotations

- 链接: https://github.com/vllm-project/vllm/pull/67295
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_audio.py`；关联提交 `a46e2ab9dcbf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 90 个文件，+226/-221，可读 patch 1749 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_audio.py` modified +1/-1 (2 lines); hunks: -246,7 +246,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, Lfm3AudioMultiModalProcessor, _postprocess_hf_mm_data，涉及 `get_dummy_mm_data, Lfm3AudioMultiModalProcessor, _postprocess_hf_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_audio.py` modified +1/-1 (2 lines); hunks: -246,7 +246,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, Lfm3AudioMultiModalProcessor, _postprocess_hf_mm_data
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_audio.py
@@ -246,7 +246,7 @@ def get_dummy_mm_data(
-        mm_inputs: Mapping[str, object],
+        mm_data: Mapping[str, object],
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_audio.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_audio.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65453 - [Bugfix][Multimodal] Repeat-last default padding for `cu_seqlens` in multimodal CG

- 链接: https://github.com/vllm-project/vllm/pull/65453
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `1a594a3ec187`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+172/-128，可读 patch 588 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +0/-14 (14 lines); hunks: -69,17 +69,6; -868,9 +857,6 @@ def get_encoder_cudagraph_config(self):; symbols: _pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, get_encoder_cudagraph_config, get_max_frames_per_video，涉及 `_pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, get_encoder_cudagraph_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +0/-14 (14 lines); hunks: -69,17 +69,6; -868,9 +857,6 @@ def get_encoder_cudagraph_config(self):; symbols: _pad_cumulative_seqlens_buffer, Lfm2VLImagePixelInputs, get_encoder_cudagraph_config, get_max_frames_per_video
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -69,17 +69,6 @@
-def _pad_cumulative_seqlens_buffer(
-    dst: torch.Tensor,
-    src: torch.Tensor,
-) -> None:
-    n = src.shape[0]
-    dst.zero_()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +0/-14
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #66323 - [Model] Add EAGLE-3 / DSpark support (aux hidden states) for Lfm3ForCausalLM

- 链接: https://github.com/vllm-project/vllm/pull/66323
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3.py`；关联提交 `4d6df3fad69f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+34/-4，可读 patch 74 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3.py` modified +34/-4 (38 lines); hunks: -38,8 +38,10; -265,7 +267,9 @@ def forward(; symbols: forward, Lfm3Model, load_weights，涉及 `forward, Lfm3Model, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3.py` modified +34/-4 (38 lines); hunks: -38,8 +38,10; -265,7 +267,9 @@ def forward(; symbols: forward, Lfm3Model, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3.py
@@ -38,8 +38,10 @@
+    EagleModelMixin,
+    SupportsEagle3,
@@ -265,7 +267,9 @@ def forward(
-class Lfm3Model(nn.Module):
+class Lfm3Model(nn.Module, EagleModelMixin):
+    supports_aux_hidden_states_over_pp = True
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3.py` modified +34/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65829 - [Model] Add LFM3-Omni

- 链接: https://github.com/vllm-project/vllm/pull/65829
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_lfm3_omni.py`, `vllm/model_executor/models/lfm3_omni.py`, `vllm/transformers_utils/configs/lfm3_omni.py`, `vllm/transformers_utils/processors/lfm3_omni.py`；关联提交 `f418f616efd1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+685/-1，可读 patch 753 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_omni.py` added +460/-0 (460 lines); hunks: -0,0 +1,460; symbols: Lfm3OmniProcessingInfo, get_hf_config, get_hf_processor, get_data_parser，涉及 `Lfm3OmniProcessingInfo, get_hf_config, get_hf_processor`；`tests/models/multimodal/processing/test_lfm3_omni.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: test_config_layouts, soundtrack_data, test_soundtrack_without_placeholder, run，涉及 `test_config_layouts, soundtrack_data, test_soundtrack_without_placeholder`；`vllm/transformers_utils/processors/lfm3_omni.py` added +44/-0 (44 lines); hunks: -0,0 +1,44; symbols: Lfm3OmniProcessor, __init__, from_pretrained, replace_audio_token，涉及 `Lfm3OmniProcessor, __init__, from_pretrained`；`vllm/transformers_utils/configs/lfm3_omni.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: Lfm3OmniConfig, __init__，涉及 `Lfm3OmniConfig, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_omni.py` added +460/-0 (460 lines); hunks: -0,0 +1,460; symbols: Lfm3OmniProcessingInfo, get_hf_config, get_hf_processor, get_data_parser
  - `tests/models/multimodal/processing/test_lfm3_omni.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: test_config_layouts, soundtrack_data, test_soundtrack_without_placeholder, run
  - `vllm/transformers_utils/processors/lfm3_omni.py` added +44/-0 (44 lines); hunks: -0,0 +1,44; symbols: Lfm3OmniProcessor, __init__, from_pretrained, replace_audio_token
  - `vllm/transformers_utils/configs/lfm3_omni.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: Lfm3OmniConfig, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_omni.py
@@ -0,0 +1,460 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only LFM3-Omni model: images, videos and speech in, text out.
+Prompts follow the Transformers processor: every image, video and clip is wrapped
+in one span pair, a video is a series of timestamped frame groups, and with
+`use_audio_in_video` each video takes the first clip after it as its soundtrack,
diff -- tests/models/multimodal/processing/test_lfm3_omni.py
@@ -0,0 +1,133 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import numpy as np
+import pytest
+from vllm.multimodal import MULTIMODAL_REGISTRY
+from vllm.multimodal.cache import LruKeyReplicatedSenderCache
diff -- vllm/transformers_utils/processors/lfm3_omni.py
@@ -0,0 +1,44 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_omni.py` added +460/-0; `vllm/transformers_utils/processors/lfm3_omni.py` added +44/-0; `vllm/transformers_utils/configs/lfm3_omni.py` added +32/-0
  - tests: `tests/models/multimodal/processing/test_lfm3_omni.py` added +133/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_lfm3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68099 - [Bugfix][Multimodal] Skip the Omni audio-in-video host read without audio and video

- 链接: https://github.com/vllm-project/vllm/pull/68099
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_omni.py`；关联提交 `7a1d2818b63e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+166/-95，可读 patch 449 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_omni.py` modified +9/-2 (11 lines); hunks: -49,7 +49,10; -433,7 +436,11 @@ def embed_input_ids(; symbols: embed_input_ids，涉及 `embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_omni.py` modified +9/-2 (11 lines); hunks: -49,7 +49,10; -433,7 +436,11 @@ def embed_input_ids(; symbols: embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_omni.py
@@ -49,7 +49,10 @@
-from .qwen2_5_omni_thinker import merge_interleaved_embeddings
+from .qwen2_5_omni_thinker import (
+    may_interleave_audio_video,
+    merge_interleaved_embeddings,
+)
@@ -433,7 +436,11 @@ def embed_input_ids(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_omni.py` modified +9/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68200 - [Multimodal] Pass placement with Omni embeddings to drop the audio-in-video host read

- 链接: https://github.com/vllm-project/vllm/pull/68200
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_omni.py`；关联提交 `6dd7ce86b613`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+248/-39，可读 patch 460 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_omni.py` modified +12/-7 (19 lines); hunks: -33,7 +33,6; -50,6 +49,7; symbols: embed_input_ids，涉及 `embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_omni.py` modified +12/-7 (19 lines); hunks: -33,7 +33,6; -50,6 +49,7; symbols: embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_omni.py
@@ -33,7 +33,6 @@
-from vllm.utils.gpu_sync_debug import gpu_sync_allowed
@@ -50,6 +49,7 @@
+    get_omni_modality_masks,
@@ -441,12 +441,17 @@ def embed_input_ids(
-            with gpu_sync_allowed():
-                input_ids_cpu = input_ids.cpu()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_omni.py` modified +12/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68055 - [Bugfix][Multimodal] LFM2-VL: honor do_image_splitting and use_thumbnail

- 链接: https://github.com/vllm-project/vllm/pull/68055
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_lfm2_vl.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `fe7ab1d910b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+73/-3，可读 patch 112 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_lfm2_vl.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: test_processor_override，涉及 `test_processor_override`；`vllm/model_executor/models/lfm2_vl.py` modified +6/-3 (9 lines); hunks: -220,6 +220,7 @@ def _get_image_feature_grid_size(; -228,6 +229,8 @@ def _get_image_feature_grid_size(; symbols: _get_image_feature_grid_size, get_image_repl，涉及 `_get_image_feature_grid_size, get_image_repl`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_lfm2_vl.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: test_processor_override
  - `vllm/model_executor/models/lfm2_vl.py` modified +6/-3 (9 lines); hunks: -220,6 +220,7 @@ def _get_image_feature_grid_size(; -228,6 +229,8 @@ def _get_image_feature_grid_size(; symbols: _get_image_feature_grid_size, get_image_repl
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_lfm2_vl.py
@@ -0,0 +1,67 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for LFM2-VL's multimodal preprocessing kwargs."""
+import pytest
+from vllm.model_executor.models.lfm2_vl import Lfm2VLProcessingInfo
+from vllm.multimodal import MULTIMODAL_REGISTRY
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -220,6 +220,7 @@ def _get_image_feature_grid_size(
+        use_thumbnail = mm_kwargs.get("use_thumbnail", image_processor.use_thumbnail)
@@ -228,6 +229,8 @@ def _get_image_feature_grid_size(
+        if not mm_kwargs.get("do_image_splitting", image_processor.do_image_splitting):
+            min_tiles = max_tiles = 1
@@ -250,7 +253,7 @@ def _get_image_feature_grid_size(
-        if grid_width * grid_height != 1:  # Thumbnail
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_lfm2_vl.py` added +67/-0
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +6/-3
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_lfm2_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67976 - [MM][CG] Add encoder CUDA graph support for LFM3-VL

- 链接: https://github.com/vllm-project/vllm/pull/67976
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_vl.py`；关联提交 `9b8bfd73ed31`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+822/-49，可读 patch 1026 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_vl.py` modified +674/-49 (723 lines); hunks: -2,7 +2,8; -32,12 +33,16; symbols: _conv2d_gather_kernel, _triton_conv2d_gather, _native_conv2d_gather, Lfm3VlVisionAttention，涉及 `_conv2d_gather_kernel, _triton_conv2d_gather, _native_conv2d_gather`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_vl.py` modified +674/-49 (723 lines); hunks: -2,7 +2,8; -32,12 +33,16; symbols: _conv2d_gather_kernel, _triton_conv2d_gather, _native_conv2d_gather, Lfm3VlVisionAttention
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_vl.py
@@ -2,7 +2,8 @@
-from collections.abc import Iterable, Mapping
+from collections.abc import Hashable, Iterable, Mapping, Sequence
+from typing import TYPE_CHECKING, Any
@@ -32,12 +33,16 @@
+from vllm.triton_utils import HAS_TRITON, tl, triton
+from vllm.utils.cache import LRUCache
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_vl.py` modified +674/-49
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #70521 - [Bugfix] Qwen3-VL video: replace the placeholder transformers replaces (huggingface/transformers#51229)

- 链接: https://github.com/vllm-project/vllm/pull/70521
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_omni.py`, `vllm/model_executor/models/lfm3_vl.py`, `vllm/transformers_utils/processors/lfm3_vl.py`；关联提交 `1f9a1e4cbcac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+134/-50，可读 patch 313 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_vl.py` modified +9/-1 (10 lines); hunks: -826,8 +826,16 @@ def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:; symbols: get_dummy_text, Lfm3VlMultiModalProcessor，涉及 `get_dummy_text, Lfm3VlMultiModalProcessor`；`vllm/transformers_utils/processors/lfm3_vl.py` modified +6/-0 (6 lines); hunks: -42,6 +42,12 @@ def from_pretrained(cls, pretrained_model_name_or_path, **kwa...; symbols: from_pretrained, _process_videos，涉及 `from_pretrained, _process_videos`；`vllm/model_executor/models/lfm3_omni.py` modified +3/-2 (5 lines); hunks: -46,14 +46,15; -120,7 +121,7 @@ class _VideoGroups(PromptUpdateDetails):; symbols: _VideoGroups, Lfm3OmniMultiModalProcessor, _get_mm_fields_config，涉及 `_VideoGroups, Lfm3OmniMultiModalProcessor, _get_mm_fields_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_vl.py` modified +9/-1 (10 lines); hunks: -826,8 +826,16 @@ def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:; symbols: get_dummy_text, Lfm3VlMultiModalProcessor
  - `vllm/transformers_utils/processors/lfm3_vl.py` modified +6/-0 (6 lines); hunks: -42,6 +42,12 @@ def from_pretrained(cls, pretrained_model_name_or_path, **kwa...; symbols: from_pretrained, _process_videos
  - `vllm/model_executor/models/lfm3_omni.py` modified +3/-2 (5 lines); hunks: -46,14 +46,15; -120,7 +121,7 @@ class _VideoGroups(PromptUpdateDetails):; symbols: _VideoGroups, Lfm3OmniMultiModalProcessor, _get_mm_fields_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_vl.py
@@ -826,8 +826,16 @@ def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
+class Lfm3VlMultiModalProcessor(Qwen3VLMultiModalProcessor):
+    # The HF processor keeps the chat template's outer
+    # `<|vision_start|>`/`<|vision_end|>` on every Transformers version.
+    # TODO: keep LFM3-VL's bare video token target when Transformers 5.25 is the
+    # minimum supported version and Qwen3-VL's version check is removed.
+    _expands_only_video_token = True
diff -- vllm/transformers_utils/processors/lfm3_vl.py
@@ -42,6 +42,12 @@ def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
+    # LFM3-VL keeps the chat template's outer `<|vision_start|>`/`<|vision_end|>`,
+    # which Qwen3-VL's replaces since huggingface/transformers#51229.
+    # TODO: remove with this processor once Transformers 5.23 is the minimum
+    # supported version, as Transformers' `Lfm3VlProcessor` does the same.
+    get_text_with_replacements = ProcessorMixin.get_text_with_replacements
diff -- vllm/model_executor/models/lfm3_omni.py
@@ -46,14 +46,15 @@
+    Lfm3VlMultiModalProcessor,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_vl.py` modified +9/-1; `vllm/transformers_utils/processors/lfm3_vl.py` modified +6/-0; `vllm/model_executor/models/lfm3_omni.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_vl.py`, `vllm/transformers_utils/processors/lfm3_vl.py`, `vllm/model_executor/models/lfm3_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71736 - [LoRA] Support language-backbone LoRA for LFM3-VL

- 链接: https://github.com/vllm-project/vllm/pull/71736
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_vl.py`；关联提交 `63db90bbda21`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+25/-3，可读 patch 73 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_vl.py` modified +24/-2 (26 lines); hunks: -6,6 +6,7; -43,10 +44,17; symbols: Lfm3VlForConditionalGeneration, compute_logits, load_weights, get_mm_mapping，涉及 `Lfm3VlForConditionalGeneration, compute_logits, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_vl.py` modified +24/-2 (26 lines); hunks: -6,6 +6,7; -43,10 +44,17; symbols: Lfm3VlForConditionalGeneration, compute_logits, load_weights, get_mm_mapping
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_vl.py
@@ -6,6 +6,7 @@
+import regex as re
@@ -43,10 +44,17 @@
+    SupportsLoRA,
-from .lfm3 import Lfm3MLP, _short_conv_state_dtype, _short_conv_state_shape
+from .lfm3 import (
+    Lfm3ForCausalLM,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_vl.py` modified +24/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- 链接: https://github.com/vllm-project/vllm/pull/72092
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_vl.py`；关联提交 `b0372ea0b95e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 130 个文件，+54/-799，可读 patch 2348 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm2_vl.py` modified +0/-36 (36 lines); hunks: -133,41 +133,6 @@ def _is_image_too_large(; -614,7 +579,6 @@ class Lfm2VLForConditionalGeneration(; symbols: _is_image_too_large, smart_resize, _target_ratios, Lfm2VLForConditionalGeneration，涉及 `_is_image_too_large, smart_resize, _target_ratios`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm2_vl.py` modified +0/-36 (36 lines); hunks: -133,41 +133,6 @@ def _is_image_too_large(; -614,7 +579,6 @@ class Lfm2VLForConditionalGeneration(; symbols: _is_image_too_large, smart_resize, _target_ratios, Lfm2VLForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -133,41 +133,6 @@ def _is_image_too_large(
-    def smart_resize(
-        self,
-        height: int,
-        width: int,
-        downsample_factor: int,
-        min_image_tokens: int,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm2_vl.py` modified +0/-36
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #69223 - [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision

- 状态/时间: merged / 2026-12-07T07:36:37Z

Phi4ForCausalLMV 新增视觉编码器图捕获预算与逐项规格，捕获前组装图像输入，并保留 eager 对照实现。底层 SigLIP2 编码器也用于 LFM2。验证时分别比较单图、多图的 replay 与 eager 嵌入；此处覆盖范围限于编码器。

`def test_phi4siglip_encoder_cudagraph(dist_init, tmp_path):` · [改动源码: `tests/models/multimodal/generation/test_vit_cudagraph.py`](https://github.com/vllm-project/vllm/blob/41b506ea7a163f15621f5fa62463bb07580064ef/tests/models/multimodal/generation/test_vit_cudagraph.py) · [完整补丁 1,126 行，5 个文件，+772/−75](https://github.com/vllm-project/vllm/pull/69223/files)

### PR #30960 - Migrate from `mypy` to `ty`

- 状态/时间: merged / 2026-12-07T12:32:18Z

仓库从 mypy 迁移至 ty，将已有诊断写入 baseline，覆盖相关模型和测试模块。修改接口时应查看类型检查配置并用新检查器重跑该模块。此条出现在文件历史中，不能作为模型数值或吞吐验证结果。

`baseline = "tools/pre_commit/ty-baseline.json"` · [改动源码: `pyproject.toml`](https://github.com/vllm-project/vllm/blob/e07cf4be9f4f1954597f6ec854f293f73e172d3a/pyproject.toml) · [完整补丁 18,520 行，120 个文件，+16364/−290](https://github.com/vllm-project/vllm/pull/30960/files)

### PR #71637 - [MM] Support mm_device_do_normalize for the rest of the Qwen-VL family

- 链接: https://github.com/vllm-project/vllm/pull/71637
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_vl.py`；关联提交 `6442f9db30c9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+70/-10，可读 patch 273 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/lfm3_vl.py` modified +12/-2 (14 lines); hunks: -15,6 +15,10; -461,9 +465,11 @@ def __init__(; symbols: __init__, forward, Lfm3VlForConditionalGeneration, prepare_encoder_cudagraph_capture_inputs，涉及 `__init__, forward, Lfm3VlForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/lfm3_vl.py` modified +12/-2 (14 lines); hunks: -15,6 +15,10; -461,9 +465,11 @@ def __init__(; symbols: __init__, forward, Lfm3VlForConditionalGeneration, prepare_encoder_cudagraph_capture_inputs
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/lfm3_vl.py
@@ -15,6 +15,10 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import (
+    IdentityInputNorm,
+    build_mm_input_norm,
+)
@@ -461,9 +465,11 @@ def __init__(
+        input_norm: nn.Module | None = None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/lfm3_vl.py` modified +12/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/lfm3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72798 - [Model] Enable manual activation quantization fusion for LFM3

- 链接: https://github.com/vllm-project/vllm/pull/72798
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_lfm3.py`, `vllm/model_executor/models/lfm3.py`；关联提交 `51df69b7fac7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+67/-3，可读 patch 95 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_lfm3.py` modified +65/-2 (67 lines); hunks: -3,8 +3,19; -87,3 +98,55 @@ def test_rotary_embedding_matches_hub(cpu_vllm_config, layer_...; symbols: test_rotary_embedding_matches_hub, test_mlp_manual_fusion，涉及 `test_rotary_embedding_matches_hub, test_mlp_manual_fusion`；`vllm/model_executor/models/lfm3.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -106,7 +107,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `tests/model_executor/test_lfm3.py` modified +65/-2 (67 lines); hunks: -3,8 +3,19; -87,3 +98,55 @@ def test_rotary_embedding_matches_hub(cpu_vllm_config, layer_...; symbols: test_rotary_embedding_matches_hub, test_mlp_manual_fusion
  - `vllm/model_executor/models/lfm3.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -106,7 +107,7 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_lfm3.py
@@ -3,8 +3,19 @@
-from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
-from vllm.model_executor.models.lfm3 import get_rotary_embedding
+from vllm.config import (
+    CompilationConfig,
+    DeviceConfig,
+    KernelConfig,
diff -- vllm/model_executor/models/lfm3.py
@@ -13,6 +13,7 @@
+from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
@@ -106,7 +107,7 @@ def __init__(
-        x = self.act_fn(gate_up)
+        x = maybe_fused_act_quant(self.act_fn, gate_up, self.w2)
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_lfm3.py` modified +65/-2
  - runtime: `vllm/model_executor/models/lfm3.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_lfm3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #73930 - [Bugfix] Apply the RoPE scaling factor in proportional RoPE

- 链接: https://github.com/vllm-project/vllm/pull/73930
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_lfm3.py`；关联提交 `c4c965a46504`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+19/-7，可读补丁 91 行。

- `tests/model_executor/test_lfm3.py` modified +13/-6 (19 lines); hunks: -42,13 +42,14 @@ def cpu_vllm_config():; -74,15 +75,21 @@ def test_hub_config():; symbols: cpu_vllm_config, _reference_rope, test_hub_config, test_rotary_embedding_matches_hub
- `vllm/model_executor/layers/rotary_embedding/gemma4_rope.py` modified +5/-1 (6 lines); hunks: -21,6 +21,7 @@ class Gemma4RotaryEmbedding(RotaryEmbedding):; -35,7 +36,9 @@ def __init__(; symbols: Gemma4RotaryEmbedding, __init__, _compute_inv_freq, extra_repr
- `vllm/model_executor/layers/rotary_embedding/__init__.py` modified +1/-0 (1 lines); hunks: -134,6 +134,7 @@ def get_rope(; symbols: get_rope

```diff
diff -- tests/model_executor/test_lfm3.py
@@ -42,13 +42,14 @@ def cpu_vllm_config():
-    # and the unrotated tail gets zero frequency.
+    # and the unrotated tail gets zero frequency. Transformers' proportional
+    # RoPE also divides them by `factor`.
-    )
+    ) / params.get("factor", 1.0)
@@ -74,15 +75,21 @@ def test_hub_config():
diff -- vllm/model_executor/layers/rotary_embedding/gemma4_rope.py
@@ -21,6 +21,7 @@ class Gemma4RotaryEmbedding(RotaryEmbedding):
+    - Frequencies are divided by the RoPE scaling factor (1.0 by default)
@@ -35,7 +36,9 @@ def __init__(
+        scaling_factor: float = 1.0,
+        self.scaling_factor = scaling_factor
@@ -74,11 +77,12 @@ def _compute_inv_freq(self, base: float) -> torch.Tensor:
-        return inv_freq
diff -- vllm/model_executor/layers/rotary_embedding/__init__.py
@@ -134,6 +134,7 @@ def get_rope(
```

### PR #73662 - [MM] Support mm_device_do_normalize for the SigLIP2 NaFlex family

- 链接: https://github.com/vllm-project/vllm/pull/73662
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation_ppl_test/test_lfm2_vl.py`, `vllm/model_executor/models/lfm2_siglip2.py`, `vllm/model_executor/models/lfm2_vl.py`；关联提交 `66fd2db2bb6f`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+124/-23，可读补丁 313 行。

- `tests/models/multimodal/generation_ppl_test/test_lfm2_vl.py` added +34/-0 (34 lines); hunks: -0,0 +1,34; symbols: test_ppl
- `vllm/model_executor/models/lfm2_vl.py` modified +13/-17 (30 lines); hunks: -24,6 +24,7; -50,6 +51,7; symbols: forward, Lfm2VLForConditionalGeneration, __init__, image_pixels_to_features
- `vllm/model_executor/models/lfm2_siglip2.py` modified +16/-3 (19 lines); hunks: -17,6 +17,7; -33,9 +34,14; symbols: Siglip2VisionEmbeddings, __init__, forward

```diff
diff -- tests/models/multimodal/generation_ppl_test/test_lfm2_vl.py
@@ -0,0 +1,34 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from tests.models.utils import GenerateModelInfo
+from .ppl_utils import vqa_ppl_test
+# <|img_row_*_col_*|>, <|img_thumbnail|>, <|image_start|> and <|image_end|>
diff -- vllm/model_executor/models/lfm2_vl.py
@@ -24,6 +24,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -50,6 +51,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -536,7 +538,7 @@ def forward(
-            gather_idx = torch.cat(gather_idx_parts).to(device=device)
+            gather_idx = async_tensor_h2d(torch.cat(gather_idx_parts), device=device)
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -17,6 +17,7 @@
```

### PR #74909 - [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder

- 链接: https://github.com/vllm-project/vllm/pull/74909
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm2_siglip2.py`；关联提交 `a77e54fa180c`
- 自动提取（不是人工审计）: GitHub files API，47 个文件，+636/-1054，可读补丁 3062 行。

- `vllm/model_executor/models/lfm2_siglip2.py` modified +8/-19 (27 lines); hunks: -10,14 +10,11; -322,15 +319,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; symbols: forward, Siglip2EncoderLayer, __init__

```diff
diff -- vllm/model_executor/models/lfm2_siglip2.py
@@ -10,14 +10,11 @@
-from vllm.compilation.decorators import (
-    should_torch_compile_mm_encoder,
-    support_torch_compile,
-)
+from vllm.model_executor.layers.layernorm import LayerNorm
@@ -322,15 +319,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
