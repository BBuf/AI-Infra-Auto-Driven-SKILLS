# vLLM PaddleOCR-VL 模型 PR 优化历史

## 2026-12-26 · PaddleOCR-VL 明明只给了 160 个 token，怎么捕获了 168 个？

[PR #77158](https://github.com/vllm-project/vllm/pull/77158) 于 2026-12-24 08:02:33 UTC 合入。
完整阅读了 `b279cf7c8569d3ac85256a5d38aac2dae352a472` 的 15 行 diff，只改了 [vllm/model_executor/models/paddleocr_vl.py](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/model_executor/models/paddleocr_vl.py#L1263-L1299)（+2/−2）。

[图管理器](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/v1/worker/encoder_cudagraph.py#L413-L442)传进来两个数，整批的输出 token 预算和最多能放几张图。旧代码把 160 个 token 平分给 14 张图，每张向上取整到 12 个，捕获的图就有了 168 行输出。按 2×2 合并，每次回放这张图，视觉编码器都得多处理 32 个输入 patch。

| 输出 token 预算 | 图片槽位 | 改前的 patch 数 | 改后的 patch 数 |
| ---: | ---: | ---: | ---: |
| 64 | 4 | 256 | 256 |
| 65 | 4 | 272 | 260 |
| 160 | 14 | 672 | 640 |

现在捕获时只用一张模拟图片，大小按整批的预算来定。[回放时](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/model_executor/models/paddleocr_vl.py#L1301-L1320)按真实图片重算边界。拿[测试里的三张图](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/tests/v1/cudagraph/test_encoder_cudagraph.py#L2808-L2813)来说，各占 24、32、4 个 patch，[`cu_seqlens`](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/model_executor/models/paddleocr_vl.py#L828-L836) 是 `[0, 24, 56, 60, 60]`。最后一个 60 重复一次，第四个槽位就空着。

**验证。** [上游测试](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/tests/v1/cudagraph/test_encoder_cudagraph.py#L2941-L2975)用 64 个 token、4 个槽位对比图回放和 eager 的结果。64 恰好能整除，改前改后的 patch 数一样。保留这批图片，把预算改成 65，旧版就会多出 12 个 patch。在 CPU 上提取了改前改后的捕获函数，用测试桩代替张量分配，合并边长固定为 2，槽位从 1 到 32，预算从槽位数到 256，共核对 7,696 组，还检查了三组测试图片补齐后的偏移量。本地没跑 CUDA。

[作者在 A10 上用 PaddleOCR-VL-1.8 做了三轮配对测试](https://gist.github.com/DuYves886/87d0d60453ecc03203be7f48c994bb42/9af56a47352dcc98955644e67bf76fab0e2e3bd0#file-benchmark-txt)。并发为 8 时，每张图的编码耗时下降 5.25%，但首 token 延迟的 P99 上升了 10.70%。两个数都取自三轮各自变化百分比的中位数。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#73811](https://github.com/vllm-project/vllm/pull/73811) |
| `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#73811](https://github.com/vllm-project/vllm/pull/73811) |
| `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#65894](https://github.com/vllm-project/vllm/pull/65894), [#73811](https://github.com/vllm-project/vllm/pull/73811) |
| `tests/model_executor/test_paddleocr_vl_mrope.py` | [#39888](https://github.com/vllm-project/vllm/pull/39888), [#55485](https://github.com/vllm-project/vllm/pull/55485), [#67297](https://github.com/vllm-project/vllm/pull/67297), [#74223](https://github.com/vllm-project/vllm/pull/74223), [#74447](https://github.com/vllm-project/vllm/pull/74447) |
| `vllm/model_executor/models/paddleocr_vl.py` | [#24794](https://github.com/vllm-project/vllm/pull/24794), [#27583](https://github.com/vllm-project/vllm/pull/27583), [#27758](https://github.com/vllm-project/vllm/pull/27758), [#28395](https://github.com/vllm-project/vllm/pull/28395), [#28399](https://github.com/vllm-project/vllm/pull/28399), [#28442](https://github.com/vllm-project/vllm/pull/28442), [#28711](https://github.com/vllm-project/vllm/pull/28711), [#28842](https://github.com/vllm-project/vllm/pull/28842), [#29262](https://github.com/vllm-project/vllm/pull/29262), [#29471](https://github.com/vllm-project/vllm/pull/29471), [#29873](https://github.com/vllm-project/vllm/pull/29873), [#30035](https://github.com/vllm-project/vllm/pull/30035), ... (61 total) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 66
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 67
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2025-11-03 | [#27758](https://github.com/vllm-project/vllm/pull/27758) | merged | [Model] Add PaddleOCR-VL Model Support | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-10 | [#28395](https://github.com/vllm-project/vllm/pull/28395) | merged | [V0 Deprecation] Remove unused `context_len` and `seq_len` from M-RoPE | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-11 | [#28442](https://github.com/vllm-project/vllm/pull/28442) | merged | [Bugfix] Fix max image size for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-11 | [#24794](https://github.com/vllm-project/vllm/pull/24794) | merged | [Attention] Refactor CUDA attention backend selection logic | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-11 | [#28399](https://github.com/vllm-project/vllm/pull/28399) | merged | [Model] Pass `mm_features` directly into `get_mrope_input_positions` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-13 | [#27583](https://github.com/vllm-project/vllm/pull/27583) | merged | Rename clashing method names for vLLM model protocol | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-14 | [#28711](https://github.com/vllm-project/vllm/pull/28711) | merged | [Fix] improve aspect ratio in dummy image generation and add common VLM tests for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-18 | [#28842](https://github.com/vllm-project/vllm/pull/28842) | merged | [Models] Replace all `nn.Conv2d` with vLLM's Conv2dLayer | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-24 | [#29262](https://github.com/vllm-project/vllm/pull/29262) | merged | [Core] Deprecate `xformers` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-28 | [#29471](https://github.com/vllm-project/vllm/pull/29471) | merged | Remove upstream fa checks | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-04 | [#30035](https://github.com/vllm-project/vllm/pull/30035) | merged | [Chore] Deprecate `merge_by_field_config` arg | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-06 | [#30170](https://github.com/vllm-project/vllm/pull/30170) | merged | [Chore] Deprecate `SupportsMultiModal.merge_by_field_config` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-15 | [#30125](https://github.com/vllm-project/vllm/pull/30125) | merged | [CustomOp][MM] Extract MMEncoderAttention as CustomOp and replace the backend of QwenVisionAttention with it. | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-16 | [#29873](https://github.com/vllm-project/vllm/pull/29873) | merged | [CustomOp] Extract ApplyRotaryEmb as CustomOp and unify the dispatch logic | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-08 | [#31947](https://github.com/vllm-project/vllm/pull/31947) | merged | [Model] Standardize common vision encoders | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-08 | [#31950](https://github.com/vllm-project/vllm/pull/31950) | merged | [MM Encoder]: Make MMEncoderAttention's `scale` takes effect properly | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-09 | [#31916](https://github.com/vllm-project/vllm/pull/31916) | merged | [1/N][Attention] Restructure attention: move files | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-14 | [#32327](https://github.com/vllm-project/vllm/pull/32327) | merged | [1/N] Reorganize multimodal processing code | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-20 | [#32663](https://github.com/vllm-project/vllm/pull/32663) | merged | [4/N] Initialize MM components in context managers (M-P) | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-22 | [#32757](https://github.com/vllm-project/vllm/pull/32757) | merged | [Model] Extend `collect_children` and `no_init_weights` contexts | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-24 | [#31972](https://github.com/vllm-project/vllm/pull/31972) | merged | [Models]: Make Multimodal config implicit in ViT implementation | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-06 | [#33976](https://github.com/vllm-project/vllm/pull/33976) | merged | [PaddleOCR-VL] Add BC for transformers 5.0 config | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-11 | [#34330](https://github.com/vllm-project/vllm/pull/34330) | merged | [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-13 | [#34358](https://github.com/vllm-project/vllm/pull/34358) | merged | [Bugfix] Standardize getting number of image patches/tokens | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-15 | [#32183](https://github.com/vllm-project/vllm/pull/32183) | merged | [MM Encoder] Add Triton ViT attention backend | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-23 | [#35025](https://github.com/vllm-project/vllm/pull/35025) | merged | [Refactor] Simplify dummy data generation | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-26 | [#35284](https://github.com/vllm-project/vllm/pull/35284) | merged | [Misc] Standardize handling of `mm_processor_kwargs.size` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-05 | [#34934](https://github.com/vllm-project/vllm/pull/34934) | merged | [Bugfix][CI] fix typos | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-13 | [#36959](https://github.com/vllm-project/vllm/pull/36959) | merged | [Bugfix] fix paddleocr crash on some image shape | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-25 | [#35182](https://github.com/vllm-project/vllm/pull/35182) | merged | [Misc] Reorganize inputs | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-26 | [#38232](https://github.com/vllm-project/vllm/pull/38232) | merged | [Fix] Remove unused packing_position_embedding from PaddleOCRVL for better checkpoint compatibility | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-31 | [#38629](https://github.com/vllm-project/vllm/pull/38629) | merged | [Fix] handle PaddleOCR-VL image processor max_pixels across Transformers v4/v5 | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-04-16 | [#39888](https://github.com/vllm-project/vllm/pull/39888) | merged | [Model] Use mm_features to compute mrope positions for PaddleOCR-VL | `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-05-11 | [#42280](https://github.com/vllm-project/vllm/pull/42280) | merged | [Model] Fix missing `maybe_prefix` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-06-05 | [#43167](https://github.com/vllm-project/vllm/pull/43167) | merged | Remove KV cache scale boilerplate from model weight loading methods | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-06-30 | [#47058](https://github.com/vllm-project/vllm/pull/47058) | merged | Remove more unnecessary `load_weights` methods | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-14 | [#52369](https://github.com/vllm-project/vllm/pull/52369) | merged | [Perf] Avoid more GPU CPU syncs in multimodal encoders | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-19 | [#52827](https://github.com/vllm-project/vllm/pull/52827) | merged | [MM] Keep more metadata tensors on CPU | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-20 | [#53106](https://github.com/vllm-project/vllm/pull/53106) | merged | Reduce `AutoWeightsLoader` kwargs | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-21 | [#53093](https://github.com/vllm-project/vllm/pull/53093) | merged | [MM] Remove text components from ProcessorInputs | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-22 | [#53275](https://github.com/vllm-project/vllm/pull/53275) | merged | [MM] Simplify _apply_hf_processor_main | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-04 | [#54169](https://github.com/vllm-project/vllm/pull/54169) | merged | [Mypy] Fix mypy typing for P models | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-05 | [#55202](https://github.com/vllm-project/vllm/pull/55202) | merged | [Perf] Ensure async h2d copies are pinned in more places | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-16 | [#53610](https://github.com/vllm-project/vllm/pull/53610) | merged | [MM] Further cleanup _apply_hf_processor_main | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-18 | [#57576](https://github.com/vllm-project/vllm/pull/57576) | merged | [Multimodal] Type dummy options per modality | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-24 | [#58550](https://github.com/vllm-project/vllm/pull/58550) | merged | [Chore] Use Transformers v5 names and drop redundant processor `use_fast` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-10-10 | [#60120](https://github.com/vllm-project/vllm/pull/60120) | merged | [Refactor] Remove dead code multiple places | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-10-14 | [#61458](https://github.com/vllm-project/vllm/pull/61458) | merged | [Perf][Model] Batch PaddleOCR-VL vision encoder and projector | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` |
| 2026-10-20 | [#55485](https://github.com/vllm-project/vllm/pull/55485) | merged | [MyPy][4/N] Fix mypy errors in medium-hard tests/ dirs | `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/warmup/jit_warmup_triton_helper.py`, `vllm/renderers/params.py` |
| 2026-10-20 | [#61838](https://github.com/vllm-project/vllm/pull/61838) | merged | [Perf][Model] Support torch.compile for the PaddleOCR-VL vision encoder | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-14 | [#67297](https://github.com/vllm-project/vllm/pull/67297) | merged | [Perf] Use `slots=True` on all internal dataclasses | `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/entrypoints/pooling/types.py`, `vllm/multimodal/processing/processor.py` |
| 2026-11-23 | [#69087](https://github.com/vllm-project/vllm/pull/69087) | merged | [Model] Migrate ERNIE 4.5 to Transformers backend | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-11-26 | [#69975](https://github.com/vllm-project/vllm/pull/69975) | merged | [Refactor] Remove dead code in models | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-11-30 | [#65894](https://github.com/vllm-project/vllm/pull/65894) | merged | [Docs] Prepare PaddleOCR-VL recipe for the Ascend owner overlay | `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` |
| 2026-12-02 | [#70955](https://github.com/vllm-project/vllm/pull/70955) | merged | [Feature][LoRA] Add SupportsLoRA and tower/connector LoRA for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-17 | [#73811](https://github.com/vllm-project/vllm/pull/73811) | merged | [Recipes] Drop --trust-remote-code from PaddleOCR-VL recipes | `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` |
| 2026-12-21 | [#74909](https://github.com/vllm-project/vllm/pull/74909) | merged | [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-21 | [#49062](https://github.com/vllm-project/vllm/pull/49062) | merged | [Bugfix][Model] Remove redundant all_gather_interleave in ViT split_qkv | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-22 | [#74447](https://github.com/vllm-project/vllm/pull/74447) | merged | [Perf][Model] Reuse vision RoPE tables and rotate Q/K in place for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py`, `tests/model_executor/test_paddleocr_vl_mrope.py` |
| 2026-12-23 | [#74223](https://github.com/vllm-project/vllm/pull/74223) | merged | [MM][Perf] Enable encoder CUDA Graphs for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py`, `tests/model_executor/test_paddleocr_vl_mrope.py` |
| 2026-12-24 | [#77158](https://github.com/vllm-project/vllm/pull/77158) | merged | [MM][Perf] Capture exact encoder token budgets for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |

## 逐 PR diff 审计卡

### PR #27758 - [Model] Add PaddleOCR-VL Model Support

- 链接: https://github.com/vllm-project/vllm/pull/27758
- 状态/时间: merged / 2025-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `40b69e33e796`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1475/-0，可读 patch 1538 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` added +1407/-0 (1407 lines); hunks: -0,0 +1,1407; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision，涉及 `smart_resize, rotate_half, apply_rotary_emb_torch`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` added +1407/-0 (1407 lines); hunks: -0,0 +1,1407; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -0,0 +1,1407 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` added +1407/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28395 - [V0 Deprecation] Remove unused `context_len` and `seq_len` from M-RoPE

- 链接: https://github.com/vllm-project/vllm/pull/28395
- 状态/时间: merged / 2025-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `d0e186c16f0d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+2/-39，可读 patch 214 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-3 (3 lines); hunks: -1179,8 +1179,6 @@ def get_mrope_input_positions(; -1293,7 +1291,6 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions，涉及 `get_mrope_input_positions`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-3 (3 lines); hunks: -1179,8 +1179,6 @@ def get_mrope_input_positions(; -1293,7 +1291,6 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1179,8 +1179,6 @@ def get_mrope_input_positions(
-        context_len: int = 0,
-        seq_len: int | None = None,
@@ -1293,7 +1291,6 @@ def get_mrope_input_positions(
-        llm_positions = llm_positions[:, context_len:seq_len]
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28442 - [Bugfix] Fix max image size for PaddleOCR-VL

- 链接: https://github.com/vllm-project/vllm/pull/28442
- 状态/时间: merged / 2025-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `4fd4b743a23c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+21/-15，可读 patch 54 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +21/-15 (36 lines); hunks: -198,23 +198,18 @@ def get_num_image_tokens(; -227,8 +222,19 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, PaddleOCRVLDummyInputsBuilder，涉及 `get_num_image_tokens, get_image_size_with_most_features, PaddleOCRVLDummyInputsBuilder`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +21/-15 (36 lines); hunks: -198,23 +198,18 @@ def get_num_image_tokens(; -227,8 +222,19 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, PaddleOCRVLDummyInputsBuilder
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -198,23 +198,18 @@ def get_num_image_tokens(
-        do_resize = True
-        if do_resize:
-            resized_height, resized_width = smart_resize(
-                height=image_height,
-                width=image_width,
-                factor=patch_size * merge_size,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +21/-15
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24794 - [Attention] Refactor CUDA attention backend selection logic

- 链接: https://github.com/vllm-project/vllm/pull/24794
- 状态/时间: merged / 2025-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `b30dfa03c564`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 61 个文件，+1333/-997，可读 patch 4646 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +25/-22 (47 lines); hunks: -31,7 +31,7; -574,8 +574,8 @@ def __init__(; symbols: __init__, split_qkv, forward，涉及 `__init__, split_qkv, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +25/-22 (47 lines); hunks: -31,7 +31,7; -574,8 +574,8 @@ def __init__(; symbols: __init__, split_qkv, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -31,7 +31,7 @@
-from vllm.attention.backends.registry import _Backend
+from vllm.attention.backends.registry import AttentionBackendEnum
@@ -574,8 +574,8 @@ def __init__(
-        attn_backend: _Backend = _Backend.TORCH_SDPA,
-        attn_backend_override: _Backend | None = None,
+        attn_backend: AttentionBackendEnum = AttentionBackendEnum.TORCH_SDPA,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +25/-22
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28399 - [Model] Pass `mm_features` directly into `get_mrope_input_positions`

- 链接: https://github.com/vllm-project/vllm/pull/28399
- 状态/时间: merged / 2025-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `afffd3cc8a99`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+225/-272，可读 patch 961 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-17 (29 lines); hunks: -61,6 +61,7; -1175,15 +1176,17 @@ def compute_logits(; symbols: compute_logits, get_mrope_input_positions，涉及 `compute_logits, get_mrope_input_positions`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +12/-17 (29 lines); hunks: -61,6 +61,7; -1175,15 +1176,17 @@ def compute_logits(; symbols: compute_logits, get_mrope_input_positions
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -61,6 +61,7 @@
+    MultiModalFeatureSpec,
@@ -1175,15 +1176,17 @@ def compute_logits(
-        hf_config: PretrainedConfig,
-        image_grid_thw: list[list[int]] | torch.Tensor,
-        video_grid_thw: list[list[int]] | torch.Tensor,
-        second_per_grid_ts: list[float],
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-17
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27583 - Rename clashing method names for vLLM model protocol

- 链接: https://github.com/vllm-project/vllm/pull/27583
- 状态/时间: merged / 2025-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `97d1c99302df`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+574/-583，可读 patch 4116 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +3/-3 (6 lines); hunks: -1328,10 +1328,10 @@ def forward(; -1391,7 +1391,7 @@ def _process_image_input(; symbols: forward, _process_image_input, get_multimodal_embeddings, embed_multimodal，涉及 `forward, _process_image_input, get_multimodal_embeddings`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +3/-3 (6 lines); hunks: -1328,10 +1328,10 @@ def forward(; -1391,7 +1391,7 @@ def _process_image_input(; symbols: forward, _process_image_input, get_multimodal_embeddings, embed_multimodal
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1328,10 +1328,10 @@ def forward(
-            vision_embeddings = self.get_multimodal_embeddings(**kwargs)
+            vision_embeddings = self.embed_multimodal(**kwargs)
-            inputs_embeds = self.get_input_embeddings(
+            inputs_embeds = self.embed_input_ids(
@@ -1391,7 +1391,7 @@ def _process_image_input(
-    def get_multimodal_embeddings(self, **kwargs) -> MultiModalEmbeddings:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28711 - [Fix] improve aspect ratio in dummy image generation and add common VLM tests for PaddleOCR-VL

- 链接: https://github.com/vllm-project/vllm/pull/28711
- 状态/时间: merged / 2025-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `c934caee88f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+19/-2，可读 patch 42 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -232,8 +232,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features，涉及 `get_image_size_with_most_features`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -232,8 +232,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -232,8 +232,7 @@ def get_image_size_with_most_features(self) -> ImageSize:
-        while max_num_tokens % h_patches != 0:
-            h_patches -= 1
+        max_num_tokens -= max_num_tokens % h_patches
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28842 - [Models] Replace all `nn.Conv2d` with vLLM's Conv2dLayer

- 链接: https://github.com/vllm-project/vllm/pull/28842
- 状态/时间: merged / 2025-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `e4bb2684bcea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+83/-45，可读 patch 532 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -45,6 +45,7; -419,7 +420,7 @@ def __init__(self, config: PretrainedConfig):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -45,6 +45,7; -419,7 +420,7 @@ def __init__(self, config: PretrainedConfig):; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -45,6 +45,7 @@
+from vllm.model_executor.layers.conv import Conv2dLayer
@@ -419,7 +420,7 @@ def __init__(self, config: PretrainedConfig):
-        self.patch_embedding = nn.Conv2d(
+        self.patch_embedding = Conv2dLayer(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29262 - [Core] Deprecate `xformers`

- 链接: https://github.com/vllm-project/vllm/pull/29262
- 状态/时间: merged / 2025-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `0ff70821c9b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+77/-963，可读 patch 1801 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-13 (13 lines); hunks: -38,7 +38,6; -657,7 +656,6 @@ def forward(; symbols: forward, __init__，涉及 `forward, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-13 (13 lines); hunks: -38,7 +38,6; -657,7 +656,6 @@ def forward(; symbols: forward, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,7 +38,6 @@
-    vit_xformers_attn_wrapper,
@@ -657,7 +656,6 @@ def forward(
-        seqlens: torch.Tensor | None,
@@ -703,10 +701,6 @@ def forward(
-        elif self.attn_backend == AttentionBackendEnum.XFORMERS:
-            if seqlens is None:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-13
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29471 - Remove upstream fa checks

- 链接: https://github.com/vllm-project/vllm/pull/29471
- 状态/时间: merged / 2025-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `460d8bbf2d19`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+18/-148，可读 patch 541 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -33,7 +33,6; -582,7 +581,6 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -33,7 +33,6; -582,7 +581,6 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -33,7 +33,6 @@
-    check_upstream_fa_availability,
@@ -582,7 +581,6 @@ def __init__(
-        use_upstream_fa: bool = False,
@@ -612,11 +610,9 @@ def __init__(
-        self.use_upstream_fa = use_upstream_fa
-                self.use_upstream_fa,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30035 - [Chore] Deprecate `merge_by_field_config` arg

- 链接: https://github.com/vllm-project/vllm/pull/30035
- 状态/时间: merged / 2025-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `b286a311c2ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+90/-302，可读 patch 728 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -62,7 +62,7; -307,7 +307,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates，涉及 `_get_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -62,7 +62,7; -307,7 +307,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -62,7 +62,7 @@
-    MultiModalKwargs,
+    MultiModalKwargsItems,
@@ -307,7 +307,7 @@ def _get_prompt_updates(
-        out_mm_kwargs: MultiModalKwargs,
+        out_mm_kwargs: MultiModalKwargsItems,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30170 - [Chore] Deprecate `SupportsMultiModal.merge_by_field_config`

- 链接: https://github.com/vllm-project/vllm/pull/30170
- 状态/时间: merged / 2025-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `c46b932df2b8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 61 个文件，+23/-110，可读 patch 568 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-2 (2 lines); hunks: -1103,8 +1103,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, PaddleOCRVLForConditionalGeneration，涉及 `load_weights, PaddleOCRVLForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-2 (2 lines); hunks: -1103,8 +1103,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, PaddleOCRVLForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1103,8 +1103,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-    merge_by_field_config = True
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30125 - [CustomOp][MM] Extract MMEncoderAttention as CustomOp and replace the backend of QwenVisionAttention with it.

- 链接: https://github.com/vllm-project/vllm/pull/30125
- 状态/时间: merged / 2025-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `87b4d1557dc8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+1264/-853，可读 patch 3625 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +30/-75 (105 lines); hunks: -22,7 +22,6; -32,13 +31,10; symbols: __init__, split_qkv, forward，涉及 `__init__, split_qkv, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +30/-75 (105 lines); hunks: -22,7 +22,6; -32,13 +31,10; symbols: __init__, split_qkv, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -22,7 +22,6 @@
-import torch.nn.functional as F
@@ -32,13 +31,10 @@
-from vllm.attention.layer import (
-    maybe_get_vit_flash_attn_backend,
+from vllm.attention.layers.mm_encoder_attention import (
+    MMEncoderAttention,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +30/-75
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29873 - [CustomOp] Extract ApplyRotaryEmb as CustomOp and unify the dispatch logic

- 链接: https://github.com/vllm-project/vllm/pull/29873
- 状态/时间: merged / 2025-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `3bd9c491583d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+553/-280，可读 patch 1208 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-44 (55 lines); hunks: -22,7 +22,7; -47,7 +47,7; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision，涉及 `smart_resize, rotate_half, apply_rotary_emb_torch`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +11/-44 (55 lines); hunks: -22,7 +22,7; -47,7 +47,7; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -22,7 +22,7 @@
-from einops import rearrange, repeat
+from einops import rearrange
@@ -47,7 +47,7 @@
-    dispatch_rotary_emb_function,
+    ApplyRotaryEmb,
@@ -130,47 +130,6 @@ def smart_resize(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-44
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31947 - [Model] Standardize common vision encoders

- 链接: https://github.com/vllm-project/vllm/pull/31947
- 状态/时间: merged / 2026-01-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `5576227bc132`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+254/-174，可读 patch 1287 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-42 (44 lines); hunks: -38,10 +38,8; -77,6 +75,7; symbols: forward, SiglipMLP, __init__, SiglipEncoderLayer，涉及 `forward, SiglipMLP, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-42 (44 lines); hunks: -38,10 +38,8; -77,6 +75,7; symbols: forward, SiglipMLP, __init__, SiglipEncoderLayer
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,10 +38,8 @@
-from vllm.model_executor.layers.activation import get_act_fn
-    ColumnParallelLinear,
@@ -77,6 +75,7 @@
+from .siglip import SiglipMLP
@@ -657,46 +656,6 @@ def forward(self, seqlen: int) -> torch.Tensor:
-class SiglipMLP(nn.Module):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-42
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31950 - [MM Encoder]: Make MMEncoderAttention's `scale` takes effect properly

- 链接: https://github.com/vllm-project/vllm/pull/31950
- 状态/时间: merged / 2026-01-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `2972a05473d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+34/-8，可读 patch 215 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -565,6 +565,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -565,6 +565,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -565,6 +565,7 @@ def __init__(
+            scale=self.hidden_size_per_attention_head**-0.5,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31916 - [1/N][Attention] Restructure attention: move files

- 链接: https://github.com/vllm-project/vllm/pull/31916
- 状态/时间: merged / 2026-01-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `2612ba9285d8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 195 个文件，+425/-395，可读 patch 3157 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +4/-4 (8 lines); hunks: -30,14 +30,13; -72,6 +71,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +4/-4 (8 lines); hunks: -30,14 +30,13; -72,6 +71,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -30,14 +30,13 @@
-from vllm.attention.backends.registry import AttentionBackendEnum
-from vllm.attention.layers.mm_encoder_attention import (
-    MMEncoderAttention,
-)
+from vllm.model_executor.layers.attention.mm_encoder_attention import (
+    MMEncoderAttention,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32327 - [1/N] Reorganize multimodal processing code

- 链接: https://github.com/vllm-project/vllm/pull/32327
- 状态/时间: merged / 2026-01-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `9ea07b41da16`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 76 个文件，+717/-670，可读 patch 2419 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -63,12 +63,12。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -63,12 +63,12
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -63,12 +63,12 @@
+    BaseDummyInputsBuilder,
-from vllm.multimodal.profiling import BaseDummyInputsBuilder
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32663 - [4/N] Initialize MM components in context managers (M-P)

- 链接: https://github.com/vllm-project/vllm/pull/32663
- 状态/时间: merged / 2026-01-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `fda3f03eb28c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+289/-352，可读 patch 1037 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +23/-36 (59 lines); hunks: -999,6 +999,13 @@ class PaddleOCRVLForConditionalGeneration(nn.Module, Suppor...; -1008,22 +1015,24 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: PaddleOCRVLForConditionalGeneration, get_placeholder_str, __init__, get_mrope_input_positions，涉及 `PaddleOCRVLForConditionalGeneration, get_placeholder_str, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +23/-36 (59 lines); hunks: -999,6 +999,13 @@ class PaddleOCRVLForConditionalGeneration(nn.Module, Suppor...; -1008,22 +1015,24 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: PaddleOCRVLForConditionalGeneration, get_placeholder_str, __init__, get_mrope_input_positions
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -999,6 +999,13 @@ class PaddleOCRVLForConditionalGeneration(nn.Module, SupportsMultiModal, Support
+    @classmethod
+    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
+        if modality.startswith("image"):
+            return "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
+        raise ValueError("Only image modality is supported")
@@ -1008,22 +1015,24 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +23/-36
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32757 - [Model] Extend `collect_children` and `no_init_weights` contexts

- 链接: https://github.com/vllm-project/vllm/pull/32757
- 状态/时间: merged / 2026-01-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `2b8a38b6d6be`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+442/-255，可读 patch 1162 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -1025,12 +1025,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -1025,12 +1025,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1025,12 +1025,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            self.language_model = language_model = Ernie4_5ForCausalLM(
+            self.language_model = Ernie4_5ForCausalLM(
-            for layer in language_model.model.layers:
+            for layer in self.language_model.model.layers:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31972 - [Models]: Make Multimodal config implicit in ViT implementation

- 链接: https://github.com/vllm-project/vllm/pull/31972
- 状态/时间: merged / 2026-01-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `9ad7f89f55b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+118/-470，可读 patch 2781 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-19 (20 lines); hunks: -30,7 +30,7; -532,7 +532,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-19 (20 lines); hunks: -30,7 +30,7; -532,7 +532,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -30,7 +30,7 @@
-from vllm.config import MultiModalConfig, VllmConfig
+from vllm.config import VllmConfig
@@ -532,7 +532,6 @@ def __init__(
-        multimodal_config: MultiModalConfig | None = None,
@@ -565,7 +564,6 @@ def __init__(
-            multimodal_config=multimodal_config,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-19
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- 链接: https://github.com/vllm-project/vllm/pull/33063
- 状态/时间: merged / 2026-01-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `dcd80206b7a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+243/-241，可读 patch 2158 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -1159,7 +1159,7 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, forward，涉及 `_parse_and_validate_image_input, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -1159,7 +1159,7 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1159,7 +1159,7 @@ def _parse_and_validate_image_input(
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- 链接: https://github.com/vllm-project/vllm/pull/32064
- 状态/时间: merged / 2026-01-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `a608b4c6c2b9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 151 个文件，+585/-527，可读 patch 2850 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -34,7 +34,7 @@
-from vllm.model_executor.layers.attention.mm_encoder_attention import (
+from vllm.model_executor.layers.attention import (
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33976 - [PaddleOCR-VL] Add BC for transformers 5.0 config

- 链接: https://github.com/vllm-project/vllm/pull/33976
- 状态/时间: merged / 2026-02-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `233b26ab354d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-0，可读 patch 14 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-0 (7 lines); hunks: -994,6 +994,13 @@ def get_placeholder_str(cls, modality: str, i: int) -> str...; symbols: get_placeholder_str, __init__，涉及 `get_placeholder_str, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +7/-0 (7 lines); hunks: -994,6 +994,13 @@ def get_placeholder_str(cls, modality: str, i: int) -> str...; symbols: get_placeholder_str, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -994,6 +994,13 @@ def get_placeholder_str(cls, modality: str, i: int) -> str | None:
+        if hasattr(config, "text_config"):
+            text_config = config.text_config.to_dict()
+            unsafe_keys = ["model_type", "architectures", "tie_word_embeddings"]
+            for key in unsafe_keys:
+                text_config.pop(key, None)
+            config.update(text_config)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34330 - [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder`

- 链接: https://github.com/vllm-project/vllm/pull/34330
- 状态/时间: merged / 2026-02-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `0ab06100f469`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 72 个文件，+131/-27，可读 patch 784 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -204,6 +204,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -204,6 +204,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -204,6 +204,7 @@ def get_dummy_mm_data(
+        mm_processor_kwargs: Mapping[str, object] | None = None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34358 - [Bugfix] Standardize getting number of image patches/tokens

- 链接: https://github.com/vllm-project/vllm/pull/34358
- 状态/时间: merged / 2026-02-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `372b2e762aee`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+320/-332，可读 patch 1617 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-8 (20 lines); hunks: -23,7 +23,7; -147,21 +147,23 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, get_replacement，涉及 `get_num_image_tokens, get_image_size_with_most_features, get_replacement`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +12/-8 (20 lines); hunks: -23,7 +23,7; -147,21 +147,23 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, get_replacement
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -23,7 +23,7 @@
-from transformers import BatchFeature, PretrainedConfig
+from transformers import BaseImageProcessor, BatchFeature, PretrainedConfig
@@ -147,21 +147,23 @@ def get_num_image_tokens(
-        image_processor,
+        image_processor: BaseImageProcessor,
+        mm_kwargs: Mapping[str, object],
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32183 - [MM Encoder] Add Triton ViT attention backend

- 链接: https://github.com/vllm-project/vllm/pull/32183
- 状态/时间: merged / 2026-02-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `71cd89264f6c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+178/-51，可读 patch 400 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-8 (10 lines); hunks: -730,14 +730,7 @@ def __init__(; -805,6 +798,7 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-8 (10 lines); hunks: -730,14 +730,7 @@ def __init__(; -805,6 +798,7 @@ def forward(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -730,14 +730,7 @@ def __init__(
-        if self.attn_backend not in {
-            AttentionBackendEnum.FLASH_ATTN,
-            AttentionBackendEnum.TORCH_SDPA,
-            AttentionBackendEnum.ROCM_AITER_FA,
-        }:
-            raise RuntimeError(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35025 - [Refactor] Simplify dummy data generation

- 链接: https://github.com/vllm-project/vllm/pull/35025
- 状态/时间: merged / 2026-02-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `987506bca63d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 78 个文件，+282/-367，可读 patch 1791 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -206,13 +206,12 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -206,13 +206,12 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -206,13 +206,12 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions] | None = None,
-        mm_processor_kwargs: Mapping[str, object] | None = None,
+        mm_options: Mapping[str, BaseDummyOptions],
-        image_overrides = mm_options.get("image") if mm_options else None
+        image_overrides = mm_options.get("image")
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35284 - [Misc] Standardize handling of `mm_processor_kwargs.size`

- 链接: https://github.com/vllm-project/vllm/pull/35284
- 状态/时间: merged / 2026-02-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `845ee348ef82`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+135/-28，可读 patch 323 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +18/-3 (21 lines); hunks: -155,15 +155,30 @@ def get_num_image_tokens(; symbols: get_num_image_tokens，涉及 `get_num_image_tokens`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +18/-3 (21 lines); hunks: -155,15 +155,30 @@ def get_num_image_tokens(; symbols: get_num_image_tokens
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -155,15 +155,30 @@ def get_num_image_tokens(
+        if self.ctx.model_config.trust_remote_code:
+            # Defined in HF Hub repo
+            min_pixels_key = "min_pixels"
+            max_pixels_key = "max_pixels"
+        else:
+            # Defined in Transformers library (requires v5.0 or above)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +18/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34934 - [Bugfix][CI] fix typos

- 链接: https://github.com/vllm-project/vllm/pull/34934
- 状态/时间: merged / 2026-03-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `6a895197fafa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 98 个文件，+227/-366，可读 patch 1849 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -486,7 +486,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -486,7 +486,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -486,7 +486,7 @@ def forward(
-                squence_len,
+                sequence_len,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36959 - [Bugfix] fix paddleocr crash on some image shape

- 链接: https://github.com/vllm-project/vllm/pull/36959
- 状态/时间: merged / 2026-03-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `4508532fbd29`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+6/-1，可读 patch 22 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +6/-1 (7 lines); hunks: -25,6 +25,7; -249,8 +250,12 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +6/-1 (7 lines); hunks: -25,6 +25,7; -249,8 +250,12 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -25,6 +25,7 @@
+from transformers.image_utils import ChannelDimension
@@ -249,8 +250,12 @@ def _call_hf_processor(
+            final_mm_kwargs = dict(mm_kwargs or {})
+            final_mm_kwargs.setdefault("images_kwargs", {})
+            # vLLM use PIL.Image, always set channel_last
+            final_mm_kwargs["input_data_format"] = ChannelDimension.LAST
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35182 - [Misc] Reorganize inputs

- 链接: https://github.com/vllm-project/vllm/pull/35182
- 状态/时间: merged / 2026-03-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `ba2f0acc2d69`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 142 个文件，+1212/-1342，可读 patch 6002 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -35,6 +35,7; -53,7 +54,6。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -35,6 +35,7; -53,7 +54,6
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -35,6 +35,7 @@
+from vllm.inputs import MultiModalDataDict
@@ -53,7 +54,6 @@
-    MultiModalDataDict,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38232 - [Fix] Remove unused packing_position_embedding from PaddleOCRVL for better checkpoint compatibility

- 链接: https://github.com/vllm-project/vllm/pull/38232
- 状态/时间: merged / 2026-03-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `0f5b5260401e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+18/-19，可读 patch 58 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +18/-19 (37 lines); hunks: -409,7 +409,6 @@ def __init__(self, config: PretrainedConfig):; -501,24 +500,22 @@ def forward(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +18/-19 (37 lines); hunks: -409,7 +409,6 @@ def __init__(self, config: PretrainedConfig):; -501,24 +500,22 @@ def forward(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -409,7 +409,6 @@ def __init__(self, config: PretrainedConfig):
-        self.packing_position_embedding = nn.Embedding(32768, self.embed_dim)
@@ -501,24 +500,22 @@ def forward(
-            if interpolate_pos_encoding and image_grid_thw is not None:
-                start = 0
-                tmp_embeddings = list()
-                for image_grid in image_grid_thw:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +18/-19
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38629 - [Fix] handle PaddleOCR-VL image processor max_pixels across Transformers v4/v5

- 链接: https://github.com/vllm-project/vllm/pull/38629
- 状态/时间: merged / 2026-03-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `b6e636c12c28`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-1，可读 patch 15 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-1 (8 lines); hunks: -200,7 +200,13 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features，涉及 `get_image_size_with_most_features`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +7/-1 (8 lines); hunks: -200,7 +200,13 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -200,7 +200,13 @@ def get_image_size_with_most_features(self) -> ImageSize:
-        max_num_tokens = image_processor.max_pixels // (factor**2)
+        if self.ctx.model_config.trust_remote_code:
+            # Defined in HF Hub repo
+            max_pixels = image_processor.max_pixels
+        else:
+            # Defined in Transformers library (requires v5.0 or above)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #39888 - [Model] Use mm_features to compute mrope positions for PaddleOCR-VL

- 链接: https://github.com/vllm-project/vllm/pull/39888
- 状态/时间: merged / 2026-04-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `4269b794091c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+266/-94，可读 patch 397 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_paddleocr_vl_mrope.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig, make_model，涉及 `_force_cpu_default_device, DummyVisionConfig, DummyConfig`；`vllm/model_executor/models/paddleocr_vl.py` modified +56/-94 (150 lines); hunks: -15,7 +15,7; -1056,121 +1056,83 @@ def compute_logits(; symbols: compute_logits, iter_mm_grid_thw, get_mrope_input_positions, _parse_and_validate_image_input，涉及 `compute_logits, iter_mm_grid_thw, get_mrope_input_positions`。
- 代码 diff 细节:
  - `tests/model_executor/test_paddleocr_vl_mrope.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig, make_model
  - `vllm/model_executor/models/paddleocr_vl.py` modified +56/-94 (150 lines); hunks: -15,7 +15,7; -1056,121 +1056,83 @@ def compute_logits(; symbols: compute_logits, iter_mm_grid_thw, get_mrope_input_positions, _parse_and_validate_image_input
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -0,0 +1,210 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from dataclasses import dataclass, field
+import pytest
+import torch
+from vllm.model_executor.models.paddleocr_vl import (
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -15,7 +15,7 @@
-from collections.abc import Iterable, Mapping, Sequence
+from collections.abc import Iterable, Iterator, Mapping, Sequence
@@ -1056,121 +1056,83 @@ def compute_logits(
+    def iter_mm_grid_thw(
+        self, mm_features: list[MultiModalFeatureSpec]
+    ) -> Iterator[tuple[int, int, int, int, float]]:
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_paddleocr_vl_mrope.py` added +210/-0
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +56/-94
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_paddleocr_vl_mrope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42280 - [Model] Fix missing `maybe_prefix`

- 链接: https://github.com/vllm-project/vllm/pull/42280
- 状态/时间: merged / 2026-05-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `9efdddca283c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+49/-29，可读 patch 302 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -895,7 +895,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -895,7 +895,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -895,7 +895,7 @@ def __init__(
-            prefix=f"{prefix}.vision_model",
+            prefix=maybe_prefix(prefix, "vision_model"),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43167 - Remove KV cache scale boilerplate from model weight loading methods

- 链接: https://github.com/vllm-project/vllm/pull/43167
- 状态/时间: merged / 2026-06-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `62215e72c6ff`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+88/-731，可读 patch 1251 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -944,21 +944,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -944,21 +944,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -944,21 +944,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-            if self.quant_config is not None and (
-                scale_name := self.quant_config.get_cache_scale(name)
-            ):
-                param = params_dict[scale_name]
-                weight_loader = getattr(
-                    param,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47058 - Remove more unnecessary `load_weights` methods

- 链接: https://github.com/vllm-project/vllm/pull/47058
- 状态/时间: merged / 2026-06-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `1ab952293587`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 63 个文件，+1028/-3778，可读 patch 6594 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +21/-54 (75 lines); hunks: -48,10 +48,6; -81,7 +77,6; symbols: forward, SiglipVisionModel, __init__, load_weights，涉及 `forward, SiglipVisionModel, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +21/-54 (75 lines); hunks: -48,10 +48,6; -81,7 +77,6; symbols: forward, SiglipVisionModel, __init__, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -48,10 +48,6 @@
-from vllm.model_executor.model_loader.weight_utils import (
-    default_weight_loader,
-    maybe_remap_kv_scale_name,
-)
@@ -81,7 +77,6 @@
-    is_pp_missing_parameter,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +21/-54
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52369 - [Perf] Avoid more GPU CPU syncs in multimodal encoders

- 链接: https://github.com/vllm-project/vllm/pull/52369
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `3e3ceb1961d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+81/-72，可读 patch 338 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-5 (16 lines); hunks: -68,6 +68,7; -800,16 +801,18 @@ def forward(; symbols: forward, encode_image，涉及 `forward, encode_image`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +11/-5 (16 lines); hunks: -68,6 +68,7; -800,16 +801,18 @@ def forward(; symbols: forward, encode_image
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -68,6 +68,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -800,16 +801,18 @@ def forward(
-        max_grid_size = pids.max() + 1
+        # The ids are built from the grids above, so `h`/`w` bound them
+        # and the table size is known on the host.
+        max_grid_size = max(max(h, w) for _, h, w in flatten_image_grid_thw)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52827 - [MM] Keep more metadata tensors on CPU

- 链接: https://github.com/vllm-project/vllm/pull/52827
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `deeeae75d0e4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+148/-83，可读 patch 592 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -279,7 +279,7 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, _get_prompt_updates，涉及 `_get_mm_fields_config, _get_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -279,7 +279,7 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, _get_prompt_updates
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -279,7 +279,7 @@ def _get_mm_fields_config(
-            image_grid_thw=MultiModalFieldConfig.batched("image"),
+            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53106 - Reduce `AutoWeightsLoader` kwargs

- 链接: https://github.com/vllm-project/vllm/pull/53106
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `1fe3a1571ac6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 84 个文件，+578/-569，可读 patch 2465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-13 (24 lines); hunks: -887,7 +887,16 @@ class SiglipVisionModel(nn.Module):; -934,18 +943,7 @@ def forward(; symbols: SiglipVisionModel, __init__, forward, load_weights，涉及 `SiglipVisionModel, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +11/-13 (24 lines); hunks: -887,7 +887,16 @@ class SiglipVisionModel(nn.Module):; -934,18 +943,7 @@ def forward(; symbols: SiglipVisionModel, __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -887,7 +887,16 @@ class SiglipVisionModel(nn.Module):
-        }
+        },
+        # The SigLIP attention pooling head and packing pos embedding are
+        # present in the checkpoint but absent from this vision tower.
+        orig_to_new_substr={
+            "head.attention": None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-13
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53093 - [MM] Remove text components from ProcessorInputs

- 链接: https://github.com/vllm-project/vllm/pull/53093
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `b00f475f09b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 92 个文件，+220/-806，可读 patch 2780 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -249,7 +249,6 @@ def _call_hf_processor(; -259,7 +258,7 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -249,7 +249,6 @@ def _call_hf_processor(; -259,7 +258,7 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -249,7 +249,6 @@ def _call_hf_processor(
-        tok_kwargs: Mapping[str, object],
@@ -259,7 +258,7 @@ def _call_hf_processor(
-                dict(**mm_kwargs, **tok_kwargs),
+                mm_kwargs,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53275
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `0b19ebcacd0e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 90 个文件，+1810/-1668，可读 patch 5614 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +29/-24 (53 lines); hunks: -244,32 +244,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main，涉及 `get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +29/-24 (53 lines); hunks: -244,32 +244,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -244,32 +244,37 @@ def get_dummy_mm_data(
-    def _call_hf_processor(
+    def _apply_hf_processor_main(
-        prompt: str,
-        mm_data: Mapping[str, object],
-        mm_kwargs: Mapping[str, object],
+        mm_items: MultiModalDataItems,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +29/-24
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54169 - [Mypy] Fix mypy typing for P models

- 链接: https://github.com/vllm-project/vllm/pull/54169
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `784cac7c424d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+126/-45，可读 patch 509 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-14 (34 lines); hunks: -412,8 +412,8 @@ def __init__(self, config: PretrainedConfig):; -469,7 +469,7 @@ def fetch_position_embedding_lfu_cache(; symbols: __init__, fetch_position_embedding_lfu_cache, forward，涉及 `__init__, fetch_position_embedding_lfu_cache, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +20/-14 (34 lines); hunks: -412,8 +412,8 @@ def __init__(self, config: PretrainedConfig):; -469,7 +469,7 @@ def fetch_position_embedding_lfu_cache(; symbols: __init__, fetch_position_embedding_lfu_cache, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -412,8 +412,8 @@ def __init__(self, config: PretrainedConfig):
-        self.cache_position_embedding = dict()
-        self.cache_position_count = dict()
+        self.cache_position_embedding: dict[tuple[int, int], torch.Tensor] = {}
+        self.cache_position_count: dict[tuple[int, int], int] = {}
@@ -469,7 +469,7 @@ def fetch_position_embedding_lfu_cache(
-                key=self.cache_position_count.get,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-14
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55202 - [Perf] Ensure async h2d copies are pinned in more places

- 链接: https://github.com/vllm-project/vllm/pull/55202
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `8277c42e4c74`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 21 个文件，+206/-73，可读 patch 694 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-5 (17 lines); hunks: -68,7 +68,7; -1136,10 +1136,17 @@ def encode_image(; symbols: encode_image，涉及 `encode_image`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +12/-5 (17 lines); hunks: -68,7 +68,7; -1136,10 +1136,17 @@ def encode_image(; symbols: encode_image
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -68,7 +68,7 @@
-from vllm.utils.torch_utils import async_tensor_h2d
+from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
@@ -1136,10 +1136,17 @@ def encode_image(
-        # Both are built on the host; stage them over non-blocking.
-        siglip_position_ids = torch.concat(siglip_position_ids, dim=0).to(
-            pixel_values.device, non_blocking=True
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- 链接: https://github.com/vllm-project/vllm/pull/52136
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `8c1557a79c53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2002 个文件，+15050/-14295，可读 patch 84301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -99,7 +99,6 @@ def smart_resize(; -1015,14 +1014,14 @@ def compute_logits(; symbols: smart_resize, compute_logits, iter_mm_grid_thw，涉及 `smart_resize, compute_logits, iter_mm_grid_thw`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -99,7 +99,6 @@ def smart_resize(; -1015,14 +1014,14 @@ def compute_logits(; symbols: smart_resize, compute_logits, iter_mm_grid_thw
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -99,7 +99,6 @@ def smart_resize(
@@ -1015,14 +1014,14 @@ def compute_logits(
-        """
-        Iterate over multimodal features and yield grid information.
+        """Iterate over multimodal features and yield grid information.
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53610
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `0b9e018fb941`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 74 个文件，+1056/-1331，可读 patch 4358 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-19 (39 lines); hunks: -243,36 +243,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _apply_hf_processor_main, _get_hf_mm_text，涉及 `get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _apply_hf_processor_main`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +20/-19 (39 lines); hunks: -243,36 +243,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _apply_hf_processor_main, _get_hf_mm_text
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -243,36 +243,37 @@ def get_dummy_mm_data(
-    def _apply_hf_processor_main(
+    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
+        return self.dummy_inputs.get_dummy_text(mm_counts)
+    def _call_hf_processor(
-        mm_items: MultiModalDataItems,
-        hf_processor_mm_kwargs: Mapping[str, object],
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-19
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57576 - [Multimodal] Type dummy options per modality

- 链接: https://github.com/vllm-project/vllm/pull/57576
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `8a5cf5438728`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 93 个文件，+461/-720，可读 patch 3441 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +4/-7 (11 lines); hunks: -32,7 +32,7; -223,19 +223,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +4/-7 (11 lines); hunks: -32,7 +32,7; -223,19 +223,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -32,7 +32,7 @@
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import MultiModalDummyOptions
@@ -223,19 +223,16 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions],
+        mm_options: MultiModalDummyOptions,
-        num_images = mm_counts.get("image", 0)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +4/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58550 - [Chore] Use Transformers v5 names and drop redundant processor `use_fast`

- 链接: https://github.com/vllm-project/vllm/pull/58550
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `d881812500b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 218 个文件，+869/-813，可读 patch 6698 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-7 (14 lines); hunks: -23,7 +23,7; -318,8 +318,8 @@ def get_replacement(item_idx: int, image_processor):; symbols: get_replacement, Projector, __init__, PaddleOCRImagePixelInputs，涉及 `get_replacement, Projector, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +7/-7 (14 lines); hunks: -23,7 +23,7; -318,8 +318,8 @@ def get_replacement(item_idx: int, image_processor):; symbols: get_replacement, Projector, __init__, PaddleOCRImagePixelInputs
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -23,7 +23,7 @@
-from transformers import BaseImageProcessor, BatchFeature, PretrainedConfig
+from transformers import BaseImageProcessor, BatchFeature, PreTrainedConfig
@@ -318,8 +318,8 @@ def get_replacement(item_idx: int, image_processor):
-        text_config: PretrainedConfig,
-        vision_config: PretrainedConfig,
+        text_config: PreTrainedConfig,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #60120 - [Refactor] Remove dead code multiple places

- 链接: https://github.com/vllm-project/vllm/pull/60120
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `3709632ff294`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+0/-203，可读 patch 312 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-21 (21 lines); hunks: -455,27 +455,6 @@ def interpolate_pos_encoding(; symbols: interpolate_pos_encoding, fetch_position_embedding_lfu_cache, forward，涉及 `interpolate_pos_encoding, fetch_position_embedding_lfu_cache, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-21 (21 lines); hunks: -455,27 +455,6 @@ def interpolate_pos_encoding(; symbols: interpolate_pos_encoding, fetch_position_embedding_lfu_cache, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -455,27 +455,6 @@ def interpolate_pos_encoding(
-    def fetch_position_embedding_lfu_cache(
-        self, embeddings: torch.Tensor, h: int, w: int, max_cache: int = 20
-    ):
-        grid = (h, w)
-        if grid in self.cache_position_embedding:
-            self.cache_position_count[grid] += 1
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-21
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #61458 - [Perf][Model] Batch PaddleOCR-VL vision encoder and projector

- 链接: https://github.com/vllm-project/vllm/pull/61458
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `3a5a6b11a3d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+48/-64，可读 patch 185 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +48/-64 (112 lines); hunks: -258,28 +258,18 @@ def _call_hf_processor(; -347,12 +337,12 @@ def forward(; symbols: _call_hf_processor, _postprocess_hf_mm_data, _get_mm_fields_config, forward，涉及 `_call_hf_processor, _postprocess_hf_mm_data, _get_mm_fields_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +48/-64 (112 lines); hunks: -258,28 +258,18 @@ def _call_hf_processor(; -347,12 +337,12 @@ def forward(; symbols: _call_hf_processor, _postprocess_hf_mm_data, _get_mm_fields_config, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -258,28 +258,18 @@ def _call_hf_processor(
-    def _postprocess_hf_mm_data(
-        self,
-        hf_data: Mapping[str, object],
-        hf_kwargs: Mapping[str, object],
-        processed_data: BatchFeature,
-    ) -> BatchFeature:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +48/-64
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #61302 - [Doc] Host model recipes in recipes/

- 链接: https://github.com/vllm-project/vllm/pull/61302
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`；关联提交 `b51564864122`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 193 个文件，+44859/-6，可读 patch 45089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` added +204/-0 (204 lines); hunks: -0,0 +1,204；`recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` added +190/-0 (190 lines); hunks: -0,0 +1,190；`recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` added +187/-0 (187 lines); hunks: -0,0 +1,187。
- 代码 diff 细节:
  - `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` added +204/-0 (204 lines); hunks: -0,0 +1,204
  - `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` added +190/-0 (190 lines); hunks: -0,0 +1,190
  - `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` added +187/-0 (187 lines); hunks: -0,0 +1,187
- 关键代码摘录:

```diff
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml
@@ -0,0 +1,204 @@
+meta:
+  title: "PaddleOCR-VL-1.5"
+  slug: "paddleocr-vl-1.5"
+  provider: "PaddlePaddle"
+  description: "PaddleOCR-VL-1.5 (0.9B) — next-gen compact VLM for document parsing; adds text spotting, seal recognition, and Tibetan/Bengali"
+  date_added: 2026-05-11
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL.yaml
@@ -0,0 +1,190 @@
+meta:
+  title: "PaddleOCR-VL"
+  slug: "paddleocr-vl"
+  provider: "PaddlePaddle"
+  description: "PaddleOCR-VL (0.9B) — compact vision-language model for document parsing, OCR, tables, formulas, charts"
+  date_added: 2025-11-04
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml
@@ -0,0 +1,187 @@
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` added +204/-0; `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` added +190/-0; `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` added +187/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55485 - [MyPy][4/N] Fix mypy errors in medium-hard tests/ dirs

- 链接: https://github.com/vllm-project/vllm/pull/55485
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_paddleocr_vl_mrope.py`；关联提交 `cc8a41f32842`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+1135/-674，可读 patch 5375 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_paddleocr_vl_mrope.py` modified +3/-1 (4 lines); hunks: -42,7 +42,9 @@ class DummyConfig:; symbols: DummyConfig, make_model，涉及 `DummyConfig, make_model`；`vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0 (8 lines); hunks: -672,10 +672,18 @@ def get_warmup_keys(; symbols: get_warmup_keys, TritonKernelDispatcher, __call__, register_warmup，涉及 `get_warmup_keys, TritonKernelDispatcher, __call__`；`vllm/renderers/params.py` modified +17/-3 (20 lines); hunks: -1,7 +1,7; -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None,...; symbols: _validate_tokens, apply_post_tokenization，涉及 `_validate_tokens, apply_post_tokenization`；`vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3 (4 lines); hunks: -238,9 +238,7 @@ class EMABackpressureDetector(BackpressureDetector):; symbols: EMABackpressureDetector, default_config，涉及 `EMABackpressureDetector, default_config`。
- 代码 diff 细节:
  - `tests/model_executor/test_paddleocr_vl_mrope.py` modified +3/-1 (4 lines); hunks: -42,7 +42,9 @@ class DummyConfig:; symbols: DummyConfig, make_model
  - `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0 (8 lines); hunks: -672,10 +672,18 @@ def get_warmup_keys(; symbols: get_warmup_keys, TritonKernelDispatcher, __call__, register_warmup
  - `vllm/renderers/params.py` modified +17/-3 (20 lines); hunks: -1,7 +1,7; -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None,...; symbols: _validate_tokens, apply_post_tokenization
  - `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3 (4 lines); hunks: -238,9 +238,7 @@ class EMABackpressureDetector(BackpressureDetector):; symbols: EMABackpressureDetector, default_config
  - `vllm/v1/metrics/ray_wrappers.py` modified +2/-1 (3 lines); hunks: -2,6 +2,7; -58,7 +59,7 @@ def _build_tags(self, *labels, **labelskwargs) -> dict[str, str]:; symbols: _build_tags, labels
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -42,7 +42,9 @@ class DummyConfig:
-    model = object.__new__(PaddleOCRVLForConditionalGeneration)
+    model = object.__new__(
+        PaddleOCRVLForConditionalGeneration  # type: ignore[type-abstract]  # protocol attrs unset
+    )
diff -- vllm/model_executor/warmup/jit_warmup_triton_helper.py
@@ -672,10 +672,18 @@ def get_warmup_keys(
+    __name__: str
+    def get_warmup_keys(
+        self, *, vllm_config: Any | None = None, **kwargs: Any
+    ) -> list[TritonCompileKey]: ...
+    def compile(self, compile_key: TritonCompileKey) -> None: ...
diff -- vllm/renderers/params.py
@@ -1,7 +1,7 @@
-from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast
+from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, overload
@@ -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None, tokens: _S) -> _S:
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_paddleocr_vl_mrope.py` modified +3/-1
  - runtime: `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0; `vllm/renderers/params.py` modified +17/-3; `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3; `vllm/v1/metrics/ray_wrappers.py` modified +2/-1; `vllm/assets/audio.py` modified +1/-1; `vllm/engine/protocol.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_paddleocr_vl_mrope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #61838 - [Perf][Model] Support torch.compile for the PaddleOCR-VL vision encoder

- 链接: https://github.com/vllm-project/vllm/pull/61838
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `0ca531ba64c6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+49/-0，可读 patch 70 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +13/-0 (13 lines); hunks: -31,6 +31,10; -649,6 +653,15 @@ def forward(self, seqlen: int) -> torch.Tensor:; symbols: forward, SiglipEncoderLayer, __init__，涉及 `forward, SiglipEncoderLayer, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +13/-0 (13 lines); hunks: -31,6 +31,10; -649,6 +653,15 @@ def forward(self, seqlen: int) -> torch.Tensor:; symbols: forward, SiglipEncoderLayer, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -31,6 +31,10 @@
+from vllm.compilation.decorators import (
+    should_torch_compile_mm_encoder,
+    support_torch_compile,
+)
@@ -649,6 +653,15 @@ def forward(self, seqlen: int) -> torch.Tensor:
+@support_torch_compile(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +13/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`, `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `1bd28e713bb9`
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

### PR #67297 - [Perf] Use `slots=True` on all internal dataclasses

- 链接: https://github.com/vllm-project/vllm/pull/67297
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_paddleocr_vl_mrope.py`；关联提交 `ce72586f8ade`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 526 个文件，+995/-966，可读 patch 8539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_paddleocr_vl_mrope.py` modified +2/-2 (4 lines); hunks: -26,13 +26,13 @@ def _force_cpu_default_device():; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig，涉及 `_force_cpu_default_device, DummyVisionConfig, DummyConfig`；`vllm/entrypoints/pooling/types.py` modified +8/-8 (16 lines); hunks: -78,20 +78,20; -130,7 +130,7 @@ class PoolingServeContext(Generic[PoolingRequestT]):; symbols: ChunkedEmbeddingMetadata, LateChunkingSlot, PoolingServeContext, OfflineInputsContext，涉及 `ChunkedEmbeddingMetadata, LateChunkingSlot, PoolingServeContext`；`vllm/multimodal/processing/processor.py` modified +7/-7 (14 lines); hunks: -89,7 +89,7 @@ def __call__(; -172,7 +172,7 @@ def end() -> PromptIndex:; symbols: __call__, PromptIndex, end, PromptUpdateDetails，涉及 `__call__, PromptIndex, end`；`vllm/transformers_utils/processors/mimo_v2_omni.py` modified +6/-6 (12 lines); hunks: -48,15 +48,15; -73,14 +73,14 @@ class VideoInput:; symbols: ImageInput, VideoInput, AudioInput, VideoAudioInput，涉及 `ImageInput, VideoInput, AudioInput`。
- 代码 diff 细节:
  - `tests/model_executor/test_paddleocr_vl_mrope.py` modified +2/-2 (4 lines); hunks: -26,13 +26,13 @@ def _force_cpu_default_device():; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig
  - `vllm/entrypoints/pooling/types.py` modified +8/-8 (16 lines); hunks: -78,20 +78,20; -130,7 +130,7 @@ class PoolingServeContext(Generic[PoolingRequestT]):; symbols: ChunkedEmbeddingMetadata, LateChunkingSlot, PoolingServeContext, OfflineInputsContext
  - `vllm/multimodal/processing/processor.py` modified +7/-7 (14 lines); hunks: -89,7 +89,7 @@ def __call__(; -172,7 +172,7 @@ def end() -> PromptIndex:; symbols: __call__, PromptIndex, end, PromptUpdateDetails
  - `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +6/-6 (12 lines); hunks: -48,15 +48,15; -73,14 +73,14 @@ class VideoInput:; symbols: ImageInput, VideoInput, AudioInput, VideoAudioInput
  - `vllm/model_executor/kernels/mhc/tilelang_kernels.py` modified +5/-5 (10 lines); hunks: -1142,7 +1142,7 @@ def hc_head_fuse_tilelang(; -1289,7 +1289,7 @@ def __call__(; symbols: hc_head_fuse_tilelang, HcPrenormGemmTileLangKernel, CompileKey, __call__
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -26,13 +26,13 @@ def _force_cpu_default_device():
-@dataclass
+@dataclass(slots=True)
-@dataclass
+@dataclass(slots=True)
diff -- vllm/entrypoints/pooling/types.py
@@ -78,20 +78,20 @@
-@dataclass(kw_only=True)
+@dataclass(kw_only=True, slots=True)
-@dataclass
+@dataclass(slots=True)
-@dataclass(kw_only=True)
+@dataclass(kw_only=True, slots=True)
diff -- vllm/multimodal/processing/processor.py
@@ -89,7 +89,7 @@ def __call__(
-@dataclass
+@dataclass(slots=True)
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_paddleocr_vl_mrope.py` modified +2/-2
  - runtime: `vllm/entrypoints/pooling/types.py` modified +8/-8; `vllm/multimodal/processing/processor.py` modified +7/-7; `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +6/-6; `vllm/model_executor/kernels/mhc/tilelang_kernels.py` modified +5/-5; `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +5/-5; `vllm/models/deepseek_v4/nvidia/ops/sparse_attn_compress_cutedsl.py` modified +5/-5
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_paddleocr_vl_mrope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #69087 - [Model] Migrate ERNIE 4.5 to Transformers backend

- 链接: https://github.com/vllm-project/vllm/pull/69087
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `d9bfe86b9fe1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+32/-76，可读 patch 198 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-16 (36 lines); hunks: -23,7 +23,14; -75,13 +82,12; symbols: get_placeholder_str, __init__，涉及 `get_placeholder_str, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +20/-16 (36 lines); hunks: -23,7 +23,14; -75,13 +82,12; symbols: get_placeholder_str, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -23,7 +23,14 @@
-from transformers import BaseImageProcessor, BatchFeature, PreTrainedConfig
+from transformers import (
+    AutoModel,
+    BaseImageProcessor,
+    BatchFeature,
+    PaddleOCRTextConfig,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-16
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #69975 - [Refactor] Remove dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/69975
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `848b88cdebd0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1/-432，可读 patch 642 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -410,7 +410,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -410,7 +410,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -410,7 +410,6 @@ def __init__(self, config: PreTrainedConfig):
-        self.cache_position_embedding: dict[tuple[int, int], torch.Tensor] = {}
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65894 - [Docs] Prepare PaddleOCR-VL recipe for the Ascend owner overlay

- 链接: https://github.com/vllm-project/vllm/pull/65894
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`；关联提交 `18936e9e24c7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+17/-52，可读 patch 128 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +16/-51 (67 lines); hunks: -4,7 +4,7 @@ meta:; -28,10 +28,14 @@ model:。
- 代码 diff 细节:
  - `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +16/-51 (67 lines); hunks: -4,7 +4,7 @@ meta:; -28,10 +28,14 @@ model:
- 关键代码摘录:

```diff
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-04-17
+  date_updated: 2026-11-05
@@ -28,10 +28,14 @@ model:
+    optional: true
+    brand: NVIDIA
-    command: 'uv pip install -U "paddleocr[doc-parser]"'
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +16/-51
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #70955 - [Feature][LoRA] Add SupportsLoRA and tower/connector LoRA for PaddleOCR-VL

- 链接: https://github.com/vllm-project/vllm/pull/70955
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `f1e141970167`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+104/-46，可读 patch 232 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +103/-45 (148 lines); hunks: -52,6 +52,7; -63,6 +64,7; symbols: __init__, forward, PaddleOCRImagePixelInputs，涉及 `__init__, forward, PaddleOCRImagePixelInputs`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +103/-45 (148 lines); hunks: -52,6 +52,7; -63,6 +64,7; symbols: __init__, forward, PaddleOCRImagePixelInputs
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -52,6 +52,7 @@
+    ColumnParallelLinear,
@@ -63,6 +64,7 @@
+    MultiModalKwargsItem,
@@ -82,7 +84,13 @@
-from .interfaces import MultiModalEmbeddings, SupportsMRoPE, SupportsMultiModal
+from .interfaces import (
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +103/-45
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- 链接: https://github.com/vllm-project/vllm/pull/72092
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `b0372ea0b95e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 130 个文件，+54/-799，可读 patch 2348 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -424,7 +424,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -424,7 +424,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -424,7 +424,6 @@ def __init__(self, config: PreTrainedConfig):
-        self.cache_position_count: dict[tuple[int, int], int] = {}
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/paddleocr_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #73811 - [Recipes] Drop --trust-remote-code from PaddleOCR-VL recipes

- 链接: https://github.com/vllm-project/vllm/pull/73811
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`；关联提交 `20c2094c5ae9`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+0/-6，可读补丁 48 行。

- `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` modified +0/-3 (3 lines); hunks: -18,7 +18,6 @@ model:; -116,7 +115,6 @@ guide: |
- `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` modified +0/-2 (2 lines); hunks: -19,7 +19,6 @@ model:; -106,7 +105,6 @@ guide: |
- `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +0/-1 (1 lines); hunks: -17,7 +17,6 @@ model:

```diff
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml
@@ -18,7 +18,6 @@ model:
-    - "--trust-remote-code"
@@ -116,7 +115,6 @@ guide: |
-    --trust-remote-code \
@@ -128,7 +126,6 @@ guide: |
-    --trust-remote-code \
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml
@@ -19,7 +19,6 @@ model:
-    - "--trust-remote-code"
@@ -106,7 +105,6 @@ guide: |
-    --trust-remote-code \
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL.yaml
@@ -17,7 +17,6 @@ model:
-    - "--trust-remote-code"
```

### PR #74909 - [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder

- 链接: https://github.com/vllm-project/vllm/pull/74909
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `a77e54fa180c`
- 自动提取（不是人工审计）: GitHub files API，47 个文件，+636/-1054，可读补丁 3062 行。

- `vllm/model_executor/models/paddleocr_vl.py` modified +8/-19 (27 lines); hunks: -38,10 +38,6; -51,6 +47,7; symbols: forward, SiglipEncoderLayer, __init__

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,10 +38,6 @@
-from vllm.compilation.decorators import (
-    should_torch_compile_mm_encoder,
-    support_torch_compile,
-)
@@ -51,6 +47,7 @@
+from vllm.model_executor.layers.layernorm import LayerNorm
```

### PR #49062 - [Bugfix][Model] Remove redundant all_gather_interleave in ViT split_qkv

- 链接: https://github.com/vllm-project/vllm/pull/49062
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `4ac5868dad51`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+0/-59，可读补丁 94 行。

- `vllm/model_executor/models/paddleocr_vl.py` modified +0/-29 (29 lines); hunks: -516,25 +516,6 @@ def forward(; -586,19 +567,9 @@ def __init__(; symbols: forward, all_gather_interleave, SiglipAttention, __init__

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -516,25 +516,6 @@ def forward(
-def all_gather_interleave(local_tensor: torch.Tensor, hidden_size: int, tp_size: int):
-    """All-gather the input tensor interleavely across model parallel group."""
-    import torch.distributed as dist
-    gathered_tensors = [torch.zeros_like(local_tensor) for _ in range(tp_size)]
-    dist.all_gather(
-        gathered_tensors, local_tensor, group=parallel_state.get_tp_group().device_group
```

### PR #74447 - [Perf][Model] Reuse vision RoPE tables and rotate Q/K in place for PaddleOCR-VL

- 链接: https://github.com/vllm-project/vllm/pull/74447
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `3ab0e95d0e9c`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+78/-14，可读补丁 182 行。

- `vllm/model_executor/models/paddleocr_vl.py` modified +45/-14 (59 lines); hunks: -38,6 +38,7; -76,6 +77,7; symbols: __init__, split_qkv, forward
- `tests/model_executor/test_paddleocr_vl_mrope.py` modified +33/-0 (33 lines); hunks: -4,16 +4,19; -210,3 +213,33 @@ def test_get_mrope_input_positions_image_at_start():; symbols: test_get_mrope_input_positions_image_at_start, test_paddleocr_vision_rope

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,6 +38,7 @@
+from vllm import _custom_ops as ops
@@ -76,6 +77,7 @@
+from vllm.platforms import current_platform
@@ -566,17 +568,7 @@ def __init__(
-        seq_len, bs, _ = qkv.shape
-        q, k, v = qkv.chunk(3, dim=2)
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -4,16 +4,19 @@
+from transformers import SiglipVisionConfig
+    SiglipEncoder,
+from vllm.platforms import current_platform
@@ -210,3 +213,33 @@ def test_get_mrope_input_positions_image_at_start():
+@torch.no_grad()
+def test_paddleocr_vision_rope(default_vllm_config, dist_init):
```

### PR #74223 - [MM][Perf] Enable encoder CUDA Graphs for PaddleOCR-VL

- 链接: https://github.com/vllm-project/vllm/pull/74223
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `e39b6b518780`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+684/-189，可读补丁 1052 行。

- `vllm/model_executor/models/paddleocr_vl.py` modified +350/-183 (533 lines); hunks: -15,9 +15,9; -33,9 +33,6; symbols: smart_resize, forward, forward_packed, PaddleOCRImagePixelInputs
- `tests/model_executor/test_paddleocr_vl_mrope.py` modified +15/-6 (21 lines); hunks: -8,7 +8,7; -221,7 +221,8 @@ def test_paddleocr_vision_rope(default_vllm_config, dist_init):; symbols: test_paddleocr_vision_rope, run_encoder

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -15,9 +15,9 @@
-from collections.abc import Iterable, Iterator, Mapping, Sequence
+from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
-from typing import Annotated, Literal
+from typing import Annotated, Any, Literal
@@ -33,9 +33,6 @@
-from transformers.modeling_outputs import (
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -8,7 +8,7 @@
-    SiglipEncoder,
+    SiglipVisionTransformer,
@@ -221,7 +221,8 @@ def test_paddleocr_vision_rope(default_vllm_config, dist_init):
-        encoder = SiglipEncoder(config)
+        vision = SiglipVisionTransformer(config)
+        encoder = vision.encoder
```

### PR #77158 - [MM][Perf] Capture exact encoder token budgets for PaddleOCR-VL

- 链接: https://github.com/vllm-project/vllm/pull/77158
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/paddleocr_vl.py`；关联提交 `b279cf7c8569`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+2/-2，可读补丁 11 行。

- `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -1275,8 +1275,8 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: prepare_encoder_cudagraph_capture_inputs

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1275,8 +1275,8 @@ def prepare_encoder_cudagraph_capture_inputs(
-        per_item_output = (token_budget + max_batch_size - 1) // max_batch_size
-        grid_config = [(1, m, per_item_output * m) for _ in range(max_batch_size)]
+        # Capture the exact token budget; cu_seqlens is padded separately.
+        grid_config = [(1, m, token_budget * m)]
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
