# vLLM Qwen VLM/Omni/ASR 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `examples/generate/multimodal/qwen2_5_omni/README.md` | 未匹配到收录的 PR |
| `examples/generate/multimodal/qwen2_5_omni/only_thinker.py` | 未匹配到收录的 PR |
| `examples/generate/multimodal/qwen3_omni/only_thinker.py` | 未匹配到收录的 PR |
| `examples/pooling/embed/template/dse_qwen2_vl.jinja` | 未匹配到收录的 PR |
| `examples/pooling/score/template/qwen3_vl_reranker.jinja` | [#31890](https://github.com/vllm-project/vllm/pull/31890) |
| `recipes/models/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16.yaml` | 未匹配到收录的 PR |
| `tests/entrypoints/unit_tests/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py` | 未匹配到收录的 PR |
| `tests/model_executor/test_qwen3_asr_mrope.py` | 未匹配到收录的 PR |
| `tests/model_executor/test_qwen3_omni.py` | [#27721](https://github.com/vllm-project/vllm/pull/27721), [#52560](https://github.com/vllm-project/vllm/pull/52560), [#54886](https://github.com/vllm-project/vllm/pull/54886), [#56011](https://github.com/vllm-project/vllm/pull/56011), [#56600](https://github.com/vllm-project/vllm/pull/56600), [#57044](https://github.com/vllm-project/vllm/pull/57044), [#68099](https://github.com/vllm-project/vllm/pull/68099), [#68200](https://github.com/vllm-project/vllm/pull/68200) |
| `tests/model_executor/test_qwen3_omni_mrope.py` | [#58890](https://github.com/vllm-project/vllm/pull/58890), [#59842](https://github.com/vllm-project/vllm/pull/59842) |
| `tests/model_executor/test_qwen3_vl_mrope.py` | [#68270](https://github.com/vllm-project/vllm/pull/68270), [#75854](https://github.com/vllm-project/vllm/pull/75854) |
| `tests/model_executor/test_qwen_vl_triton_warmup.py` | 未匹配到收录的 PR |
| `tests/models/multimodal/generation/test_qwen2_5_vl.py` | [#40830](https://github.com/vllm-project/vllm/pull/40830), [#47736](https://github.com/vllm-project/vllm/pull/47736), [#48072](https://github.com/vllm-project/vllm/pull/48072), [#66432](https://github.com/vllm-project/vllm/pull/66432) |
| `tests/models/multimodal/generation/test_qwen2_vl.py` | 未匹配到收录的 PR |
| `tests/models/multimodal/generation/test_qwen3_asr.py` | [#68083](https://github.com/vllm-project/vllm/pull/68083) |
| `tests/models/multimodal/generation/test_qwen3_vl.py` | [#68270](https://github.com/vllm-project/vllm/pull/68270), [#68314](https://github.com/vllm-project/vllm/pull/68314), [#75729](https://github.com/vllm-project/vllm/pull/75729), [#75854](https://github.com/vllm-project/vllm/pull/75854) |
| `tests/models/multimodal/generation/test_transformers_omni.py` | [#60648](https://github.com/vllm-project/vllm/pull/60648) |
| `tests/models/multimodal/pooling/test_clef_omni.py` | [#61064](https://github.com/vllm-project/vllm/pull/61064) |
| `tests/models/multimodal/pooling/test_dse_qwen2_vl.py` | 未匹配到收录的 PR |
| `tests/models/multimodal/pooling/test_omnievie.py` | [#73071](https://github.com/vllm-project/vllm/pull/73071), [#73364](https://github.com/vllm-project/vllm/pull/73364) |
| `tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py` | [#63274](https://github.com/vllm-project/vllm/pull/63274) |
| `tests/models/multimodal/processing/test_lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829) |
| `tests/models/multimodal/processing/test_mimo_v2_omni.py` | [#66201](https://github.com/vllm-project/vllm/pull/66201) |
| `tests/models/multimodal/processing/test_qwen2_5_omni.py` | [#66190](https://github.com/vllm-project/vllm/pull/66190), [#66690](https://github.com/vllm-project/vllm/pull/66690) |
| `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` | [#35368](https://github.com/vllm-project/vllm/pull/35368), [#46213](https://github.com/vllm-project/vllm/pull/46213), [#68099](https://github.com/vllm-project/vllm/pull/68099), [#68200](https://github.com/vllm-project/vllm/pull/68200) |
| `tests/models/multimodal/processing/test_qwen2_vl.py` | [#47736](https://github.com/vllm-project/vllm/pull/47736), [#66432](https://github.com/vllm-project/vllm/pull/66432), [#76150](https://github.com/vllm-project/vllm/pull/76150) |
| `tests/models/multimodal/processing/test_qwen3_asr.py` | [#57146](https://github.com/vllm-project/vllm/pull/57146) |
| `tests/models/multimodal/processing/test_qwen3_omni.py` | [#29255](https://github.com/vllm-project/vllm/pull/29255), [#61064](https://github.com/vllm-project/vllm/pull/61064), [#66017](https://github.com/vllm-project/vllm/pull/66017), [#66190](https://github.com/vllm-project/vllm/pull/66190) |
| `tests/models/multimodal/processing/test_qwen3_vl.py` | [#36136](https://github.com/vllm-project/vllm/pull/36136), [#46026](https://github.com/vllm-project/vllm/pull/46026), [#46305](https://github.com/vllm-project/vllm/pull/46305), [#54380](https://github.com/vllm-project/vllm/pull/54380), [#68583](https://github.com/vllm-project/vllm/pull/68583), [#68832](https://github.com/vllm-project/vllm/pull/68832) |
| `tests/models/multimodal/processing/test_transformers_omni.py` | [#60648](https://github.com/vllm-project/vllm/pull/60648) |
| `tests/models/multimodal/test_mimo_v2_omni.py` | 未匹配到收录的 PR |
| `vllm/model_executor/models/clef_omni.py` | [#61064](https://github.com/vllm-project/vllm/pull/61064), [#66017](https://github.com/vllm-project/vllm/pull/66017), [#66190](https://github.com/vllm-project/vllm/pull/66190) |
| `vllm/model_executor/models/glmasr.py` | [#31436](https://github.com/vllm-project/vllm/pull/31436), [#31779](https://github.com/vllm-project/vllm/pull/31779), [#32540](https://github.com/vllm-project/vllm/pull/32540), [#40160](https://github.com/vllm-project/vllm/pull/40160), [#71298](https://github.com/vllm-project/vllm/pull/71298) |
| `vllm/model_executor/models/glmasr_utils.py` | [#31436](https://github.com/vllm-project/vllm/pull/31436), [#31779](https://github.com/vllm-project/vllm/pull/31779), [#71298](https://github.com/vllm-project/vllm/pull/71298) |
| `vllm/model_executor/models/lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829), [#68099](https://github.com/vllm-project/vllm/pull/68099), [#68200](https://github.com/vllm-project/vllm/pull/68200), [#70521](https://github.com/vllm-project/vllm/pull/70521) |
| `vllm/model_executor/models/mimo_v2_omni.py` | [#66201](https://github.com/vllm-project/vllm/pull/66201) |
| `vllm/model_executor/models/omnievie.py` | [#71616](https://github.com/vllm-project/vllm/pull/71616) |
| `vllm/model_executor/models/qwen2_5_omni_thinker.py` | [#15130](https://github.com/vllm-project/vllm/pull/15130), [#16872](https://github.com/vllm-project/vllm/pull/16872), [#17301](https://github.com/vllm-project/vllm/pull/17301), [#17838](https://github.com/vllm-project/vllm/pull/17838), [#23058](https://github.com/vllm-project/vllm/pull/23058), [#24231](https://github.com/vllm-project/vllm/pull/24231), [#24420](https://github.com/vllm-project/vllm/pull/24420), [#26004](https://github.com/vllm-project/vllm/pull/26004), [#27721](https://github.com/vllm-project/vllm/pull/27721), [#27920](https://github.com/vllm-project/vllm/pull/27920), [#30883](https://github.com/vllm-project/vllm/pull/30883), [#32772](https://github.com/vllm-project/vllm/pull/32772), ... (27 total) |
| `vllm/model_executor/models/qwen2_5_vl.py` | [#12944](https://github.com/vllm-project/vllm/pull/12944), [#13155](https://github.com/vllm-project/vllm/pull/13155), [#13286](https://github.com/vllm-project/vllm/pull/13286), [#13533](https://github.com/vllm-project/vllm/pull/13533), [#13968](https://github.com/vllm-project/vllm/pull/13968), [#14377](https://github.com/vllm-project/vllm/pull/14377), [#15130](https://github.com/vllm-project/vllm/pull/15130), [#15200](https://github.com/vllm-project/vllm/pull/15200), [#15273](https://github.com/vllm-project/vllm/pull/15273), [#16907](https://github.com/vllm-project/vllm/pull/16907), [#16974](https://github.com/vllm-project/vllm/pull/16974), [#17726](https://github.com/vllm-project/vllm/pull/17726), ... (32 total) |
| `vllm/model_executor/models/qwen2_audio.py` | [#11258](https://github.com/vllm-project/vllm/pull/11258), [#35994](https://github.com/vllm-project/vllm/pull/35994) |
| `vllm/model_executor/models/qwen2_vl.py` | [#7905](https://github.com/vllm-project/vllm/pull/7905), [#8442](https://github.com/vllm-project/vllm/pull/8442), [#8696](https://github.com/vllm-project/vllm/pull/8696), [#8770](https://github.com/vllm-project/vllm/pull/8770), [#8837](https://github.com/vllm-project/vllm/pull/8837), [#9250](https://github.com/vllm-project/vllm/pull/9250), [#10112](https://github.com/vllm-project/vllm/pull/10112), [#10169](https://github.com/vllm-project/vllm/pull/10169), [#10221](https://github.com/vllm-project/vllm/pull/10221), [#11258](https://github.com/vllm-project/vllm/pull/11258), [#11430](https://github.com/vllm-project/vllm/pull/11430), [#11663](https://github.com/vllm-project/vllm/pull/11663), ... (33 total) |
| `vllm/model_executor/models/qwen3_asr.py` | [#33312](https://github.com/vllm-project/vllm/pull/33312), [#33410](https://github.com/vllm-project/vllm/pull/33410), [#33644](https://github.com/vllm-project/vllm/pull/33644), [#35415](https://github.com/vllm-project/vllm/pull/35415), [#37247](https://github.com/vllm-project/vllm/pull/37247), [#42478](https://github.com/vllm-project/vllm/pull/42478), [#52824](https://github.com/vllm-project/vllm/pull/52824), [#57146](https://github.com/vllm-project/vllm/pull/57146), [#60979](https://github.com/vllm-project/vllm/pull/60979), [#66097](https://github.com/vllm-project/vllm/pull/66097), [#68099](https://github.com/vllm-project/vllm/pull/68099), [#68831](https://github.com/vllm-project/vllm/pull/68831) |
| `vllm/model_executor/models/qwen3_asr_forced_aligner.py` | [#63274](https://github.com/vllm-project/vllm/pull/63274), [#66097](https://github.com/vllm-project/vllm/pull/66097) |
| `vllm/model_executor/models/qwen3_asr_realtime.py` | [#34613](https://github.com/vllm-project/vllm/pull/34613), [#35869](https://github.com/vllm-project/vllm/pull/35869), [#61031](https://github.com/vllm-project/vllm/pull/61031) |
| `vllm/model_executor/models/qwen3_omni_moe_thinker.py` | [#25550](https://github.com/vllm-project/vllm/pull/25550), [#26608](https://github.com/vllm-project/vllm/pull/26608), [#26815](https://github.com/vllm-project/vllm/pull/26815), [#27705](https://github.com/vllm-project/vllm/pull/27705), [#27721](https://github.com/vllm-project/vllm/pull/27721), [#27920](https://github.com/vllm-project/vllm/pull/27920), [#29255](https://github.com/vllm-project/vllm/pull/29255), [#29828](https://github.com/vllm-project/vllm/pull/29828), [#29896](https://github.com/vllm-project/vllm/pull/29896), [#29974](https://github.com/vllm-project/vllm/pull/29974), [#31007](https://github.com/vllm-project/vllm/pull/31007), [#31790](https://github.com/vllm-project/vllm/pull/31790), ... (46 total) |
| `vllm/model_executor/models/qwen3_vl.py` | [#24727](https://github.com/vllm-project/vllm/pull/24727), [#24955](https://github.com/vllm-project/vllm/pull/24955), [#25337](https://github.com/vllm-project/vllm/pull/25337), [#25347](https://github.com/vllm-project/vllm/pull/25347), [#25557](https://github.com/vllm-project/vllm/pull/25557), [#25646](https://github.com/vllm-project/vllm/pull/25646), [#25648](https://github.com/vllm-project/vllm/pull/25648), [#25788](https://github.com/vllm-project/vllm/pull/25788), [#26000](https://github.com/vllm-project/vllm/pull/26000), [#27104](https://github.com/vllm-project/vllm/pull/27104), [#27705](https://github.com/vllm-project/vllm/pull/27705), [#28663](https://github.com/vllm-project/vllm/pull/28663), ... (41 total) |
| `vllm/model_executor/models/qwen3_vl_moe.py` | [#24727](https://github.com/vllm-project/vllm/pull/24727), [#24955](https://github.com/vllm-project/vllm/pull/24955), [#25300](https://github.com/vllm-project/vllm/pull/25300), [#26000](https://github.com/vllm-project/vllm/pull/26000), [#42394](https://github.com/vllm-project/vllm/pull/42394), [#42716](https://github.com/vllm-project/vllm/pull/42716), [#43272](https://github.com/vllm-project/vllm/pull/43272), [#44863](https://github.com/vllm-project/vllm/pull/44863), [#59853](https://github.com/vllm-project/vllm/pull/59853), [#68314](https://github.com/vllm-project/vllm/pull/68314) |
| `vllm/model_executor/warmup/qwen_vl_triton_warmup.py` | 未匹配到收录的 PR |
| `vllm/models/muse_spark/common/omni.py` | 未匹配到收录的 PR |
| `vllm/transformers_utils/configs/lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829) |
| `vllm/transformers_utils/configs/mimo_v2_omni.py` | 未匹配到收录的 PR |
| `vllm/transformers_utils/processors/lfm3_omni.py` | [#65829](https://github.com/vllm-project/vllm/pull/65829) |
| `vllm/transformers_utils/processors/mimo_v2_omni.py` | [#43117](https://github.com/vllm-project/vllm/pull/43117) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 173
- 原文档显式引用补充 PR 数: 16
- 当前文档总 PR 数: 189
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2024-09-11 | [#7905](https://github.com/vllm-project/vllm/pull/7905) | merged | [Model][VLM] Add Qwen2-VL model support | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-09-13 | [#8442](https://github.com/vllm-project/vllm/pull/8442) | merged | [Misc] Skip loading extra bias for Qwen2-VL GPTQ-Int8 | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-09-23 | [#8696](https://github.com/vllm-project/vllm/pull/8696) | merged | [Model] Support pp for qwen2-vl | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-09-25 | [#8770](https://github.com/vllm-project/vllm/pull/8770) | merged | [Hardware][CPU] Enable mrope and support Qwen2-VL on CPU backend | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-09-26 | [#8837](https://github.com/vllm-project/vllm/pull/8837) | merged | [Misc] Update config loading for Qwen2-VL and remove Granite | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-10-16 | [#9250](https://github.com/vllm-project/vllm/pull/9250) | merged | [Misc] Standardize RoPE handling for Qwen2-VL | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-11-07 | [#10112](https://github.com/vllm-project/vllm/pull/10112) | merged | [Bugfix] Make image processor respect `mm_processor_kwargs` for Qwen2-VL | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-11-09 | [#10169](https://github.com/vllm-project/vllm/pull/10169) | merged | [Bugfix] Ignore GPTQ quantization of Qwen2-VL visual module | `vllm/model_executor/models/qwen2_vl.py` |
| 2024-11-13 | [#10221](https://github.com/vllm-project/vllm/pull/10221) | merged | [Model] Add support for Qwen2-VL video embeddings input & multiple image embeddings input with varied resolutions | `tests/models/decoder_only/vision_language/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2024-12-19 | [#11258](https://github.com/vllm-project/vllm/pull/11258) | merged | [Model] Refactor Qwen2-VL to use merged multimodal processor | `vllm/model_executor/models/qwen2_vl.py`, `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_audio.py` |
| 2024-12-24 | [#11430](https://github.com/vllm-project/vllm/pull/11430) | merged | [Bugfix] Fix Qwen2-VL LoRA weight loading | `vllm/model_executor/models/qwen2_vl.py` |
| 2025-01-01 | [#11663](https://github.com/vllm-project/vllm/pull/11663) | merged | [Misc] Optimize Qwen2-VL LoRA test | `vllm/model_executor/models/qwen2_vl.py` |
| 2025-01-19 | [#12128](https://github.com/vllm-project/vllm/pull/12128) | merged | [V1] Add V1 support of Qwen2-VL | `vllm/model_executor/models/qwen2_vl.py`, `tests/models/decoder_only/vision_language/test_qwen2_vl.py` |
| 2025-02-08 | [#12944](https://github.com/vllm-project/vllm/pull/12944) | merged | [Misc] Add qwen2.5-vl BNB support | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-02-12 | [#13148](https://github.com/vllm-project/vllm/pull/13148) | merged | [Bugfix] Fix num video tokens calculation for Qwen2-VL | `vllm/model_executor/models/qwen2_vl.py` |
| 2025-02-13 | [#13155](https://github.com/vllm-project/vllm/pull/13155) | merged | [Misc] Qwen2.5-VL Optimization | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-02-15 | [#13286](https://github.com/vllm-project/vllm/pull/13286) | merged | [Bugfix] Fix qwen2.5-vl image processor | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-02-20 | [#13533](https://github.com/vllm-project/vllm/pull/13533) | merged | [Misc] add mm_processor_kwargs to extra_body for Qwen2.5-VL | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-02-27 | [#13968](https://github.com/vllm-project/vllm/pull/13968) | merged | [Bugfix] Fix qwen2.5-vl overflow issue | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-03-11 | [#14377](https://github.com/vllm-project/vllm/pull/14377) | merged | [Perf]:Optimize qwen2-vl to reduce cudaMemcpyAsync | `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-03-21 | [#15200](https://github.com/vllm-project/vllm/pull/15200) | merged | [Bugfix] Fix incorrect qwen2.5-vl attention mask pre-computation | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-03-21 | [#15273](https://github.com/vllm-project/vllm/pull/15273) | merged | [Misc] Add attention mask pre-computation optimization back to Qwen2.5-VL | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-04-19 | [#15130](https://github.com/vllm-project/vllm/pull/15130) | merged | [Model][VLM] Add Qwen2.5-Omni model support (thinker only) | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-04-19 | [#16872](https://github.com/vllm-project/vllm/pull/16872) | merged | [Model] Qwen2.5-Omni Cleanup | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-04-21 | [#16907](https://github.com/vllm-project/vllm/pull/16907) | merged | [Bugfix] Fix distributed bug in Qwen2.5-VL & Qwen2.5-Omni | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-04-22 | [#16974](https://github.com/vllm-project/vllm/pull/16974) | merged | [Bugfix] Fix distributed bug again in Qwen2.5-VL & Qwen2.5-Omni | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-04-28 | [#17301](https://github.com/vllm-project/vllm/pull/17301) | merged | [Misc] Clean up Qwen2.5-Omni code | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-05-07 | [#17726](https://github.com/vllm-project/vllm/pull/17726) | merged | [Misc] Use `apply_rotary_emb` from vllm_flash_attn for Qwen2-VL vision RoPE | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-05-08 | [#17838](https://github.com/vllm-project/vllm/pull/17838) | merged | [Bugfix] `use_fast` failing to be propagated to Qwen2-VL image processor | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-05-16 | [#17973](https://github.com/vllm-project/vllm/pull/17973) | merged | [PERF] Speed up Qwen2.5-VL model by speed up rotary position embedding const… | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-06-03 | [#19054](https://github.com/vllm-project/vllm/pull/19054) | merged | [Misc] Update `WeightsMapper` for qwen2-vl/qwen2.5-vl | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-08-02 | [#22069](https://github.com/vllm-project/vllm/pull/22069) | merged | [FEAT][ROCm] Enable running Flash Attention as ViT attn backend for Qwen-VL models on ROCm platform. | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-08-07 | [#22184](https://github.com/vllm-project/vllm/pull/22184) | merged | [Model] Switch to Fused RMS norm in Qwen2.5_VL model. | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-08-18 | [#23058](https://github.com/vllm-project/vllm/pull/23058) | merged | [Bugfix] fix Qwen2.5-Omni processor output mapping | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-08-25 | [#23512](https://github.com/vllm-project/vllm/pull/23512) | merged | [Bugfix] Fix Qwen2.5-VL quantized model weights loading | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-09-04 | [#24231](https://github.com/vllm-project/vllm/pull/24231) | merged | [LoRA]: Add lora support to qwen-2.5-omni | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-09-08 | [#24420](https://github.com/vllm-project/vllm/pull/24420) | merged | [Model] Enable BNB support for qwen2_5_omni_thinker | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-09-12 | [#24741](https://github.com/vllm-project/vllm/pull/24741) | merged | [Models] Prevent CUDA sync in Qwen2.5-VL | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-09-17 | [#24727](https://github.com/vllm-project/vllm/pull/24727) | merged | [Model] Support Qwen3-VL Model Series | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-09-18 | [#24955](https://github.com/vllm-project/vllm/pull/24955) | merged | [MM Encoder] Apply DP ViT for Qwen3-VL model series | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2025-09-20 | [#25300](https://github.com/vllm-project/vllm/pull/25300) | merged | [Bugfix] Fix Qwen3-VL-MoE weight loading for EP | `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2025-09-21 | [#25337](https://github.com/vllm-project/vllm/pull/25337) | merged | [MM][Perf] Minor Optimization on Qwen3-VL `fast_pos_embed_interpolate` | `vllm/model_executor/models/qwen3_vl.py` |
| 2025-09-21 | [#25347](https://github.com/vllm-project/vllm/pull/25347) | merged | [Perf] Further optimization for Qwen3-VL `fast_pos_embed_interpolate` | `vllm/model_executor/models/qwen3_vl.py` |
| 2025-09-23 | [#25445](https://github.com/vllm-project/vllm/pull/25445) | merged | [Model] Enable DP for ViT in Qwen2-VL | `vllm/model_executor/models/qwen2_vl.py` |
| 2025-09-25 | [#25646](https://github.com/vllm-project/vllm/pull/25646) | merged | [Misc] Fix Qwen3-VL `video_grid_thw` typing | `vllm/model_executor/models/qwen3_vl.py` |
| 2025-09-25 | [#25648](https://github.com/vllm-project/vllm/pull/25648) | merged | [Bugfix] Fix Qwen3-VL max_num_video_tokens calculation for video profiling | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-09-27 | [#25788](https://github.com/vllm-project/vllm/pull/25788) | merged | [Bugfix] Allow Only SDPA Backend for ViT on B200 for Qwen3-VL | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2025-09-28 | [#25557](https://github.com/vllm-project/vllm/pull/25557) | merged | [VLM] Update Qwen3-VL max_num_video_tokens calculation for configurable video profiling | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-10-01 | [#26000](https://github.com/vllm-project/vllm/pull/26000) | merged | [MM] Add text-only mode for Qwen3-VL | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2025-10-01 | [#26004](https://github.com/vllm-project/vllm/pull/26004) | merged | [BugFix][MM] Fix Nonetype error when video is cache in qwen2.5-omni-thinker | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-10-02 | [#24642](https://github.com/vllm-project/vllm/pull/24642) | merged | [Qwen][ROCm] Flash Attention Rotary Embeddings | `vllm/model_executor/models/qwen2_vl.py` |
| 2025-10-03 | [#26104](https://github.com/vllm-project/vllm/pull/26104) | merged | [ROCm] [VL] [Bugfix] Fix vit flash attn dispatcher logic for ROCm | `vllm/model_executor/models/ernie45_vl.py`, `vllm/model_executor/models/dots_ocr.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-10-03 | [#26123](https://github.com/vllm-project/vllm/pull/26123) | merged | [BugFix][QWEN-VL]fix wrong apply_rotary_emb_torch selection introduced by #24642 | `vllm/model_executor/models/qwen2_vl.py` |
| 2025-10-10 | [#25550](https://github.com/vllm-project/vllm/pull/25550) | merged | Add Qwen3-Omni moe thinker | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2025-10-11 | [#26608](https://github.com/vllm-project/vllm/pull/26608) | merged | [MM] Move Qwen3Omni MRoPE impl to model file | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2025-10-15 | [#26815](https://github.com/vllm-project/vllm/pull/26815) | merged | [Bugfix] Fix qwen3-omni audio truncation issue | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2025-10-17 | [#27104](https://github.com/vllm-project/vllm/pull/27104) | merged | [bugfix] Qwen3-VL fix video incorrect timestamp calculations while do_sample_frames=True | `vllm/model_executor/models/qwen3_vl.py` |
| 2025-10-26 | [#27190](https://github.com/vllm-project/vllm/pull/27190) | merged | [BUGFIX][ROCM] ViT FlashAttention on ROCm (no GFX9) and contiguous on qwen3vl ROCm TORCH_SDPA | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/attention/layer.py` |
| 2025-10-29 | [#27705](https://github.com/vllm-project/vllm/pull/27705) | merged | [Model] Fix Qwen3VL and Qwen3Omni after torch.compile changes | `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-10-30 | [#27790](https://github.com/vllm-project/vllm/pull/27790) | merged | [BugFix][VL] Fix FA selection on Qwen2.5-VL | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-11-02 | [#27920](https://github.com/vllm-project/vllm/pull/27920) | merged | [Bugfix] Fix Qwen Omni audio inference | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2025-11-12 | [#28271](https://github.com/vllm-project/vllm/pull/28271) | merged | [Refactor] Remove redundant TP gather/split in split_qkv in QwenVL | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2025-11-14 | [#28663](https://github.com/vllm-project/vllm/pull/28663) | merged | [Bugfix] resolve Qwen3-VL GPTQModel quantized model loading failure | `vllm/model_executor/models/qwen3_vl.py` |
| 2025-11-22 | [#29232](https://github.com/vllm-project/vllm/pull/29232) | merged | Fix EVS crash when using `video_embeds` inputs in Qwen2.5-VL | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2025-11-24 | [#27721](https://github.com/vllm-project/vllm/pull/27721) | merged | [Multimodal][Qwen3 Omni] Make Qwen3 Omni work with audio-in-video inputs in V1 engine. | `tests/model_executor/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-12-02 | [#29896](https://github.com/vllm-project/vllm/pull/29896) | merged | feat(model): Add BitsAndBytes quantization support for Qwen3-Omni-MoE | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2025-12-04 | [#29974](https://github.com/vllm-project/vllm/pull/29974) | merged | [ROCm] [Bugfix] [AITER] `compute_attn_mask_seqlen` for qwen3 omni | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2025-12-04 | [#30037](https://github.com/vllm-project/vllm/pull/30037) | merged | support qwen3-vl handle requests with embeddings | `vllm/model_executor/models/qwen3_vl.py` |
| 2025-12-14 | [#29752](https://github.com/vllm-project/vllm/pull/29752) | merged | [Feature]Add EVS (Efficient Video Sampling) Support for Qwen3-VL | `vllm/model_executor/models/qwen3_vl.py` |
| 2025-12-14 | [#30542](https://github.com/vllm-project/vllm/pull/30542) | merged | [Bugfix] Revert Qwen2-VL part of change in #28271 | `vllm/model_executor/models/qwen2_vl.py` |
| 2025-12-18 | [#30883](https://github.com/vllm-project/vllm/pull/30883) | merged | [Chore] Remove v0 dead code for Qwen2.5-omni | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2025-12-24 | [#31007](https://github.com/vllm-project/vllm/pull/31007) | merged | [Qwen3-Omni] fixed _get_feat_extract_output_lengths function | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2025-12-31 | [#31436](https://github.com/vllm-project/vllm/pull/31436) | merged | Add GLM-ASR multimodal support | `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py` |
| 2026-01-03 | [#29255](https://github.com/vllm-project/vllm/pull/29255) | merged | Improve HF qwen3_omni: preserve audio_sample_rate in kwargs restructuring | `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-01-06 | [#31790](https://github.com/vllm-project/vllm/pull/31790) | merged | [Bugfix]: avoid overriding audio/text kwargs (Qwen3-Omni) | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-01-07 | [#31779](https://github.com/vllm-project/vllm/pull/31779) | merged | [Refactor] GLM-ASR Modeling | `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py` |
| 2026-01-08 | [#31890](https://github.com/vllm-project/vllm/pull/31890) | merged | [Models] Allow converting Qwen3-VL into Reranker model | `examples/pooling/score/template/qwen3_vl_reranker.jinja`, `vllm/model_executor/models/adapters.py`, `vllm/model_executor/models/config.py` |
| 2026-01-13 | [#32126](https://github.com/vllm-project/vllm/pull/32126) | merged | [Model] Use mm_position to compute mrope positions for Qwen2-VL/2.5-VL | `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2026-01-14 | [#32167](https://github.com/vllm-project/vllm/pull/32167) | merged | [Model] Re-implement Qwen3Omni Audio Encoder | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-01-18 | [#32540](https://github.com/vllm-project/vllm/pull/32540) | merged | [Bugfix] Fix GLM-ASR audio encoder RoPE dim | `vllm/model_executor/models/glmasr.py` |
| 2026-01-25 | [#32772](https://github.com/vllm-project/vllm/pull/32772) | merged | [Model] Use mm_position to compute mrope positions for Qwen2.5-Omni | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2026-01-26 | [#33010](https://github.com/vllm-project/vllm/pull/33010) | merged | [Model] Use mm_position to compute mrope positions for Qwen3-Omni | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-01-29 | [#33312](https://github.com/vllm-project/vllm/pull/33312) | merged | [Models] Qwen3-ASR | `vllm/model_executor/models/qwen3_asr.py`, `vllm/transformers_utils/configs/qwen3_asr.py`, `vllm/transformers_utils/processors/qwen3_asr.py` |
| 2026-01-31 | [#33410](https://github.com/vllm-project/vllm/pull/33410) | merged | [Bugfix] Fix `Qwen3ASR` language asr tag in output | `vllm/model_executor/models/qwen3_asr.py` |
| 2026-02-01 | [#33077](https://github.com/vllm-project/vllm/pull/33077) | merged | [BUGFIX] Fix hipErrorIllegalState in Qwen3-Omni during startup profiling allow inference Omni on ROCM | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-02-03 | [#33644](https://github.com/vllm-project/vllm/pull/33644) | merged | [Bugfix] fix qwen3-asr response error | `vllm/model_executor/models/qwen3_asr.py` |
| 2026-02-04 | [#29828](https://github.com/vllm-project/vllm/pull/29828) | merged | [Model] Add transcription support for Qwen3-Omni | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-02-04 | [#33605](https://github.com/vllm-project/vllm/pull/33605) | merged | [Bugfix][Model] Fix audio-in-video support for Qwen2.5-Omni and Qwen3-Omni | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-02-21 | [#34613](https://github.com/vllm-project/vllm/pull/34613) | merged | [Realtime] Add Qwen3-ASR realtime streaming support | `vllm/model_executor/models/qwen3_asr_realtime.py` |
| 2026-02-26 | [#35368](https://github.com/vllm-project/vllm/pull/35368) | merged | [Bugfix] Fix Qwen2.5-Omni and Qwen3-Omni mixed-modality embed regression | `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-03-02 | [#35741](https://github.com/vllm-project/vllm/pull/35741) | merged | [Bugfix] Fix missing sequence_lengths in qwen3_omni_moe_thinker | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-03-04 | [#35869](https://github.com/vllm-project/vllm/pull/35869) | merged | [Bugfix] Add missing dynamic_arg_dims for Qwen3-ASR torch.compile | `vllm/model_executor/models/qwen3_asr_realtime.py` |
| 2026-03-05 | [#35994](https://github.com/vllm-project/vllm/pull/35994) | merged | [BUGFIX]Fix Qwen-Omni models audio max_token_per_item estimation error leading to encoder_cache_size is 0 | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen2_audio.py` |
| 2026-03-05 | [#36108](https://github.com/vllm-project/vllm/pull/36108) | merged | refactor funasr model. | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-03-11 | [#36136](https://github.com/vllm-project/vllm/pull/36136) | merged | [Bugfix] Fix Qwen3-VL timestamp mismatch when using num_frames without fps | `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-03-13 | [#36800](https://github.com/vllm-project/vllm/pull/36800) | merged | [Bugfix] Fix Qwen2.5-omni/Qwen3-omni mm_processor cache for audio_in_video request | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-03-16 | [#37147](https://github.com/vllm-project/vllm/pull/37147) | merged | [Bugfix] Fix Qwen2.5-Omni/Qwen3-Omni use_audio_in_video with multi-video inputs | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-03-16 | [#37183](https://github.com/vllm-project/vllm/pull/37183) | merged | Remove unused EVS functions in qwen3_vl.py | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-03-18 | [#37439](https://github.com/vllm-project/vllm/pull/37439) | merged | [Bugfix] Fix incorrect use of merge_size in Qwen3-VL video timestamp calculation | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-03-23 | [#35963](https://github.com/vllm-project/vllm/pull/35963) | merged | [Feature] ViT Full CUDA Graph | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/interfaces.py`, `vllm/v1/worker/gpu/mm/encoder_cudagraph.py` |
| 2026-04-10 | [#37247](https://github.com/vllm-project/vllm/pull/37247) | merged | [Model] Implement LoRA support for Qwen3ASRForConditionalGeneration | `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-04-14 | [#38061](https://github.com/vllm-project/vllm/pull/38061) | merged | [MM][Perf][CG] Support ViT full CUDA graph for Qwen3-VL video inference | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-04-18 | [#40160](https://github.com/vllm-project/vllm/pull/40160) | merged | [Bugfix] Fix k_proj's bias for GLM-ASR | `vllm/model_executor/models/glmasr.py` |
| 2026-04-27 | [#36464](https://github.com/vllm-project/vllm/pull/36464) | merged | [Examples] Resettle generate examples. | `docs/features/multimodal_inputs.md`, `examples/generate/multimodal/qwen2_5_omni/README.md`, `docs/features/reasoning_outputs.md` |
| 2026-04-27 | [#38065](https://github.com/vllm-project/vllm/pull/38065) | merged | [Perf] FP8 FlashInfer Attn for ViT | `vllm/model_executor/layers/attention/mm_encoder_attention.py`, `vllm/model_executor/models/vision.py`, `vllm/config/multimodal.py` |
| 2026-04-27 | [#40932](https://github.com/vllm-project/vllm/pull/40932) | merged | [Bugfix] Remove invalid deepstack boundary check for Qwen3-VL | `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-04-27 | [#40967](https://github.com/vllm-project/vllm/pull/40967) | merged | [Model] Add MiMo-V2.5 support | `vllm/model_executor/models/mimo_v2_omni.py`, `vllm/model_executor/models/mimo_audio.py`, `vllm/transformers_utils/processors/mimo_v2_omni.py` |
| 2026-05-02 | [#40830](https://github.com/vllm-project/vllm/pull/40830) | merged | [MM][CG] Support ViT CG for Qwen2.5-VL | `vllm/model_executor/models/qwen2_5_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py` |
| 2026-05-13 | [#41736](https://github.com/vllm-project/vllm/pull/41736) | merged | [MM][CG] Support ViT CG for Qwen2-VL | `vllm/model_executor/models/qwen2_vl.py` |
| 2026-05-13 | [#42394](https://github.com/vllm-project/vllm/pull/42394) | merged | [Bugfix][Qwen3-VL] Fix pipeline-parallel deepstack initialization | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2026-05-14 | [#38040](https://github.com/vllm-project/vllm/pull/38040) | merged | [Fix] Misc Fixes in ViT CUDA Graph | `vllm/model_executor/models/qwen3_vl.py`, `tests/v1/cudagraph/test_encoder_cudagraph.py`, `vllm/v1/worker/encoder_cudagraph.py` |
| 2026-05-14 | [#42412](https://github.com/vllm-project/vllm/pull/42412) | merged | [Feature] Add instruction support for score/rerank chat templates | `tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py`, `vllm/entrypoints/pooling/scoring/protocol.py`, `vllm/entrypoints/pooling/scoring/io_processor.py` |
| 2026-05-17 | [#42716](https://github.com/vllm-project/vllm/pull/42716) | merged | Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer | `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2026-05-19 | [#42347](https://github.com/vllm-project/vllm/pull/42347) | merged | [Perf][4/n] Eliminate various GPU CPU syncs | `vllm/model_executor/models/utils.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/granite_speech.py` |
| 2026-05-23 | [#42787](https://github.com/vllm-project/vllm/pull/42787) | merged | [MM] Enable FlashInfer metadata support for Qwen2.5-VL vision attention | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2026-05-27 | [#43617](https://github.com/vllm-project/vllm/pull/43617) | merged | Fix Qwen3-VL and Qwen3-omni-thinker accuracy degradation from deepstack inputs under torch.compile | `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-05-27 | [#43647](https://github.com/vllm-project/vllm/pull/43647) | merged | [ROCm][CI] Fix ROCm multimodal Qwen2.5-VL activation compile and Phi4MM ragged image mask handling | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2026-05-28 | [#42796](https://github.com/vllm-project/vllm/pull/42796) | merged | [MM][CG] Avoid over-padding Qwen2.5-VL encoder cudagraph window metadata | `vllm/model_executor/models/qwen2_5_vl.py` |
| 2026-06-04 | [#44205](https://github.com/vllm-project/vllm/pull/44205) | merged | [Bugfix] fix EVS for qwen3-vl | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-06-09 | [#44264](https://github.com/vllm-project/vllm/pull/44264) | merged | [Bugfix][Model] Qwen3-Omni: move cu_seqlens to GPU before VIT attention | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-06-10 | [#35415](https://github.com/vllm-project/vllm/pull/35415) | merged | feat(qwen3-asr): support prompt parameter in v1/audio/transcriptions | `vllm/model_executor/models/qwen3_asr.py`, `tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py` |
| 2026-06-10 | [#45131](https://github.com/vllm-project/vllm/pull/45131) | merged | Deprecated 1st generation Qwen and QwenVL models | `vllm/model_executor/models/qwen_vl.py`, `vllm/model_executor/models/qwen.py`, `vllm/tokenizers/qwen_vl.py` |
| 2026-06-11 | [#45161](https://github.com/vllm-project/vllm/pull/45161) | merged | Deprecate Transformers v4 support | `vllm/model_executor/models/transformers/base.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/model_loader/weight_utils.py` |
| 2026-06-13 | [#42700](https://github.com/vllm-project/vllm/pull/42700) | merged | [Bugfix] Replace deprecated Qwen2VLImageProcessorFast with Qwen2VLImageProcessor | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-06-16 | [#43586](https://github.com/vllm-project/vllm/pull/43586) | merged | [MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR | `vllm/model_executor/models/deepseek_ocr.py`, `docs/design/cuda_graphs_multimodal.md`, `tests/models/multimodal/generation/test_vit_cudagraph.py` |
| 2026-06-20 | [#46026](https://github.com/vllm-project/vllm/pull/46026) | merged | [Perf] Optimize Qwen3-VL multi-video prompt processing | `vllm/model_executor/models/qwen3_vl.py`, `tests/models/multimodal/processing/test_qwen3_vl.py` |
| 2026-06-21 | [#45424](https://github.com/vllm-project/vllm/pull/45424) | merged | [Core] Ensure memory is pinned prior to async h2d copy | `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/model_executor/layers/pooler/seqwise/methods.py`, `vllm/multimodal/inputs.py` |
| 2026-06-21 | [#46305](https://github.com/vllm-project/vllm/pull/46305) | merged | [Bugfix][Qwen3-VL] Fix multi-video crash with list-valued fps/num_frames | `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-07-09 | [#42478](https://github.com/vllm-project/vllm/pull/42478) | merged | [Bugfix] Fix Qwen3-ASR transcription streaming postprocessing | `vllm/model_executor/models/qwen3_asr.py` |
| 2026-07-11 | [#43117](https://github.com/vllm-project/vllm/pull/43117) | merged | fix(processor): route MiMo-V2-Omni media fetch through MediaConnector | `vllm/transformers_utils/processors/mimo_v2_omni.py` |
| 2026-07-12 | [#48072](https://github.com/vllm-project/vllm/pull/48072) | merged | [CI][CPU] Add Qwen2-VL multimodal tests for CPU backend and fix incompatibilities | `tests/models/multimodal/generation/test_qwen2_5_vl.py` |
| 2026-07-13 | [#44863](https://github.com/vllm-project/vllm/pull/44863) | merged | [BugFix] Initialize model_config for Qwen3-VL MoE | `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2026-07-17 | [#46213](https://github.com/vllm-project/vllm/pull/46213) | merged | [Bugfix][Multimodal] Fix Qwen3-Omni use_audio_in_video with mixed image/video inputs | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-07-18 | [#49015](https://github.com/vllm-project/vllm/pull/49015) | merged | [Bugfix] Qwen3-VL/Qwen-Omni: honor max_pixels/min_pixels for video prompts | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-08-03 | [#48420](https://github.com/vllm-project/vllm/pull/48420) | merged | [Bugfix] Fix Qwen3-Omni crash on video with no audio track when use_audio_in_video=True | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-08-08 | [#40116](https://github.com/vllm-project/vllm/pull/40116) | merged | Add torch compile for qwen3_vl encoder | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-08-22 | [#52560](https://github.com/vllm-project/vllm/pull/52560) | merged | [Model] Add Qwen3-Omni DSpark support | `tests/model_executor/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-08-24 | [#52786](https://github.com/vllm-project/vllm/pull/52786) | merged | [LoRA] Add Qwen3-Omni multimodal LoRA support | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-08-26 | [#53557](https://github.com/vllm-project/vllm/pull/53557) | merged | [Bugfix][LoRA] Enable tower/connector LoRA for Qwen3-Omni | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-08-29 | [#50858](https://github.com/vllm-project/vllm/pull/50858) | merged | [BugFix] Disable TP for Qwen3-Omni audio encoder when heads % TP != 0 | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-08-30 | [#54346](https://github.com/vllm-project/vllm/pull/54346) | merged | [Bugfix][Multimodal] Release Qwen2.5-VL and Qwen3-VL RoPE caches with the model | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py` |
| 2026-08-30 | [#54380](https://github.com/vllm-project/vllm/pull/54380) | merged | [Model] Honor cap_pixels_per_frame in Qwen3-VL memory profiling | `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-09-04 | [#54886](https://github.com/vllm-project/vllm/pull/54886) | merged | [Bugfix] Reject tokenizer-less Qwen VL processor init | `tests/model_executor/test_qwen3_omni.py`, `vllm/multimodal/processing/processor.py`, `vllm/model_executor/models/terratorch.py` |
| 2026-09-05 | [#55415](https://github.com/vllm-project/vllm/pull/55415) | merged | [Perf][Multimodal] Avoid duplicate text embedding in Qwen2.5-Omni | `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2026-09-09 | [#45900](https://github.com/vllm-project/vllm/pull/45900) | merged | [ROCm][Perf] Fix Qwen3-vLLM audio encoder TP when heads are not divisible by TP size | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-09-09 | [#56011](https://github.com/vllm-project/vllm/pull/56011) | merged | [CI][Test][Spec Decode] Fix CI failure of Qwen3 Omni DSpark loader mock | `tests/model_executor/test_qwen3_omni.py` |
| 2026-09-10 | [#43272](https://github.com/vllm-project/vllm/pull/43272) | merged | [Bugfix] Qwen3-VL(-MoE): pass architectures to with_hf_config for pipeline parallelism | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2026-09-12 | [#56600](https://github.com/vllm-project/vllm/pull/56600) | merged | [CI] Fix Qwen3 Omni DSpark load test config | `tests/model_executor/test_qwen3_omni.py` |
| 2026-09-15 | [#57044](https://github.com/vllm-project/vllm/pull/57044) | merged | [CI] Keep Qwen3 Omni DSpark config fixture complete | `tests/model_executor/test_qwen3_omni.py` |
| 2026-09-22 | [#47736](https://github.com/vllm-project/vllm/pull/47736) | merged | [Bugfix][Qwen2.5-VL] Honor video fps for temporal M-RoPE | `vllm/model_executor/models/qwen2_5_vl.py`, `tests/models/multimodal/processing/test_qwen2_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py` |
| 2026-10-03 | [#58890](https://github.com/vllm-project/vllm/pull/58890) | merged | [Bugfix][Model] Fix M-RoPE offset double-count in Qwen3-Omni | `tests/model_executor/test_qwen3_omni_mrope.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-10-05 | [#52824](https://github.com/vllm-project/vllm/pull/52824) | merged | [Model] Declare SupportsEagle3 on Qwen3ASRForConditionalGeneration | `vllm/model_executor/models/qwen3_asr.py` |
| 2026-10-06 | [#59842](https://github.com/vllm-project/vllm/pull/59842) | merged | [Bugfix][Model] Fix Qwen3-Omni interleaved M-RoPE boundary positions | `tests/model_executor/test_qwen3_omni_mrope.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-10-10 | [#59853](https://github.com/vllm-project/vllm/pull/59853) | merged | [Model] Drop the 4x M-RoPE cache headroom for Qwen3-VL, Qwen3.5 and Qwen3.8 | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2026-10-12 | [#57146](https://github.com/vllm-project/vllm/pull/57146) | merged | [Bugfix][Multimodal] Fix Qwen3-ASR audio preprocessing parity | `vllm/transformers_utils/processors/qwen3_asr.py`, `tests/models/multimodal/processing/test_qwen3_asr.py`, `vllm/model_executor/models/qwen3_asr.py` |
| 2026-10-12 | [#61064](https://github.com/vllm-project/vllm/pull/61064) | merged | [Model] Support Cloudflare/clef-omni on /v1/systemone | `vllm/model_executor/models/clef_omni.py`, `tests/models/multimodal/pooling/test_clef_omni.py`, `tests/models/multimodal/processing/test_qwen3_omni.py` |
| 2026-10-13 | [#60979](https://github.com/vllm-project/vllm/pull/60979) | merged | [Bugfix][Model][Rust Frontend] Qwen3_ASR: Handle ragged Qwen audio batches from Rust frontend | `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_asr.py` |
| 2026-10-27 | [#63274](https://github.com/vllm-project/vllm/pull/63274) | merged | [UX] Remove `--hf-overrides` necessity for Qwen3-ASR-ForceAligner | `tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py`, `vllm/model_executor/models/qwen3_asr_forced_aligner.py` |
| 2026-11-02 | [#64984](https://github.com/vllm-project/vllm/pull/64984) | merged | [Bugfix][MM] Keep FlashInfer cu_seqlens halves aligned in Qwen3-VL encoder CUDA graph replay | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-11-06 | [#66017](https://github.com/vllm-project/vllm/pull/66017) | merged | [Bugfix][Qwen3-Omni] Size the video encoder budget from the processor's video limits | `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/clef_omni.py` |
| 2026-11-06 | [#66097](https://github.com/vllm-project/vllm/pull/66097) | merged | [Model] Use the upstream config for Qwen3-ASR | `vllm/transformers_utils/configs/qwen3_asr.py`, `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_asr_forced_aligner.py` |
| 2026-11-08 | [#66190](https://github.com/vllm-project/vllm/pull/66190) | merged | [Bugfix][Qwen2.5-Omni] Size the video encoder budget from the processor's video limits | `tests/models/multimodal/processing/test_qwen2_5_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-11-09 | [#66432](https://github.com/vllm-project/vllm/pull/66432) | merged | [Bugfix][Multimodal] Fill the Qwen2-VL video budget up to the context length | `tests/models/multimodal/processing/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py` |
| 2026-11-10 | [#66690](https://github.com/vllm-project/vllm/pull/66690) | merged | [MM] Support mm_device_do_normalize for Qwen2.5-Omni | `tests/models/multimodal/processing/test_qwen2_5_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2026-11-10 | [#66201](https://github.com/vllm-project/vllm/pull/66201) | merged | [Bugfix][Model] MiMo-V2 omni: label video grids with the sampled frames' media time | `tests/models/multimodal/processing/test_mimo_v2_omni.py`, `vllm/model_executor/models/mimo_v2_omni.py` |
| 2026-11-14 | [#67426](https://github.com/vllm-project/vllm/pull/67426) | merged | [MM] Support mm_device_do_normalize for Qwen3-Omni | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-11-16 | [#65829](https://github.com/vllm-project/vllm/pull/65829) | merged | [Model] Add LFM3-Omni | `vllm/model_executor/models/lfm3_omni.py`, `tests/models/multimodal/processing/test_lfm3_omni.py`, `vllm/transformers_utils/processors/lfm3_omni.py` |
| 2026-11-17 | [#68099](https://github.com/vllm-project/vllm/pull/68099) | merged | [Bugfix][Multimodal] Skip the Omni audio-in-video host read without audio and video | `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `tests/model_executor/test_qwen3_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py` |
| 2026-11-18 | [#66067](https://github.com/vllm-project/vllm/pull/66067) | merged | [Refactor][Multimodal] Share encoder CUDA graph code: Qwen2-VL-style mixin + default budget range | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py` |
| 2026-11-19 | [#68200](https://github.com/vllm-project/vllm/pull/68200) | merged | [Multimodal] Pass placement with Omni embeddings to drop the audio-in-video host read | `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-11-20 | [#68270](https://github.com/vllm-project/vllm/pull/68270) | merged | [Bugfix][Multimodal] Fix Qwen3-VL M-RoPE input positions after a pruned video | `tests/model_executor/test_qwen3_vl_mrope.py`, `tests/models/multimodal/generation/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-11-20 | [#68832](https://github.com/vllm-project/vllm/pull/68832) | merged | [Bugfix][Multimodal] Qwen3-VL: accept integer per-video fps lists | `vllm/model_executor/models/qwen3_vl.py`, `tests/models/multimodal/processing/test_qwen3_vl.py` |
| 2026-11-20 | [#60648](https://github.com/vllm-project/vllm/pull/60648) | merged | [feat] Add Omni support to the Transformers backend | `tests/models/multimodal/processing/test_transformers_omni.py`, `tests/models/multimodal/generation/test_transformers_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-11-21 | [#68831](https://github.com/vllm-project/vllm/pull/68831) | merged | [Perf][Multimodal] Encoder CUDA graphs for the Qwen3-Omni / Qwen3-ASR audio tower | `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_asr.py` |
| 2026-11-21 | [#68314](https://github.com/vllm-project/vllm/pull/68314) | merged | [Bugfix][EC Connector] Keep marker token embeddings for pruned Qwen3-VL video on encoder-only instances | `vllm/model_executor/models/qwen3_vl.py`, `tests/models/multimodal/generation/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py` |
| 2026-11-27 | [#68583](https://github.com/vllm-project/vllm/pull/68583) | merged | [Bugfix][Multimodal] Size video placeholders from the processor's sampled output in LLaVA, Qwen3-VL, Molmo2 and GLM-4.1V | `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py` |
| 2026-11-30 | [#70521](https://github.com/vllm-project/vllm/pull/70521) | merged | [Bugfix] Qwen3-VL video: replace the placeholder transformers replaces (huggingface/transformers#51229) | `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/lfm3_omni.py` |
| 2026-12-03 | [#68083](https://github.com/vllm-project/vllm/pull/68083) | merged | [Bugfix][Multimodal] Pass FlashInfer metadata in the Qwen3-Omni audio encoder | `tests/models/multimodal/generation/test_qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-12-07 | [#71298](https://github.com/vllm-project/vllm/pull/71298) | merged | [Perf] Packed varlen audio encoder for fixed-window transformer encoder (GLM-ASR) | `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py` |
| 2026-12-07 | [#61031](https://github.com/vllm-project/vllm/pull/61031) | merged | [Bugfix] Apply session.update language and prompt to Qwen3-ASR realtime | `vllm/model_executor/models/qwen3_asr_realtime.py` |
| 2026-12-08 | [#71853](https://github.com/vllm-project/vllm/pull/71853) | merged | [Model] Count Qwen3-VL video patches with the HF video processor | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-12-08 | [#71561](https://github.com/vllm-project/vllm/pull/71561) | merged | [Bugfix][Multimodal] Qwen3-VL dummy video and GLM4.1V test: count padded frames in the transformers video budget | `vllm/model_executor/models/qwen3_vl.py` |
| 2026-12-09 | [#71616](https://github.com/vllm-project/vllm/pull/71616) | merged | [Model] Add OmniEVIE-4B support | `vllm/model_executor/models/omnievie.py` |
| 2026-12-09 | [#73071](https://github.com/vllm-project/vllm/pull/73071) | merged | [CI] Move the OmniEVIE tests into their own module so the ColQwen3.5 … | `tests/models/multimodal/pooling/test_omnievie.py` |
| 2026-12-10 | [#73364](https://github.com/vllm-project/vllm/pull/73364) | merged | [CI] Encode the OmniEVIE prefix test requests separately so they run with the same batch shape | `tests/models/multimodal/pooling/test_omnievie.py` |
| 2026-12-16 | [#62043](https://github.com/vllm-project/vllm/pull/62043) | merged | [Bugfix][Qwen3-Omni] Pass prefix to thinker lm_head so quant configs match it | `vllm/model_executor/models/qwen3_omni_moe_thinker.py` |
| 2026-12-19 | [#75729](https://github.com/vllm-project/vllm/pull/75729) | merged | [Bugfix][Model] Fix mixed images and prompt embeddings in Qwen3-VL and Cohere Compass | `vllm/model_executor/models/qwen3_vl.py`, `tests/models/multimodal/generation/test_qwen3_vl.py` |
| 2026-12-22 | [#76150](https://github.com/vllm-project/vllm/pull/76150) | merged | [Model] Honor max_video_tokens in Qwen2-VL memory profiling | `tests/models/multimodal/processing/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_vl.py` |
| 2026-12-25 | [#75854](https://github.com/vllm-project/vllm/pull/75854) | merged | [Bugfix][Multimodal] Preserve Qwen3-VL M-RoPE positions across pruned video chunks | `tests/model_executor/test_qwen3_vl_mrope.py`, `tests/models/multimodal/generation/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py` |

## 逐 PR diff 审计卡

### PR #7905 - [Model][VLM] Add Qwen2-VL model support

- 链接: https://github.com/vllm-project/vllm/pull/7905
- 状态/时间: merged / 2024-09-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/7905 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `3b7fea770f44`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 14 个文件，+1531/-31，可读 patch 1844 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model][VLM] Add Qwen2-VL model support」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Model][VLM] Add Qwen2-VL model support」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` added +1088/-0 (1088 lines); hunks: -0,0 +1,1088; symbols: Qwen2VLImageInputs, Qwen2VLVideoInputs, Qwen2VisionMLP, __init__，涉及 `Qwen2VLImageInputs, Qwen2VLVideoInputs, Qwen2VisionMLP`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` added +1088/-0 (1088 lines); hunks: -0,0 +1,1088; symbols: Qwen2VLImageInputs, Qwen2VLVideoInputs, Qwen2VisionMLP, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -0,0 +1,1088 @@
+# coding=utf-8
+# Adapted from
+# https://github.com/huggingface/transformers/blob/19e6e80e10118f855137b90740936c0b11ac397f/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py
+# Copyright 2024 The Qwen team.
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` added +1088/-0
- 验证与风险: diff 自带测试面 `tests/models/test_registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #8442 - [Misc] Skip loading extra bias for Qwen2-VL GPTQ-Int8

- 链接: https://github.com/vllm-project/vllm/pull/8442
- 状态/时间: merged / 2024-09-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/8442 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `06311e295666`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+6/-0，可读 patch 20 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Skip loading extra bias for Qwen2-VL GPTQ-Int8」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Skip loading extra bias for Qwen2-VL GPTQ-Int8」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +6/-0 (6 lines); hunks: -1055,6 +1055,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; -1078,6 +1081,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +6/-0 (6 lines); hunks: -1055,6 +1055,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; -1078,6 +1081,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -1055,6 +1055,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+                # Skip loading extra bias for GPTQ models.
+                if name.endswith(".bias") and name not in params_dict:
+                    continue
@@ -1078,6 +1081,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+                    # Skip loading extra bias for GPTQ models.
+                    if name.endswith(".bias") and name not in params_dict:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8696 - [Model] Support pp for qwen2-vl

- 链接: https://github.com/vllm-project/vllm/pull/8696
- 状态/时间: merged / 2024-09-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/8696 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `a79e5229843e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+46/-14，可读 patch 162 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Support pp for qwen2-vl」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Model] Support pp for qwen2-vl」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +22/-7 (29 lines); hunks: -45,7 +45,7; -68,6 +68,9; symbols: __init__, _validate_and_reshape_mm_tensor, forward, load_weights，涉及 `__init__, _validate_and_reshape_mm_tensor, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +22/-7 (29 lines); hunks: -45,7 +45,7; -68,6 +68,9; symbols: __init__, _validate_and_reshape_mm_tensor, forward, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -45,7 +45,7 @@
-from vllm.distributed import parallel_state
+from vllm.distributed import get_pp_group, parallel_state
@@ -68,6 +68,9 @@
+from .utils import (PPMissingLayer, is_pp_missing_parameter,
+                    make_empty_intermediate_tensors_factory)
@@ -856,15 +859,21 @@ def __init__(self,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +22/-7
- 验证与风险: diff 自带测试面 `tests/distributed/test_pipeline_parallel.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #8770 - [Hardware][CPU] Enable mrope and support Qwen2-VL on CPU backend

- 链接: https://github.com/vllm-project/vllm/pull/8770
- 状态/时间: merged / 2024-09-25
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/8770 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `c23953675f78`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+99/-9，可读 patch 202 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Hardware][CPU] Enable mrope and support Qwen2-VL on CPU backend」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Hardware][CPU] Enable mrope and support Qwen2-VL on CPU backend」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +16/-0 (16 lines); hunks: -67,6 +67,7; -281,6 +282,21 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +16/-0 (16 lines); hunks: -67,6 +67,7; -281,6 +282,21 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -67,6 +67,7 @@
+from vllm.utils import is_cpu
@@ -281,6 +282,21 @@ def forward(
+        elif is_cpu():
+            seq_length = q.size(1)
+            q, k, v = [rearrange(x, "b s h d -> b h s d") for x in [q, k, v]]
+            attention_mask = torch.zeros([1, seq_length, seq_length],
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +16/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`, `vllm/worker/cpu_model_runner.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8837 - [Misc] Update config loading for Qwen2-VL and remove Granite

- 链接: https://github.com/vllm-project/vllm/pull/8837
- 状态/时间: merged / 2024-09-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/8837 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `4bb98f2190aa`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+144/-224，可读 patch 448 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Update config loading for Qwen2-VL and remove Granite」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Update config loading for Qwen2-VL and remove Granite」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +2/-3 (5 lines); hunks: -31,12 +31,9; -66,6 +63,8。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +2/-3 (5 lines); hunks: -31,12 +31,9; -66,6 +63,8
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -31,12 +31,9 @@
-from transformers import Qwen2VLConfig
-from transformers.models.qwen2_vl.configuration_qwen2_vl import (
-    Qwen2VLVisionConfig)
@@ -66,6 +63,8 @@
+from vllm.transformers_utils.configs.qwen2vl import (Qwen2VLConfig,
+                                                     Qwen2VLVisionConfig)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/granite.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/transformers_utils/config.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #9250 - [Misc] Standardize RoPE handling for Qwen2-VL

- 链接: https://github.com/vllm-project/vllm/pull/9250
- 状态/时间: merged / 2024-10-16
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/9250 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `7e7eae338d27`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 16 个文件，+102/-200，可读 patch 533 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Standardize RoPE handling for Qwen2-VL」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Standardize RoPE handling for Qwen2-VL」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +4/-4 (8 lines); hunks: -34,6 +34,8; -62,8 +64,7; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +4/-4 (8 lines); hunks: -34,6 +34,8; -62,8 +64,7; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -34,6 +34,8 @@
+from transformers.models.qwen2_vl.configuration_qwen2_vl import (
+    Qwen2VLConfig, Qwen2VLVisionConfig)
@@ -62,8 +64,7 @@
-from vllm.transformers_utils.configs.qwen2vl import (Qwen2VLConfig,
-                                                     Qwen2VLVisionConfig)
+from vllm.transformers_utils.config import uses_mrope
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +4/-4
- 验证与风险: diff 自带测试面 `tests/kernels/test_pos_encoding.py`, `tests/lora/test_layers.py`, `tests/test_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #10112 - [Bugfix] Make image processor respect `mm_processor_kwargs` for Qwen2-VL

- 链接: https://github.com/vllm-project/vllm/pull/10112
- 状态/时间: merged / 2024-11-07
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/10112 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `999df95b4eef`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+23/-10，可读 patch 68 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Make image processor respect `mm_processor_kwargs` for Qwen2-VL」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] Make image processor respect `mm_processor_kwargs` for Qwen2-VL」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +23/-10 (33 lines); hunks: -22,8 +22,8; -558,6 +558,17 @@ def forward(; symbols: forward, get_mm_processor_kwargs, mm_input_mapper_for_qwen2_vl, get_max_qwen2_vl_mm_tokens，涉及 `forward, get_mm_processor_kwargs, mm_input_mapper_for_qwen2_vl`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +23/-10 (33 lines); hunks: -22,8 +22,8; -558,6 +558,17 @@ def forward(; symbols: forward, get_mm_processor_kwargs, mm_input_mapper_for_qwen2_vl, get_max_qwen2_vl_mm_tokens
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -22,8 +22,8 @@
-from typing import (Any, Callable, Iterable, List, Literal, Mapping, Optional,
-                    Tuple, Type, TypedDict, Union)
+from typing import (Any, Callable, Dict, Iterable, List, Literal, Mapping,
+                    Optional, Tuple, Type, TypedDict, Union)
@@ -558,6 +558,17 @@ def forward(
+def get_mm_processor_kwargs(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +23/-10
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #10169 - [Bugfix] Ignore GPTQ quantization of Qwen2-VL visual module

- 链接: https://github.com/vllm-project/vllm/pull/10169
- 状态/时间: merged / 2024-11-09
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/10169 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `f83feccd7f66`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+12/-2，可读 patch 35 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Ignore GPTQ quantization of Qwen2-VL visual module」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] Ignore GPTQ quantization of Qwen2-VL visual module」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +12/-2 (14 lines); hunks: -51,7 +51,9; -982,7 +984,7 @@ def __init__(self,; symbols: __init__, _maybe_ignore_quant_config, _validate_and_reshape_mm_tensor，涉及 `__init__, _maybe_ignore_quant_config, _validate_and_reshape_mm_tensor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +12/-2 (14 lines); hunks: -51,7 +51,9; -982,7 +984,7 @@ def __init__(self,; symbols: __init__, _maybe_ignore_quant_config, _validate_and_reshape_mm_tensor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -51,7 +51,9 @@
-from vllm.model_executor.layers.quantization import QuantizationConfig
+from vllm.model_executor.layers.quantization import (GPTQConfig,
+                                                     GPTQMarlinConfig,
+                                                     QuantizationConfig)
@@ -982,7 +984,7 @@ def __init__(self,
-            quant_config=quant_config,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +12/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #10221 - [Model] Add support for Qwen2-VL video embeddings input & multiple image embeddings input with varied resolutions

- 链接: https://github.com/vllm-project/vllm/pull/10221
- 状态/时间: merged / 2024-11-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/10221 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `3945c82346da`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+578/-32，可读 patch 709 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Add support for Qwen2-VL video embeddings input & multiple image embeddings input with varied resolutions」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `tests/models/decoder_only/vision_language/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Model] Add support for Qwen2-VL video embeddings input & multiple image embeddings input with varied resolutions」；主要实现面是 `tests/models/decoder_only/vision_language/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/decoder_only/vision_language/test_qwen2_vl.py` added +428/-0 (428 lines); hunks: -0,0 +1,428; symbols: qwen2_vl_chat_template, Qwen2VLPromptImageEmbeddingInput, Qwen2VLPromptVideoEmbeddingInput, batch_make_image_embeddings，涉及 `qwen2_vl_chat_template, Qwen2VLPromptImageEmbeddingInput, Qwen2VLPromptVideoEmbeddingInput`；`vllm/model_executor/models/qwen2_vl.py` modified +149/-31 (180 lines); hunks: -79,7 +79,7; -92,17 +92,31 @@ class Qwen2VLImagePixelInputs(TypedDict):; symbols: Qwen2VLImagePixelInputs, Qwen2VLImageEmbeddingInputs, Qwen2VLVideoInputs, Qwen2VLVideoPixelInputs，涉及 `Qwen2VLImagePixelInputs, Qwen2VLImageEmbeddingInputs, Qwen2VLVideoInputs`。
- 代码 diff 细节:
  - `tests/models/decoder_only/vision_language/test_qwen2_vl.py` added +428/-0 (428 lines); hunks: -0,0 +1,428; symbols: qwen2_vl_chat_template, Qwen2VLPromptImageEmbeddingInput, Qwen2VLPromptVideoEmbeddingInput, batch_make_image_embeddings
  - `vllm/model_executor/models/qwen2_vl.py` modified +149/-31 (180 lines); hunks: -79,7 +79,7; -92,17 +92,31 @@ class Qwen2VLImagePixelInputs(TypedDict):; symbols: Qwen2VLImagePixelInputs, Qwen2VLImageEmbeddingInputs, Qwen2VLVideoInputs, Qwen2VLVideoPixelInputs
- 关键代码摘录:

```diff
diff -- tests/models/decoder_only/vision_language/test_qwen2_vl.py
@@ -0,0 +1,428 @@
+from typing import Any, List, Optional, Tuple, Type, TypedDict, Union
+import numpy.typing as npt
+import pytest
+import torch
+from PIL import Image
+from vllm.entrypoints.llm import LLM
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -79,7 +79,7 @@
-    data: torch.Tensor
+    pixel_values: torch.Tensor
@@ -92,17 +92,31 @@ class Qwen2VLImagePixelInputs(TypedDict):
-    data: torch.Tensor
-    """Shape: `(batch_size * num_images, image_feature_size, hidden_size)`
-    `hidden_size` must match the hidden size of language model backbone.
```

- 已读文件:
  - tests: `tests/models/decoder_only/vision_language/test_qwen2_vl.py` added +428/-0
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +149/-31
- 验证与风险: diff 自带测试面 `tests/models/decoder_only/vision_language/test_qwen2_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11258 - [Model] Refactor Qwen2-VL to use merged multimodal processor

- 链接: https://github.com/vllm-project/vllm/pull/11258
- 状态/时间: merged / 2024-12-19
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/11258 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_audio.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `e24113a8fe5d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+277/-527，可读 patch 1006 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Refactor Qwen2-VL to use merged multimodal processor」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `vllm/model_executor/models/qwen2_vl.py`, `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_audio.py`；技术摘要: 覆盖「[Model] Refactor Qwen2-VL to use merged multimodal processor」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`, `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_audio.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +187/-393 (580 lines); hunks: -22,28 +22,26; -56,14 +54,14; symbols: Qwen2VisionMLP, __init__, load_weights, get_mm_processor_kwargs，涉及 `Qwen2VisionMLP, __init__, load_weights`；`tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py` modified +65/-127 (192 lines); hunks: -1,12 +1,9; -20,22 +17,9; symbols: image_input_mapper_for_qwen2_vl, input_processor_for_qwen2_vl, qwen2_vl_context, processor_for_qwen2_vl，涉及 `image_input_mapper_for_qwen2_vl, input_processor_for_qwen2_vl, qwen2_vl_context`；`vllm/model_executor/models/qwen2_audio.py` modified +3/-1 (4 lines); hunks: -164,7 +164,9 @@ def _get_dummy_mm_inputs(; symbols: _get_dummy_mm_inputs，涉及 `_get_dummy_mm_inputs`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +187/-393 (580 lines); hunks: -22,28 +22,26; -56,14 +54,14; symbols: Qwen2VisionMLP, __init__, load_weights, get_mm_processor_kwargs
  - `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py` modified +65/-127 (192 lines); hunks: -1,12 +1,9; -20,22 +17,9; symbols: image_input_mapper_for_qwen2_vl, input_processor_for_qwen2_vl, qwen2_vl_context, processor_for_qwen2_vl
  - `vllm/model_executor/models/qwen2_audio.py` modified +3/-1 (4 lines); hunks: -164,7 +164,9 @@ def _get_dummy_mm_inputs(; symbols: _get_dummy_mm_inputs
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -22,28 +22,26 @@
-from typing import (Any, Callable, Dict, Iterable, List, Literal, Mapping,
-                    Optional, Set, Tuple, Type, TypedDict, Union)
+from typing import (Any, Iterable, List, Literal, Mapping, Optional, Set,
+                    Tuple, Type, TypedDict, Union)
-from transformers.image_utils import (get_image_size,
-                                      infer_channel_dimension_format,
diff -- tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py
@@ -1,12 +1,9 @@
-import torch
-from PIL.Image import Image
-from vllm.inputs import InputContext, token_inputs
-from vllm.multimodal import MultiModalRegistry
+from vllm.inputs import InputContext, InputProcessingContext
@@ -20,22 +17,9 @@
diff -- vllm/model_executor/models/qwen2_audio.py
@@ -164,7 +164,9 @@ def _get_dummy_mm_inputs(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +187/-393; `vllm/model_executor/models/qwen2_audio.py` modified +3/-1
  - tests: `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py` modified +65/-127
- 验证与风险: diff 自带测试面 `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_qwen2_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11430 - [Bugfix] Fix Qwen2-VL LoRA weight loading

- 链接: https://github.com/vllm-project/vllm/pull/11430
- 状态/时间: merged / 2024-12-24
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/11430 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `b1b1038fbdc1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+168/-14，可读 patch 298 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen2-VL LoRA weight loading」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen2-VL LoRA weight loading」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +6/-6 (12 lines); hunks: -901,6 +901,11 @@ class Qwen2VLForConditionalGeneration(nn.Module, SupportsMu...; -1190,11 +1195,6 @@ def sample(; symbols: Qwen2VLForConditionalGeneration, __init__, sample, load_weights，涉及 `Qwen2VLForConditionalGeneration, __init__, sample`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +6/-6 (12 lines); hunks: -901,6 +901,11 @@ class Qwen2VLForConditionalGeneration(nn.Module, SupportsMu...; -1190,11 +1195,6 @@ def sample(; symbols: Qwen2VLForConditionalGeneration, __init__, sample, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -901,6 +901,11 @@ class Qwen2VLForConditionalGeneration(nn.Module, SupportsMultiModal,
+    # To ensure correct weight loading and mapping.
+    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
+        "lm_head.": "language_model.lm_head.",
+        "model.": "language_model.model.",
+    })
@@ -1190,11 +1195,6 @@ def sample(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +6/-6
- 验证与风险: diff 自带测试面 `tests/lora/conftest.py`, `tests/lora/test_lora_checkpoints.py`, `tests/lora/test_qwen2vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11663 - [Misc] Optimize Qwen2-VL LoRA test

- 链接: https://github.com/vllm-project/vllm/pull/11663
- 状态/时间: merged / 2025-01-01
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/11663 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `11d8a091c6c7`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+21/-4，可读 patch 67 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Optimize Qwen2-VL LoRA test」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Optimize Qwen2-VL LoRA test」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +19/-1 (20 lines); hunks: -53,6 +53,7; -925,15 +926,23 @@ class Qwen2VLForConditionalGeneration(nn.Module, SupportsM...; symbols: Qwen2VLForConditionalGeneration, load_weights, get_mm_mapping，涉及 `Qwen2VLForConditionalGeneration, load_weights, get_mm_mapping`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +19/-1 (20 lines); hunks: -53,6 +53,7; -925,15 +926,23 @@ class Qwen2VLForConditionalGeneration(nn.Module, SupportsM...; symbols: Qwen2VLForConditionalGeneration, load_weights, get_mm_mapping
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -53,6 +53,7 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -925,15 +926,23 @@ class Qwen2VLForConditionalGeneration(nn.Module, SupportsMultiModal,
-    # TODO Support LoRA for the visual encoder in the future.
+        # vision tower
+        "qkv",
+        "attn.proj",  # Distinguish patch_embed.proj
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +19/-1
- 验证与风险: diff 自带测试面 `tests/lora/test_qwen2vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #12128 - [V1] Add V1 support of Qwen2-VL

- 链接: https://github.com/vllm-project/vllm/pull/12128
- 状态/时间: merged / 2025-01-19
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/12128 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `81763c58a01e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 9 个文件，+292/-85，可读 patch 616 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[V1] Add V1 support of Qwen2-VL」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `vllm/model_executor/models/qwen2_vl.py`, `tests/models/decoder_only/vision_language/test_qwen2_vl.py`；技术摘要: 覆盖「[V1] Add V1 support of Qwen2-VL」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`, `tests/models/decoder_only/vision_language/test_qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +78/-64 (142 lines); hunks: -67,11 +67,15; -135,7 +139,7 @@ class Qwen2VLVideoEmbeddingInputs(TypedDict):; symbols: Qwen2VLVideoEmbeddingInputs, forward, load_weights, get_num_frames_with_most_features，涉及 `Qwen2VLVideoEmbeddingInputs, forward, load_weights`；`tests/models/decoder_only/vision_language/test_qwen2_vl.py` modified +8/-10 (18 lines); hunks: -105,7 +105,7 @@ def batch_make_image_embeddings(; -124,11 +124,10 @@ def batch_make_image_embeddings(; symbols: batch_make_image_embeddings, batch_make_video_embeddings，涉及 `batch_make_image_embeddings, batch_make_video_embeddings`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +78/-64 (142 lines); hunks: -67,11 +67,15; -135,7 +139,7 @@ class Qwen2VLVideoEmbeddingInputs(TypedDict):; symbols: Qwen2VLVideoEmbeddingInputs, forward, load_weights, get_num_frames_with_most_features
  - `tests/models/decoder_only/vision_language/test_qwen2_vl.py` modified +8/-10 (18 lines); hunks: -105,7 +105,7 @@ def batch_make_image_embeddings(; -124,11 +124,10 @@ def batch_make_image_embeddings(; symbols: batch_make_image_embeddings, batch_make_video_embeddings
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -67,11 +67,15 @@
-                    init_vllm_registered_model, maybe_prefix)
+                    init_vllm_registered_model, maybe_prefix,
+                    merge_multimodal_embeddings)
+# For profile run
+_MAX_FRAMES_PER_VIDEO = 16
@@ -135,7 +139,7 @@ class Qwen2VLVideoEmbeddingInputs(TypedDict):
diff -- tests/models/decoder_only/vision_language/test_qwen2_vl.py
@@ -105,7 +105,7 @@ def batch_make_image_embeddings(
-    # pixel values to embeddinds & grid_thws
+    # pixel values to embeddings & grid_thws
@@ -124,11 +124,10 @@ def batch_make_image_embeddings(
-        cur_batch_embed_len = sum([
-            grid_thw.prod() // merge_size // merge_size
+        cur_batch_embed_len = sum(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +78/-64
  - tests: `tests/models/decoder_only/vision_language/test_qwen2_vl.py` modified +8/-10
- 验证与风险: diff 自带测试面 `tests/models/decoder_only/vision_language/test_qwen2_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #12944 - [Misc] Add qwen2.5-vl BNB support

- 链接: https://github.com/vllm-project/vllm/pull/12944
- 状态/时间: merged / 2025-02-08
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/12944 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `4c8dd12ef347`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+29/-30，可读 patch 97 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Add qwen2.5-vl BNB support」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Misc] Add qwen2.5-vl BNB support」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +29/-30 (59 lines); hunks: -40,7 +40,7; -207,11 +207,12 @@ def __init__(; symbols: __init__, split_qkv, forward，涉及 `__init__, split_qkv, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +29/-30 (59 lines); hunks: -40,7 +40,7; -207,11 +207,12 @@ def __init__(; symbols: __init__, split_qkv, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -40,7 +40,7 @@
-from vllm.distributed import parallel_state
+from vllm.distributed import parallel_state, tensor_model_parallel_all_gather
@@ -207,11 +207,12 @@ def __init__(
-        world_size = parallel_state.get_tensor_model_parallel_world_size()
+        self.tp_size = parallel_state.get_tensor_model_parallel_world_size()
+        self.tp_rank = parallel_state.get_tensor_model_parallel_rank()
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +29/-30
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13148 - [Bugfix] Fix num video tokens calculation for Qwen2-VL

- 链接: https://github.com/vllm-project/vllm/pull/13148
- 状态/时间: merged / 2025-02-12
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/13148 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `985b4a2b1989`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+5/-1，可读 patch 13 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix num video tokens calculation for Qwen2-VL」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] Fix num video tokens calculation for Qwen2-VL」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +5/-1 (6 lines); hunks: -800,7 +800,11 @@ def _get_vision_info(; symbols: _get_vision_info，涉及 `_get_vision_info`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +5/-1 (6 lines); hunks: -800,7 +800,11 @@ def _get_vision_info(; symbols: _get_vision_info
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -800,7 +800,11 @@ def _get_vision_info(
-        grid_t = max(num_frames // temporal_patch_size, 1)
+        # NOTE: Frames are padded to be divisible by `temporal_patch_size`
+        # https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L294
+        padded_num_frames = num_frames + num_frames % temporal_patch_size
+        grid_t = max(padded_num_frames // temporal_patch_size, 1)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13155 - [Misc] Qwen2.5-VL Optimization

- 链接: https://github.com/vllm-project/vllm/pull/13155
- 状态/时间: merged / 2025-02-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/13155 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `02ed8a1fbe41`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+47/-51，可读 patch 152 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Qwen2.5-VL Optimization」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Qwen2.5-VL Optimization」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +25/-36 (61 lines); hunks: -45,6 +45,7; -271,8 +272,13 @@ def forward(; symbols: forward, Qwen2RMSNorm, __init__，涉及 `forward, Qwen2RMSNorm, __init__`；`vllm/model_executor/models/qwen2_vl.py` modified +22/-15 (37 lines); hunks: -226,11 +226,15 @@ def apply_rotary_emb_torch(x: torch.Tensor,; -336,20 +340,23 @@ def forward(; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision, forward，涉及 `apply_rotary_emb_torch, apply_rotary_pos_emb_vision, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +25/-36 (61 lines); hunks: -45,6 +45,7; -271,8 +272,13 @@ def forward(; symbols: forward, Qwen2RMSNorm, __init__
  - `vllm/model_executor/models/qwen2_vl.py` modified +22/-15 (37 lines); hunks: -226,11 +226,15 @@ def apply_rotary_emb_torch(x: torch.Tensor,; -336,20 +340,23 @@ def forward(; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -45,6 +45,7 @@
+from vllm.model_executor.layers.layernorm import RMSNorm
@@ -271,8 +272,13 @@ def forward(
-            q = apply_rotary_pos_emb_vision(q, rotary_pos_emb)
-            k = apply_rotary_pos_emb_vision(k, rotary_pos_emb)
+            use_flash_attn = self.attn_backend == _Backend.FLASH_ATTN
+            q = apply_rotary_pos_emb_vision(q,
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -226,11 +226,15 @@ def apply_rotary_emb_torch(x: torch.Tensor,
-                                freqs: torch.Tensor) -> torch.Tensor:
+                                freqs: torch.Tensor,
+                                use_flash_attn=False) -> torch.Tensor:
-    output = apply_rotary_emb_torch(t_, cos, sin).type_as(t)
+    apply_rotary_emb = apply_rotary_emb_torch
+    if use_flash_attn:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +25/-36; `vllm/model_executor/models/qwen2_vl.py` modified +22/-15
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13286 - [Bugfix] Fix qwen2.5-vl image processor

- 链接: https://github.com/vllm-project/vllm/pull/13286
- 状态/时间: merged / 2025-02-15
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/13286 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `7fdaaf48ef2a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+17/-6，可读 patch 67 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix qwen2.5-vl image processor」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] Fix qwen2.5-vl image processor」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +8/-5 (13 lines); hunks: -33,10 +33,11; -693,7 +694,8 @@ def get_hf_processor(; symbols: get_hf_processor, get_image_processor，涉及 `get_hf_processor, get_image_processor`；`vllm/model_executor/models/qwen2_vl.py` modified +9/-1 (10 lines); hunks: -31,7 +31,9; -759,7 +761,13 @@ def get_image_processor(; symbols: get_image_processor, get_supported_mm_limits，涉及 `get_image_processor, get_supported_mm_limits`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +8/-5 (13 lines); hunks: -33,10 +33,11; -693,7 +694,8 @@ def get_hf_processor(; symbols: get_hf_processor, get_image_processor
  - `vllm/model_executor/models/qwen2_vl.py` modified +9/-1 (10 lines); hunks: -31,7 +31,9; -759,7 +761,13 @@ def get_image_processor(; symbols: get_image_processor, get_supported_mm_limits
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -33,10 +33,11 @@
-from transformers.models.qwen2_5_vl import (Qwen2_5_VLImageProcessor,
-                                            Qwen2_5_VLProcessor)
+from transformers.models.qwen2_5_vl import Qwen2_5_VLProcessor
+from transformers.models.qwen2_vl import (Qwen2VLImageProcessor,
+                                          Qwen2VLImageProcessorFast)
@@ -693,7 +694,8 @@ def get_hf_processor(
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -31,7 +31,9 @@
+from packaging.version import Version
+from transformers import __version__ as TRANSFORMERS_VERSION
@@ -759,7 +761,13 @@ def get_image_processor(
-        assert isinstance(image_processor, Qwen2VLImageProcessor)
+        if Version(TRANSFORMERS_VERSION) >= Version("4.49"):
+            from transformers.models.qwen2_vl import Qwen2VLImageProcessorFast
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +8/-5; `vllm/model_executor/models/qwen2_vl.py` modified +9/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13533 - [Misc] add mm_processor_kwargs to extra_body for Qwen2.5-VL

- 链接: https://github.com/vllm-project/vllm/pull/13533
- 状态/时间: merged / 2025-02-20
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/13533 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `041e29471671`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+18/-2，可读 patch 55 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] add mm_processor_kwargs to extra_body for Qwen2.5-VL」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Misc] add mm_processor_kwargs to extra_body for Qwen2.5-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +1/-1 (2 lines); hunks: -689,7 +689,7 @@ def get_hf_processor(; symbols: get_hf_processor，涉及 `get_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +1/-1 (2 lines); hunks: -689,7 +689,7 @@ def get_hf_processor(; symbols: get_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -689,7 +689,7 @@ def get_hf_processor(
-        fps: Optional[float] = None,
+        fps: Optional[Union[float, List[float]]] = None,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/entrypoints/openai/protocol.py`, `vllm/entrypoints/openai/serving_engine.py`, `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13968 - [Bugfix] Fix qwen2.5-vl overflow issue

- 链接: https://github.com/vllm-project/vllm/pull/13968
- 状态/时间: merged / 2025-02-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/13968 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `78648758794e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+22/-15，可读 patch 83 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix qwen2.5-vl overflow issue」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Bugfix] Fix qwen2.5-vl overflow issue」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-1 (7 lines); hunks: -63,7 +63,7; -641,6 +641,11 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-1 (7 lines); hunks: -63,7 +63,7; -641,6 +641,11 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -63,7 +63,7 @@
-from .utils import (AutoWeightsLoader, WeightsMapper,
+from .utils import (AutoWeightsLoader, WeightsMapper, cast_overflow_tensors,
@@ -641,6 +641,11 @@ def forward(
+        # For Qwen2.5-VL-3B, float16 will overflow at last block
+        # for long visual tokens sequences.
+        if hidden_states.dtype == torch.float16:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/minicpmo.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/utils.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #14377 - [Perf]:Optimize qwen2-vl to reduce cudaMemcpyAsync

- 链接: https://github.com/vllm-project/vllm/pull/14377
- 状态/时间: merged / 2025-03-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/14377 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `70b808fe1a63`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+70/-24，可读 patch 186 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Perf]:Optimize qwen2-vl to reduce cudaMemcpyAsync」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Perf]:Optimize qwen2-vl to reduce cudaMemcpyAsync」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +37/-12 (49 lines); hunks: -303,10 +303,12 @@ def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tens...; -329,7 +331,6 @@ def forward(; symbols: split_qkv, forward, __init__，涉及 `split_qkv, forward, __init__`；`vllm/model_executor/models/qwen2_5_vl.py` modified +33/-12 (45 lines); hunks: -255,10 +255,12 @@ def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tens...; -285,7 +287,6 @@ def forward(; symbols: split_qkv, forward, __init__，涉及 `split_qkv, forward, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +37/-12 (49 lines); hunks: -303,10 +303,12 @@ def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tens...; -329,7 +331,6 @@ def forward(; symbols: split_qkv, forward, __init__
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +33/-12 (45 lines); hunks: -255,10 +255,12 @@ def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tens...; -285,7 +287,6 @@ def forward(; symbols: split_qkv, forward, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -303,10 +303,12 @@ def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
-        self,
-        x: torch.Tensor,
-        cu_seqlens: torch.Tensor,
-        rotary_pos_emb: torch.Tensor,
+            self,
+            x: torch.Tensor,
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -255,10 +255,12 @@ def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
-        self,
-        x: torch.Tensor,
-        cu_seqlens: torch.Tensor,
-        rotary_pos_emb: torch.Tensor,
+            self,
+            x: torch.Tensor,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +37/-12; `vllm/model_executor/models/qwen2_5_vl.py` modified +33/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15200 - [Bugfix] Fix incorrect qwen2.5-vl attention mask pre-computation

- 链接: https://github.com/vllm-project/vllm/pull/15200
- 状态/时间: merged / 2025-03-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/15200 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `1e508343e1ec`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+37/-4，可读 patch 72 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix incorrect qwen2.5-vl attention mask pre-computation」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Bugfix] Fix incorrect qwen2.5-vl attention mask pre-computation」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-4 (10 lines); hunks: -647,15 +647,17 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-4 (10 lines); hunks: -647,15 +647,17 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -647,15 +647,17 @@ def forward(
-        if self.attn_backend == _Backend.FLASH_ATTN:
-            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
-        elif self.attn_backend == _Backend.XFORMERS:
-            seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
+            # pre-compute cu_seqlens for window attn
+            if self.attn_backend == _Backend.FLASH_ATTN:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-4
- 验证与风险: diff 自带测试面 `tests/models/decoder_only/vision_language/test_models.py`, `tests/models/decoder_only/vision_language/vlm_utils/custom_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15273 - [Misc] Add attention mask pre-computation optimization back to Qwen2.5-VL

- 链接: https://github.com/vllm-project/vllm/pull/15273
- 状态/时间: merged / 2025-03-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/15273 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `47c712621316`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+35/-16，可读 patch 88 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Add attention mask pre-computation optimization back to Qwen2.5-VL」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Add attention mask pre-computation optimization back to Qwen2.5-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +23/-10 (33 lines); hunks: -608,6 +608,17 @@ def get_window_index(self, grid_thw):; -645,25 +656,27 @@ def forward(; symbols: get_window_index, compute_attn_mask_seqlen, forward，涉及 `get_window_index, compute_attn_mask_seqlen, forward`；`vllm/model_executor/models/qwen2_vl.py` modified +12/-6 (18 lines); hunks: -617,6 +617,16 @@ def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:; -638,12 +648,8 @@ def forward(; symbols: rot_pos_emb, compute_attn_mask_seqlen, forward，涉及 `rot_pos_emb, compute_attn_mask_seqlen, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +23/-10 (33 lines); hunks: -608,6 +608,17 @@ def get_window_index(self, grid_thw):; -645,25 +656,27 @@ def forward(; symbols: get_window_index, compute_attn_mask_seqlen, forward
  - `vllm/model_executor/models/qwen2_vl.py` modified +12/-6 (18 lines); hunks: -617,6 +617,16 @@ def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:; -638,12 +648,8 @@ def forward(; symbols: rot_pos_emb, compute_attn_mask_seqlen, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -608,6 +608,17 @@ def get_window_index(self, grid_thw):
+    def compute_attn_mask_seqlen(
+        self,
+        cu_seqlens: torch.Tensor,
+    ) -> tuple[Optional[int], Optional[list[int]]]:
+        max_seqlen, seqlens = None, None
+        if self.attn_backend == _Backend.FLASH_ATTN:
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -617,6 +617,16 @@ def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
+    def compute_attn_mask_seqlen(
+            self, cu_seqlens: torch.Tensor
+    ) -> tuple[Optional[int], Optional[list[int]]]:
+        max_seqlen, seqlens = None, None
+        if self.attn_backend == _Backend.FLASH_ATTN:
+            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +23/-10; `vllm/model_executor/models/qwen2_vl.py` modified +12/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15130 - [Model][VLM] Add Qwen2.5-Omni model support (thinker only)

- 链接: https://github.com/vllm-project/vllm/pull/15130
- 状态/时间: merged / 2025-04-19
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/15130 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `2c1bd848a668`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 23 个文件，+1852/-82，可读 patch 2363 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model][VLM] Add Qwen2.5-Omni model support (thinker only)」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Model][VLM] Add Qwen2.5-Omni model support (thinker only)」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` added +977/-0 (977 lines); hunks: -0,0 +1,977; symbols: _qwen2_5_omni_thinker_field_config, Qwen2_5OmniThinkerMultiModalDataParser, _parse_audio_data, Qwen2_5OmniThinkerProcessingInfo，涉及 `_qwen2_5_omni_thinker_field_config, Qwen2_5OmniThinkerMultiModalDataParser, _parse_audio_data`；`vllm/model_executor/models/qwen2_5_vl.py` modified +51/-28 (79 lines); hunks: -38,13 +38,14; -195,6 +196,23 @@ def forward(self, x: torch.Tensor):; symbols: forward, all_gather_interleave, Qwen2_5_VisionAttention, __init__，涉及 `forward, all_gather_interleave, Qwen2_5_VisionAttention`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` added +977/-0 (977 lines); hunks: -0,0 +1,977; symbols: _qwen2_5_omni_thinker_field_config, Qwen2_5OmniThinkerMultiModalDataParser, _parse_audio_data, Qwen2_5OmniThinkerProcessingInfo
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +51/-28 (79 lines); hunks: -38,13 +38,14; -195,6 +196,23 @@ def forward(self, x: torch.Tensor):; symbols: forward, all_gather_interleave, Qwen2_5_VisionAttention, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -0,0 +1,977 @@
+# SPDX-License-Identifier: Apache-2.0
+# Copyright 2024 The Qwen team.
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
+# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -38,13 +38,14 @@
-from vllm.distributed import parallel_state, tensor_model_parallel_all_gather
+from vllm.distributed import parallel_state
+                                               QKVParallelLinear,
@@ -195,6 +196,23 @@ def forward(self, x: torch.Tensor):
+def all_gather_interleave(local_tensor, hidden_size: int, tp_size: int):
+    """All-gather the input tensor interleavely across model parallel group."""
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` added +977/-0; `vllm/model_executor/models/qwen2_5_vl.py` modified +51/-28
- 验证与风险: diff 自带测试面 `tests/models/decoder_only/vision_language/test_models.py`, `tests/models/multimodal/processing/test_common.py`, `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16872 - [Model] Qwen2.5-Omni Cleanup

- 链接: https://github.com/vllm-project/vllm/pull/16872
- 状态/时间: merged / 2025-04-19
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/16872 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `5124f5bf51b8`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+2/-5，可读 patch 21 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Qwen2.5-Omni Cleanup」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[Model] Qwen2.5-Omni Cleanup」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-3 (3 lines); hunks: -518,9 +518,6 @@ def _apply_hf_processor_main(; symbols: _apply_hf_processor_main，涉及 `_apply_hf_processor_main`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-3 (3 lines); hunks: -518,9 +518,6 @@ def _apply_hf_processor_main(; symbols: _apply_hf_processor_main
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -518,9 +518,6 @@ def _apply_hf_processor_main(
-        print(prompt)
-        print(hf_processor_mm_kwargs)
-        print(mm_items)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16907 - [Bugfix] Fix distributed bug in Qwen2.5-VL & Qwen2.5-Omni

- 链接: https://github.com/vllm-project/vllm/pull/16907
- 状态/时间: merged / 2025-04-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/16907 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `26c0406555a5`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-2，可读 patch 11 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix distributed bug in Qwen2.5-VL & Qwen2.5-Omni」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Bugfix] Fix distributed bug in Qwen2.5-VL & Qwen2.5-Omni」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +1/-2 (3 lines); hunks: -198,9 +198,8 @@ def forward(self, x: torch.Tensor):; symbols: forward, all_gather_interleave，涉及 `forward, all_gather_interleave`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +1/-2 (3 lines); hunks: -198,9 +198,8 @@ def forward(self, x: torch.Tensor):; symbols: forward, all_gather_interleave
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -198,9 +198,8 @@ def forward(self, x: torch.Tensor):
-    import torch.distributed as dist
-    dist.all_gather(gathered_tensors, local_tensor)
+    parallel_state.get_tp_group().all_gather(gathered_tensors, local_tensor)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16974 - [Bugfix] Fix distributed bug again in Qwen2.5-VL & Qwen2.5-Omni

- 链接: https://github.com/vllm-project/vllm/pull/16974
- 状态/时间: merged / 2025-04-22
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/16974 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `571e8dd65e2a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+4/-1，可读 patch 13 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix distributed bug again in Qwen2.5-VL & Qwen2.5-Omni」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Bugfix] Fix distributed bug again in Qwen2.5-VL & Qwen2.5-Omni」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-1 (5 lines); hunks: -198,8 +198,11 @@ def forward(self, x: torch.Tensor):; symbols: forward, all_gather_interleave，涉及 `forward, all_gather_interleave`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-1 (5 lines); hunks: -198,8 +198,11 @@ def forward(self, x: torch.Tensor):; symbols: forward, all_gather_interleave
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -198,8 +198,11 @@ def forward(self, x: torch.Tensor):
+    import torch.distributed as dist
-    parallel_state.get_tp_group().all_gather(gathered_tensors, local_tensor)
+    dist.all_gather(gathered_tensors,
+                    local_tensor,
+                    group=parallel_state.get_tp_group().device_group)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17301 - [Misc] Clean up Qwen2.5-Omni code

- 链接: https://github.com/vllm-project/vllm/pull/17301
- 状态/时间: merged / 2025-04-28
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/17301 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `8b464d9660a8`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+75/-94，可读 patch 221 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Clean up Qwen2.5-Omni code」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[Misc] Clean up Qwen2.5-Omni code」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +8/-51 (59 lines); hunks: -51,11 +51,9; -279,46 +277,17 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, apply, _maybe_apply_prompt_updates, _get_prompt_updates，涉及 `_get_mm_fields_config, apply, _maybe_apply_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +8/-51 (59 lines); hunks: -51,11 +51,9; -279,46 +277,17 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, apply, _maybe_apply_prompt_updates, _get_prompt_updates
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -51,11 +51,9 @@
-from vllm.multimodal.hasher import MultiModalHasher
-                                    MultiModalInputs, MultiModalKwargs,
-                                    NestedTensors)
+                                    MultiModalKwargs, NestedTensors)
@@ -279,46 +277,17 @@ def _get_mm_fields_config(
-    def apply(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +8/-51
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/multimodal/processing.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17726 - [Misc] Use `apply_rotary_emb` from vllm_flash_attn for Qwen2-VL vision RoPE

- 链接: https://github.com/vllm-project/vllm/pull/17726
- 状态/时间: merged / 2025-05-07
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/17726 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `c3e9d5060e89`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+6/-12，可读 patch 43 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Use `apply_rotary_emb` from vllm_flash_attn for Qwen2-VL vision RoPE」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Use `apply_rotary_emb` from vllm_flash_attn for Qwen2-VL vision RoPE」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-7 (9 lines); hunks: -297,13 +297,8 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/model_executor/models/qwen2_vl.py` modified +4/-5 (9 lines); hunks: -64,7 +64,7; -230,14 +230,13 @@ def apply_rotary_emb_torch(x: torch.Tensor,; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision，涉及 `apply_rotary_emb_torch, apply_rotary_pos_emb_vision`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-7 (9 lines); hunks: -297,13 +297,8 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/qwen2_vl.py` modified +4/-5 (9 lines); hunks: -64,7 +64,7; -230,14 +230,13 @@ def apply_rotary_emb_torch(x: torch.Tensor,; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -297,13 +297,8 @@ def forward(
-            use_flash_attn = self.attn_backend == _Backend.FLASH_ATTN
-            q = apply_rotary_pos_emb_vision(q,
-                                            rotary_pos_emb,
-                                            use_flash_attn=use_flash_attn)
-            k = apply_rotary_pos_emb_vision(k,
-                                            rotary_pos_emb,
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -64,7 +64,7 @@
-from vllm.platforms import _Backend
+from vllm.platforms import _Backend, current_platform
@@ -230,14 +230,13 @@ def apply_rotary_emb_torch(x: torch.Tensor,
-                                freqs: torch.Tensor,
-                                use_flash_attn=False) -> torch.Tensor:
+                                freqs: torch.Tensor) -> torch.Tensor:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-7; `vllm/model_executor/models/qwen2_vl.py` modified +4/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17838 - [Bugfix] `use_fast` failing to be propagated to Qwen2-VL image processor

- 链接: https://github.com/vllm-project/vllm/pull/17838
- 状态/时间: merged / 2025-05-08
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/17838 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `015815fe0141`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+15/-9，可读 patch 45 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] `use_fast` failing to be propagated to Qwen2-VL image processor」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] `use_fast` failing to be propagated to Qwen2-VL image processor」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-3 (8 lines); hunks: -145,9 +145,11 @@ def get_hf_processor(; symbols: get_hf_processor，涉及 `get_hf_processor`；`vllm/model_executor/models/qwen2_5_vl.py` modified +5/-3 (8 lines); hunks: -758,9 +758,11 @@ def get_hf_processor(; symbols: get_hf_processor，涉及 `get_hf_processor`；`vllm/model_executor/models/qwen2_vl.py` modified +5/-3 (8 lines); hunks: -759,9 +759,11 @@ def get_hf_processor(; symbols: get_hf_processor，涉及 `get_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-3 (8 lines); hunks: -145,9 +145,11 @@ def get_hf_processor(; symbols: get_hf_processor
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-3 (8 lines); hunks: -758,9 +758,11 @@ def get_hf_processor(; symbols: get_hf_processor
  - `vllm/model_executor/models/qwen2_vl.py` modified +5/-3 (8 lines); hunks: -759,9 +759,11 @@ def get_hf_processor(; symbols: get_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -145,9 +145,11 @@ def get_hf_processor(
-            image_processor=self.get_image_processor(min_pixels=min_pixels,
-                                                     max_pixels=max_pixels,
-                                                     size=size),
+            image_processor=self.get_image_processor(
+                min_pixels=min_pixels,
+                max_pixels=max_pixels,
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -758,9 +758,11 @@ def get_hf_processor(
-            image_processor=self.get_image_processor(min_pixels=min_pixels,
-                                                     max_pixels=max_pixels,
-                                                     size=size),
+            image_processor=self.get_image_processor(
+                min_pixels=min_pixels,
+                max_pixels=max_pixels,
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -759,9 +759,11 @@ def get_hf_processor(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-3; `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-3; `vllm/model_executor/models/qwen2_vl.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17973 - [PERF] Speed up Qwen2.5-VL model by speed up rotary position embedding const…

- 链接: https://github.com/vllm-project/vllm/pull/17973
- 状态/时间: merged / 2025-05-16
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/17973 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `67da5720d4ed`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+121/-83，可读 patch 285 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[PERF] Speed up Qwen2.5-VL model by speed up rotary position embedding const…」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[PERF] Speed up Qwen2.5-VL model by speed up rotary position embedding const…」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +121/-83 (204 lines); hunks: -25,7 +25,7; -478,8 +478,8 @@ def __init__(self, dim: int, theta: float = 10000.0) -> None:; symbols: __init__, dtype, device, rot_pos_emb，涉及 `__init__, dtype, device`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +121/-83 (204 lines); hunks: -25,7 +25,7; -478,8 +478,8 @@ def __init__(self, dim: int, theta: float = 10000.0) -> None:; symbols: __init__, dtype, device, rot_pos_emb
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -25,7 +25,7 @@
-from functools import partial
+from functools import lru_cache, partial
@@ -478,8 +478,8 @@ def __init__(self, dim: int, theta: float = 10000.0) -> None:
-        inv_freq = 1.0 / (theta
-                          **(torch.arange(0, dim, 2, dtype=torch.float) / dim))
+        inv_freq = 1.0 / (theta**(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +121/-83
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19054 - [Misc] Update `WeightsMapper` for qwen2-vl/qwen2.5-vl

- 链接: https://github.com/vllm-project/vllm/pull/19054
- 状态/时间: merged / 2025-06-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/19054 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `ec2dcd80bc17`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+18/-8，可读 patch 40 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Update `WeightsMapper` for qwen2-vl/qwen2.5-vl」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Misc] Update `WeightsMapper` for qwen2-vl/qwen2.5-vl」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +9/-4 (13 lines); hunks: -823,10 +823,15 @@ class Qwen2_5_VLForConditionalGeneration(nn.Module, Suppor...; symbols: Qwen2_5_VLForConditionalGeneration, __init__，涉及 `Qwen2_5_VLForConditionalGeneration, __init__`；`vllm/model_executor/models/qwen2_vl.py` modified +9/-4 (13 lines); hunks: -1071,10 +1071,15 @@ class Qwen2VLForConditionalGeneration(nn.Module, Support...; symbols: Qwen2VLForConditionalGeneration, __init__，涉及 `Qwen2VLForConditionalGeneration, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +9/-4 (13 lines); hunks: -823,10 +823,15 @@ class Qwen2_5_VLForConditionalGeneration(nn.Module, Suppor...; symbols: Qwen2_5_VLForConditionalGeneration, __init__
  - `vllm/model_executor/models/qwen2_vl.py` modified +9/-4 (13 lines); hunks: -1071,10 +1071,15 @@ class Qwen2VLForConditionalGeneration(nn.Module, Support...; symbols: Qwen2VLForConditionalGeneration, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -823,10 +823,15 @@ class Qwen2_5_VLForConditionalGeneration(nn.Module, SupportsMultiModal,
-    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
-        "lm_head.": "language_model.lm_head.",
-        "model.": "language_model.model.",
-    })
+    hf_to_vllm_mapper = WeightsMapper(
+        orig_to_new_prefix={
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -1071,10 +1071,15 @@ class Qwen2VLForConditionalGeneration(nn.Module, SupportsMultiModal,
-    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
-        "lm_head.": "language_model.lm_head.",
-        "model.": "language_model.model.",
-    })
+    hf_to_vllm_mapper = WeightsMapper(
+        orig_to_new_prefix={
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +9/-4; `vllm/model_executor/models/qwen2_vl.py` modified +9/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22069 - [FEAT][ROCm] Enable running Flash Attention as ViT attn backend for Qwen-VL models on ROCm platform.

- 链接: https://github.com/vllm-project/vllm/pull/22069
- 状态/时间: merged / 2025-08-02
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/22069 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `d3a6f2120bb6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+64/-39，可读 patch 212 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[FEAT][ROCm] Enable running Flash Attention as ViT attn backend for Qwen-VL models on ROCm platform.」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[FEAT][ROCm] Enable running Flash Attention as ViT attn backend for Qwen-VL models on ROCm platform.」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +13/-5 (18 lines); hunks: -250,11 +250,15 @@ def __init__(; -301,10 +305,13 @@ def forward(; symbols: __init__, split_qkv, forward, compute_attn_mask_seqlen，涉及 `__init__, split_qkv, forward`；`vllm/model_executor/models/qwen2_vl.py` modified +13/-5 (18 lines); hunks: -274,10 +274,14 @@ def __init__(; -324,10 +328,13 @@ def forward(; symbols: __init__, split_qkv, forward, compute_attn_mask_seqlen，涉及 `__init__, split_qkv, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +13/-5 (18 lines); hunks: -250,11 +250,15 @@ def __init__(; -301,10 +305,13 @@ def forward(; symbols: __init__, split_qkv, forward, compute_attn_mask_seqlen
  - `vllm/model_executor/models/qwen2_vl.py` modified +13/-5 (18 lines); hunks: -274,10 +274,14 @@ def __init__(; -324,10 +328,13 @@ def forward(; symbols: __init__, split_qkv, forward, compute_attn_mask_seqlen
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -250,11 +250,15 @@ def __init__(
-                _Backend.FLASH_ATTN, _Backend.TORCH_SDPA, _Backend.XFORMERS
+                _Backend.FLASH_ATTN, _Backend.TORCH_SDPA, _Backend.XFORMERS,
+                _Backend.ROCM_AITER_FA
+        self.is_flash_attn_backend = self.attn_backend in {
+            _Backend.FLASH_ATTN, _Backend.ROCM_AITER_FA
+        }
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -274,10 +274,14 @@ def __init__(
-                _Backend.FLASH_ATTN, _Backend.TORCH_SDPA, _Backend.XFORMERS
+                _Backend.FLASH_ATTN, _Backend.TORCH_SDPA, _Backend.XFORMERS,
+                _Backend.ROCM_AITER_FA
+        self.is_flash_attn_backend = self.attn_backend in {
+            _Backend.FLASH_ATTN, _Backend.ROCM_AITER_FA
+        }
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +13/-5; `vllm/model_executor/models/qwen2_vl.py` modified +13/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/vision.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22184 - [Model] Switch to Fused RMS norm in Qwen2.5_VL model.

- 链接: https://github.com/vllm-project/vllm/pull/22184
- 状态/时间: merged / 2025-08-07
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/22184 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `cbc8457b2663`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+7/-7，可读 patch 21 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Switch to Fused RMS norm in Qwen2.5_VL model.」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Model] Switch to Fused RMS norm in Qwen2.5_VL model.」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +7/-7 (14 lines); hunks: -396,13 +396,13 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +7/-7 (14 lines); hunks: -396,13 +396,13 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -396,13 +396,13 @@ def forward(
-        x = x + self.attn(self.norm1(x),
-                          cu_seqlens=cu_seqlens,
-                          rotary_pos_emb=rotary_pos_emb,
-                          max_seqlen=max_seqlen,
-                          seqlens=seqlens)
-        x = x + self.mlp(self.norm2(x))
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +7/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23058 - [Bugfix] fix Qwen2.5-Omni processor output mapping

- 链接: https://github.com/vllm-project/vllm/pull/23058
- 状态/时间: merged / 2025-08-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/23058 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `9f1c6422549d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+5/-0，可读 patch 12 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] fix Qwen2.5-Omni processor output mapping」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[Bugfix] fix Qwen2.5-Omni processor output mapping」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-0 (5 lines); hunks: -88,6 +88,11 @@ def _qwen2_5_omni_thinker_field_config(hf_inputs: Mapping[str...; symbols: _qwen2_5_omni_thinker_field_config，涉及 `_qwen2_5_omni_thinker_field_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-0 (5 lines); hunks: -88,6 +88,11 @@ def _qwen2_5_omni_thinker_field_config(hf_inputs: Mapping[str...; symbols: _qwen2_5_omni_thinker_field_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -88,6 +88,11 @@ def _qwen2_5_omni_thinker_field_config(hf_inputs: Mapping[str, torch.Tensor]):
+    # vllm use `second_per_grid_ts` to compute multimodal rotary embedding
+    video_second_per_grid = hf_inputs.get("video_second_per_grid", None)
+    if video_second_per_grid is not None:
+        hf_inputs["second_per_grid_ts"] = video_second_per_grid
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23512 - [Bugfix] Fix Qwen2.5-VL quantized model weights loading

- 链接: https://github.com/vllm-project/vllm/pull/23512
- 状态/时间: merged / 2025-08-25
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/23512 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `a71e4765cc0c`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+5/-1，可读 patch 20 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen2.5-VL quantized model weights loading」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen2.5-VL quantized model weights loading」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-1 (6 lines); hunks: -135,7 +135,7 @@ class Qwen2_5_VLVideoPixelInputs(TypedDict):; -852,6 +852,10 @@ class Qwen2_5_VLForConditionalGeneration(nn.Module, Support...; symbols: Qwen2_5_VLVideoPixelInputs, Qwen2_5_VLForConditionalGeneration，涉及 `Qwen2_5_VLVideoPixelInputs, Qwen2_5_VLForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-1 (6 lines); hunks: -135,7 +135,7 @@ class Qwen2_5_VLVideoPixelInputs(TypedDict):; -852,6 +852,10 @@ class Qwen2_5_VLForConditionalGeneration(nn.Module, Support...; symbols: Qwen2_5_VLVideoPixelInputs, Qwen2_5_VLForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -135,7 +135,7 @@ class Qwen2_5_VLVideoPixelInputs(TypedDict):
-    The video time interval (in seconds) for each grid along the temporal
+    The video time interval (in seconds) for each grid along the temporal
@@ -852,6 +852,10 @@ class Qwen2_5_VLForConditionalGeneration(nn.Module, SupportsMultiModal,
+    packed_modules_mapping = {
+        "gate_up_proj": ["gate_proj", "up_proj"],
+    }
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24231 - [LoRA]: Add lora support to qwen-2.5-omni

- 链接: https://github.com/vllm-project/vllm/pull/24231
- 状态/时间: merged / 2025-09-04
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/24231 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `c9f7081f9c84`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+14/-3，可读 patch 52 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[LoRA]: Add lora support to qwen-2.5-omni」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[LoRA]: Add lora support to qwen-2.5-omni」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +13/-2 (15 lines); hunks: -41,6 +41,7; -66,7 +67,8; symbols: _process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, _parse_and_validate_multimodal_inputs, get_language_model，涉及 `_process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, _parse_and_validate_multimodal_inputs`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +13/-2 (15 lines); hunks: -41,6 +41,7; -66,7 +67,8; symbols: _process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, _parse_and_validate_multimodal_inputs, get_language_model
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -41,6 +41,7 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -66,7 +67,8 @@
-from .interfaces import MultiModalEmbeddings, SupportsMultiModal, SupportsPP
+from .interfaces import (MultiModalEmbeddings, SupportsLoRA,
+                         SupportsMultiModal, SupportsPP)
@@ -705,7 +707,7 @@ def _process_video_input(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +13/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24420 - [Model] Enable BNB support for qwen2_5_omni_thinker

- 链接: https://github.com/vllm-project/vllm/pull/24420
- 状态/时间: merged / 2025-09-08
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/24420 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `6f4a82f8b5a1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+29/-2，可读 patch 63 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Enable BNB support for qwen2_5_omni_thinker」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[Model] Enable BNB support for qwen2_5_omni_thinker」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +29/-2 (31 lines); hunks: -41,6 +41,7; -66,7 +67,8; symbols: _process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, get_placeholder_str, load_weights，涉及 `_process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, get_placeholder_str`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +29/-2 (31 lines); hunks: -41,6 +41,7; -66,7 +67,8; symbols: _process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, get_placeholder_str, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -41,6 +41,7 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -66,7 +67,8 @@
-from .interfaces import MultiModalEmbeddings, SupportsMultiModal, SupportsPP
+from .interfaces import (MultiModalEmbeddings, SupportsLoRA,
+                         SupportsMultiModal, SupportsPP)
@@ -726,14 +728,30 @@ def _process_video_input(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +29/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24741 - [Models] Prevent CUDA sync in Qwen2.5-VL

- 链接: https://github.com/vllm-project/vllm/pull/24741
- 状态/时间: merged / 2025-09-12
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/24741 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `b0d1213ac395`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+4/-1，可读 patch 26 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Models] Prevent CUDA sync in Qwen2.5-VL」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Models] Prevent CUDA sync in Qwen2.5-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-1 (5 lines); hunks: -64,6 +64,7; -737,7 +738,7 @@ def compute_attn_mask_seqlen(; symbols: compute_attn_mask_seqlen, invert_permutation, forward，涉及 `compute_attn_mask_seqlen, invert_permutation, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-1 (5 lines); hunks: -64,6 +64,7; -737,7 +738,7 @@ def compute_attn_mask_seqlen(; symbols: compute_attn_mask_seqlen, invert_permutation, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -64,6 +64,7 @@
+from vllm.utils import is_pin_memory_available
@@ -737,7 +738,7 @@ def compute_attn_mask_seqlen(
-        inv = torch.empty_like(perm)
+        inv = torch.empty_like(perm, pin_memory=is_pin_memory_available())
@@ -808,6 +809,8 @@ def forward(
+        reverse_indices = reverse_indices.to(device=hidden_states.device,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24727 - [Model] Support Qwen3-VL Model Series

- 链接: https://github.com/vllm-project/vllm/pull/24727
- 状态/时间: merged / 2025-09-17
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/24727 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `0f7acdd73ca6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 13 个文件，+2084/-17，可读 patch 2262 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Support Qwen3-VL Model Series」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Model] Support Qwen3-VL Model Series」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` added +1478/-0 (1478 lines); hunks: -0,0 +1,1478; symbols: Qwen3_VisionPatchEmbed, __init__, forward, Qwen3_VisionMLP，涉及 `Qwen3_VisionPatchEmbed, __init__, forward`；`vllm/model_executor/models/qwen3_vl_moe.py` added +344/-0 (344 lines); hunks: -0,0 +1,344; symbols: Qwen3VLMoeProcessingInfo, get_hf_config, Qwen3MoeLLMModel, __init__，涉及 `Qwen3VLMoeProcessingInfo, get_hf_config, Qwen3MoeLLMModel`；`vllm/model_executor/models/qwen2_vl.py` modified +1/-1 (2 lines); hunks: -83,7 +83,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` added +1478/-0 (1478 lines); hunks: -0,0 +1,1478; symbols: Qwen3_VisionPatchEmbed, __init__, forward, Qwen3_VisionMLP
  - `vllm/model_executor/models/qwen3_vl_moe.py` added +344/-0 (344 lines); hunks: -0,0 +1,344; symbols: Qwen3VLMoeProcessingInfo, get_hf_config, Qwen3MoeLLMModel, __init__
  - `vllm/model_executor/models/qwen2_vl.py` modified +1/-1 (2 lines); hunks: -83,7 +83,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -0,0 +1,1478 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The vLLM team.
+# Copyright 2025 The Qwen Team.
+# Copyright 2025 The HuggingFace Inc. team.
+# All rights reserved.
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -0,0 +1,344 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The vLLM team.
+# Copyright 2025 The Qwen Team.
+# Copyright 2025 The HuggingFace Inc. team.
+# All rights reserved.
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -83,7 +83,7 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` added +1478/-0; `vllm/model_executor/models/qwen3_vl_moe.py` added +344/-0; `vllm/model_executor/models/qwen2_vl.py` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_common.py`, `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #24955 - [MM Encoder] Apply DP ViT for Qwen3-VL model series

- 链接: https://github.com/vllm-project/vllm/pull/24955
- 状态/时间: merged / 2025-09-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/24955 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `3127274d022b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+77/-19，可读 patch 256 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM Encoder] Apply DP ViT for Qwen3-VL model series」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；技术摘要: 覆盖「[MM Encoder] Apply DP ViT for Qwen3-VL model series」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +75/-19 (94 lines); hunks: -126,20 +126,23 @@ def __init__(self,; -158,23 +161,27 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-0 (2 lines); hunks: -315,12 +315,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +75/-19 (94 lines); hunks: -126,20 +126,23 @@ def __init__(self,; -158,23 +161,27 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-0 (2 lines); hunks: -315,12 +315,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -126,20 +126,23 @@ def __init__(self,
-                 prefix: str = ""):
+                 prefix: str = "",
+                 use_data_parallel: bool = False):
-                                               prefix=f"{prefix}.linear_fc1")
+                                               prefix=f"{prefix}.linear_fc1",
+                                               disable_tp=use_data_parallel)
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -315,12 +315,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
+            use_data_parallel=self.use_data_parallel,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +75/-19; `vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25300 - [Bugfix] Fix Qwen3-VL-MoE weight loading for EP

- 链接: https://github.com/vllm-project/vllm/pull/25300
- 状态/时间: merged / 2025-09-20
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25300 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `be874c020196`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+7/-5，可读 patch 33 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen3-VL-MoE weight loading for EP」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl_moe.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen3-VL-MoE weight loading for EP」；主要实现面是 `vllm/model_executor/models/qwen3_vl_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl_moe.py` modified +7/-5 (12 lines); hunks: -122,9 +122,10 @@ def forward(; -133,9 +134,10 @@ def load_fused_expert_weights(self, name: str, params_dict:...; symbols: forward, load_fused_expert_weights, load_weights, __init__，涉及 `forward, load_fused_expert_weights, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +7/-5 (12 lines); hunks: -122,9 +122,10 @@ def forward(; -133,9 +134,10 @@ def load_fused_expert_weights(self, name: str, params_dict:...; symbols: forward, load_fused_expert_weights, load_weights, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -122,9 +122,10 @@ def forward(
-                                  num_experts: int):
+                                  num_experts: int) -> bool:
+        loaded_local_expert = False
@@ -133,9 +134,10 @@ def load_fused_expert_weights(self, name: str, params_dict: dict,
-            if not success:
-                return False
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl_moe.py` modified +7/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25337 - [MM][Perf] Minor Optimization on Qwen3-VL `fast_pos_embed_interpolate`

- 链接: https://github.com/vllm-project/vllm/pull/25337
- 状态/时间: merged / 2025-09-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25337 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `30d08911f7cf`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+60/-75，可读 patch 177 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM][Perf] Minor Optimization on Qwen3-VL `fast_pos_embed_interpolate`」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[MM][Perf] Minor Optimization on Qwen3-VL `fast_pos_embed_interpolate`」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +60/-75 (135 lines); hunks: -270,6 +270,7 @@ def __init__(; -377,82 +378,68 @@ def rot_pos_emb(self, grid_thw):; symbols: __init__, rot_pos_emb, fast_pos_embed_interpolate, compute_attn_mask_seqlen，涉及 `__init__, rot_pos_emb, fast_pos_embed_interpolate`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +60/-75 (135 lines); hunks: -270,6 +270,7 @@ def __init__(; -377,82 +378,68 @@ def rot_pos_emb(self, grid_thw):; symbols: __init__, rot_pos_emb, fast_pos_embed_interpolate, compute_attn_mask_seqlen
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -270,6 +270,7 @@ def __init__(
+        self.num_grid_per_side = int(self.num_position_embeddings**0.5)
@@ -377,82 +378,68 @@ def rot_pos_emb(self, grid_thw):
-    def fast_pos_embed_interpolate(self, grid_thw):
-        num_grid_per_side = int(self.num_position_embeddings**0.5)
+    def fast_pos_embed_interpolate(self,
+                                   grid_thw: list[list[int]]) -> torch.Tensor:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +60/-75
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25347 - [Perf] Further optimization for Qwen3-VL `fast_pos_embed_interpolate`

- 链接: https://github.com/vllm-project/vllm/pull/25347
- 状态/时间: merged / 2025-09-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25347 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `af7dfb0d1a95`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+32/-18，可读 patch 58 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Perf] Further optimization for Qwen3-VL `fast_pos_embed_interpolate`」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Perf] Further optimization for Qwen3-VL `fast_pos_embed_interpolate`」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +32/-18 (50 lines); hunks: -406,25 +406,39 @@ def fast_pos_embed_interpolate(self,; symbols: fast_pos_embed_interpolate，涉及 `fast_pos_embed_interpolate`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +32/-18 (50 lines); hunks: -406,25 +406,39 @@ def fast_pos_embed_interpolate(self,; symbols: fast_pos_embed_interpolate
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -406,25 +406,39 @@ def fast_pos_embed_interpolate(self,
-            w00 = ((1 - dh)[:, None] * (1 - dw)[None, :]).reshape(-1)
-            w01 = ((1 - dh)[:, None] * dw[None, :]).reshape(-1)
-            w10 = (dh[:, None] * (1 - dw)[None, :]).reshape(-1)
-            w11 = (dh[:, None] * dw[None, :]).reshape(-1)
-            idx00 = (h_floor[:, None] * num_grid_per_side +
-                     w_floor[None, :]).reshape(-1)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +32/-18
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25445 - [Model] Enable DP for ViT in Qwen2-VL

- 链接: https://github.com/vllm-project/vllm/pull/25445
- 状态/时间: merged / 2025-09-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25445 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `c98be0a23276`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+59/-19，可读 patch 252 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Enable DP for ViT in Qwen2-VL」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Model] Enable DP for ViT in Qwen2-VL」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +59/-19 (78 lines); hunks: -66,6 +66,7; -217,17 +218,20 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +59/-19 (78 lines); hunks: -66,6 +66,7; -217,17 +218,20 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -66,6 +66,7 @@
+from vllm.multimodal.utils import run_dp_sharded_mrope_vision_model
@@ -217,17 +218,20 @@ def __init__(
+        use_data_parallel: bool = False,
-                                        prefix=f"{prefix}.fc1")
+                                        prefix=f"{prefix}.fc1",
+                                        disable_tp=use_data_parallel)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +59/-19
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25646 - [Misc] Fix Qwen3-VL `video_grid_thw` typing

- 链接: https://github.com/vllm-project/vllm/pull/25646
- 状态/时间: merged / 2025-09-25
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25646 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `7be9ffcd9f5c`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Fix Qwen3-VL `video_grid_thw` typing」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Misc] Fix Qwen3-VL `video_grid_thw` typing」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +1/-1 (2 lines); hunks: -1249,7 +1249,7 @@ def _process_video_input(; symbols: _process_video_input，涉及 `_process_video_input`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +1/-1 (2 lines); hunks: -1249,7 +1249,7 @@ def _process_video_input(; symbols: _process_video_input
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1249,7 +1249,7 @@ def _process_video_input(
-                                           grid_thw=grid_thw)
+                                           grid_thw=grid_thw_list)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25648 - [Bugfix] Fix Qwen3-VL max_num_video_tokens calculation for video profiling

- 链接: https://github.com/vllm-project/vllm/pull/25648
- 状态/时间: merged / 2025-09-25
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25648 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `17b4c6685ce6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+13/-1，可读 patch 28 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen3-VL max_num_video_tokens calculation for video profiling」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen3-VL max_num_video_tokens calculation for video profiling」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +12/-0 (12 lines); hunks: -715,6 +715,18 @@ def _get_dummy_videos(; symbols: _get_dummy_videos, get_dummy_processor_inputs, Qwen3VLMultiModalProcessor，涉及 `_get_dummy_videos, get_dummy_processor_inputs, Qwen3VLMultiModalProcessor`；`vllm/model_executor/models/qwen2_vl.py` modified +1/-1 (2 lines); hunks: -82,7 +82,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +12/-0 (12 lines); hunks: -715,6 +715,18 @@ def _get_dummy_videos(; symbols: _get_dummy_videos, get_dummy_processor_inputs, Qwen3VLMultiModalProcessor
  - `vllm/model_executor/models/qwen2_vl.py` modified +1/-1 (2 lines); hunks: -82,7 +82,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -715,6 +715,18 @@ def _get_dummy_videos(
+    def get_dummy_processor_inputs(self, seq_len, mm_counts):
+        processor_inputs = super().get_dummy_processor_inputs(
+            seq_len, mm_counts)
+        # HACK(Isotr0py): We set do_resize to False here to reuse Qwen2-VL's
+        # profiling logic, which will be problematic for configurable mm
+        # profiling.
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -82,7 +82,7 @@
-_MAX_FRAMES_PER_VIDEO = 600
+_MAX_FRAMES_PER_VIDEO = 32
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +12/-0; `vllm/model_executor/models/qwen2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25788 - [Bugfix] Allow Only SDPA Backend for ViT on B200 for Qwen3-VL

- 链接: https://github.com/vllm-project/vllm/pull/25788
- 状态/时间: merged / 2025-09-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25788 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `c242c98031b8`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+75/-51，可读 patch 208 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Allow Only SDPA Backend for ViT on B200 for Qwen3-VL」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] Allow Only SDPA Backend for ViT on B200 for Qwen3-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +37/-36 (73 lines); hunks: -274,6 +274,8 @@ def __init__(; -300,25 +302,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/qwen3_vl.py` modified +38/-15 (53 lines); hunks: -63,7 +63,7; -158,6 +158,8 @@ def __init__(; symbols: __init__, dtype，涉及 `__init__, dtype`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +37/-36 (73 lines); hunks: -274,6 +274,8 @@ def __init__(; -300,25 +302,8 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/qwen3_vl.py` modified +38/-15 (53 lines); hunks: -63,7 +63,7; -158,6 +158,8 @@ def __init__(; symbols: __init__, dtype
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -274,6 +274,8 @@ def __init__(
+        attn_backend: _Backend = _Backend.TORCH_SDPA,
+        use_upstream_fa: bool = False,
@@ -300,25 +302,8 @@ def __init__(
-        # Detect attention implementation.
-        self.attn_backend = get_vit_attn_backend(
-            head_size=self.hidden_size_per_attention_head,
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -63,7 +63,7 @@
-from vllm.platforms import _Backend
+from vllm.platforms import _Backend, current_platform
@@ -158,6 +158,8 @@ def __init__(
+        attn_backend: _Backend = _Backend.TORCH_SDPA,
+        use_upstream_fa: bool = False,
@@ -170,7 +172,9 @@ def __init__(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +37/-36; `vllm/model_executor/models/qwen3_vl.py` modified +38/-15
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25557 - [VLM] Update Qwen3-VL max_num_video_tokens calculation for configurable video profiling

- 链接: https://github.com/vllm-project/vllm/pull/25557
- 状态/时间: merged / 2025-09-28
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25557 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `0efd540dbc54`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+74/-9，可读 patch 187 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[VLM] Update Qwen3-VL max_num_video_tokens calculation for configurable video profiling」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[VLM] Update Qwen3-VL max_num_video_tokens calculation for configurable video profiling」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +65/-5 (70 lines); hunks: -33,11 +33,14; -85,6 +88,9; symbols: Qwen3_VisionPatchEmbed, _get_vision_info, _get_max_video_frames, get_num_frames_with_most_features，涉及 `Qwen3_VisionPatchEmbed, _get_vision_info, _get_max_video_frames`；`vllm/model_executor/models/qwen2_vl.py` modified +9/-4 (13 lines); hunks: -79,7 +79,7; -932,6 +932,7 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, get_max_image_tokens, _get_max_video_frames，涉及 `get_num_image_tokens, get_image_size_with_most_features, get_max_image_tokens`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +65/-5 (70 lines); hunks: -33,11 +33,14; -85,6 +88,9; symbols: Qwen3_VisionPatchEmbed, _get_vision_info, _get_max_video_frames, get_num_frames_with_most_features
  - `vllm/model_executor/models/qwen2_vl.py` modified +9/-4 (13 lines); hunks: -79,7 +79,7; -932,6 +932,7 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, get_max_image_tokens, _get_max_video_frames
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -33,11 +33,14 @@
-from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
+from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
+    smart_resize as image_smart_resize)
+from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
+    smart_resize as video_smart_resize)
@@ -85,6 +88,9 @@
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -79,7 +79,7 @@
-_MAX_FRAMES_PER_VIDEO = 32
+_MAX_FRAMES_PER_VIDEO = 14
@@ -932,6 +932,7 @@ def get_num_image_tokens(
+            num_frames=1,
@@ -956,6 +957,7 @@ def get_image_size_with_most_features(self) -> ImageSize:
+            num_frames=1,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +65/-5; `vllm/model_executor/models/qwen2_vl.py` modified +9/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26000 - [MM] Add text-only mode for Qwen3-VL

- 链接: https://github.com/vllm-project/vllm/pull/26000
- 状态/时间: merged / 2025-10-01
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/26000 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `66bca9b8bd0a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+45/-26，可读 patch 105 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM] Add text-only mode for Qwen3-VL」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；技术摘要: 覆盖「[MM] Add text-only mode for Qwen3-VL」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +25/-14 (39 lines); hunks: -1125,14 +1125,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; -1148,11 +1151,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__, compute_logits, load_weights, get_mm_mapping，涉及 `__init__, compute_logits, load_weights`；`vllm/model_executor/models/qwen3_vl_moe.py` modified +20/-12 (32 lines); hunks: -319,13 +319,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -341,10 +345,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +25/-14 (39 lines); hunks: -1125,14 +1125,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; -1148,11 +1151,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__, compute_logits, load_weights, get_mm_mapping
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +20/-12 (32 lines); hunks: -319,13 +319,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -341,10 +345,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1125,14 +1125,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
-        self.visual = Qwen3_VisionTransformer(
-            config.vision_config,
-            norm_eps=getattr(config, "rms_norm_eps", 1e-6),
-            quant_config=quant_config,
-            prefix=maybe_prefix(prefix, "visual"),
-            use_data_parallel=self.use_data_parallel,
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -319,13 +319,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.visual = Qwen3_VisionTransformer(
-            config.vision_config,
-            norm_eps=getattr(config, "rms_norm_eps", 1e-6),
-            quant_config=quant_config,
-            prefix=maybe_prefix(prefix, "visual"),
-            use_data_parallel=self.use_data_parallel,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +25/-14; `vllm/model_executor/models/qwen3_vl_moe.py` modified +20/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26004 - [BugFix][MM] Fix Nonetype error when video is cache in qwen2.5-omni-thinker

- 链接: https://github.com/vllm-project/vllm/pull/26004
- 状态/时间: merged / 2025-10-01
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/26004 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `84d57342b66e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+9/-3，可读 patch 19 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BugFix][MM] Fix Nonetype error when video is cache in qwen2.5-omni-thinker」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[BugFix][MM] Fix Nonetype error when video is cache in qwen2.5-omni-thinker」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +9/-3 (12 lines); hunks: -324,9 +324,15 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates，涉及 `_maybe_apply_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +9/-3 (12 lines); hunks: -324,9 +324,15 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -324,9 +324,15 @@ def _maybe_apply_prompt_updates(
-        use_audio_in_video = (all(
-            item["use_audio_in_video"].data
-            for item in mm_kwargs["video"]) if "video" in mm_kwargs else False)
+        use_audio_in_video = False
+        if "video" in mm_kwargs:
+            video_items = [
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +9/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24642 - [Qwen][ROCm] Flash Attention Rotary Embeddings

- 链接: https://github.com/vllm-project/vllm/pull/24642
- 状态/时间: merged / 2025-10-02
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/24642 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `5e4a8223c644`, `dd96465fd744`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+28/-5，可读 patch 80 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Qwen][ROCm] Flash Attention Rotary Embeddings」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Qwen][ROCm] Flash Attention Rotary Embeddings」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +5/-5 (10 lines); hunks: -50,6 +50,8; -63,7 +65,7; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision，涉及 `apply_rotary_emb_torch, apply_rotary_pos_emb_vision`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +5/-5 (10 lines); hunks: -50,6 +50,8; -63,7 +65,7; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -50,6 +50,8 @@
+from vllm.model_executor.layers.rotary_embedding.common import (
+    dispatch_rotary_emb_function)
@@ -63,7 +65,7 @@
-from vllm.platforms import _Backend, current_platform
+from vllm.platforms import _Backend
@@ -272,13 +274,11 @@ def apply_rotary_emb_torch(x: torch.Tensor,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +5/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/rotary_embedding/common.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26104 - [ROCm] [VL] [Bugfix] Fix vit flash attn dispatcher logic for ROCm

- 链接: https://github.com/vllm-project/vllm/pull/26104
- 状态/时间: merged / 2025-10-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/26104 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 9 个文件，+154/-141，可读 patch 553 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[ROCm] [VL] [Bugfix] Fix vit flash attn dispatcher logic for ROCm」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/ernie45_vl.py`, `vllm/model_executor/models/dots_ocr.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[ROCm] [VL] [Bugfix] Fix vit flash attn dispatcher logic for ROCm」；主要实现面是 `vllm/model_executor/models/ernie45_vl.py`, `vllm/model_executor/models/dots_ocr.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/ernie45_vl.py` modified +23/-26 (49 lines); hunks: -35,7 +35,8; -176,14 +177,18 @@ def __init__(; symbols: __init__, forward, compute_attn_mask_seqlen，涉及 `__init__, forward, compute_attn_mask_seqlen`；`vllm/model_executor/models/dots_ocr.py` modified +19/-22 (41 lines); hunks: -10,7 +10,8; -267,10 +268,12 @@ def __init__(self,; symbols: __init__, forward, compute_attn_mask_seqlen，涉及 `__init__, forward, compute_attn_mask_seqlen`；`vllm/model_executor/models/qwen2_vl.py` modified +18/-22 (40 lines); hunks: -42,7 +42,8; -319,18 +320,20 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`vllm/model_executor/models/qwen2_5_vl.py` modified +17/-17 (34 lines); hunks: -39,7 +39,8; -302,6 +303,11 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/ernie45_vl.py` modified +23/-26 (49 lines); hunks: -35,7 +35,8; -176,14 +177,18 @@ def __init__(; symbols: __init__, forward, compute_attn_mask_seqlen
  - `vllm/model_executor/models/dots_ocr.py` modified +19/-22 (41 lines); hunks: -10,7 +10,8; -267,10 +268,12 @@ def __init__(self,; symbols: __init__, forward, compute_attn_mask_seqlen
  - `vllm/model_executor/models/qwen2_vl.py` modified +18/-22 (40 lines); hunks: -42,7 +42,8; -319,18 +320,20 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +17/-17 (34 lines); hunks: -39,7 +39,8; -302,6 +303,11 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/glm4_1v.py` modified +17/-14 (31 lines); hunks: -47,7 +47,8; -263,19 +264,26 @@ def __init__(; symbols: __init__, split_qkv, forward, compute_attn_mask_seqlen
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/ernie45_vl.py
@@ -35,7 +35,8 @@
-from vllm.attention.layer import check_upstream_fa_availability
+from vllm.attention.layer import (check_upstream_fa_availability,
+                                  maybe_get_vit_flash_attn_backend)
@@ -176,14 +177,18 @@ def __init__(
-        if self.attn_backend != _Backend.FLASH_ATTN and \
-            check_upstream_fa_availability(torch.get_default_dtype()):
diff -- vllm/model_executor/models/dots_ocr.py
@@ -10,7 +10,8 @@
-from vllm.attention.layer import check_upstream_fa_availability
+from vllm.attention.layer import (check_upstream_fa_availability,
+                                  maybe_get_vit_flash_attn_backend)
@@ -267,10 +268,12 @@ def __init__(self,
-        if self.attn_backend != _Backend.FLASH_ATTN and \
-                check_upstream_fa_availability(torch.get_default_dtype()):
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -42,7 +42,8 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/ernie45_vl.py` modified +23/-26; `vllm/model_executor/models/dots_ocr.py` modified +19/-22; `vllm/model_executor/models/qwen2_vl.py` modified +18/-22; `vllm/model_executor/models/qwen2_5_vl.py` modified +17/-17; `vllm/model_executor/models/glm4_1v.py` modified +17/-14; `vllm/model_executor/models/siglip2navit.py` modified +8/-14
- 验证与风险: runtime 路径改动集中在 `vllm/attention/layer.py`, `vllm/model_executor/models/dots_ocr.py`, `vllm/model_executor/models/ernie45_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26123 - [BugFix][QWEN-VL]fix wrong apply_rotary_emb_torch selection introduced by #24642

- 链接: https://github.com/vllm-project/vllm/pull/26123
- 状态/时间: merged / 2025-10-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/26123 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `dd96465fd744`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+10/-4，可读 patch 42 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BugFix][QWEN-VL]fix wrong apply_rotary_emb_torch selection introduced by #24642」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[BugFix][QWEN-VL]fix wrong apply_rotary_emb_torch selection introduced by #24642」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +2/-1 (3 lines); hunks: -276,7 +276,8 @@ def apply_rotary_emb_torch(x: torch.Tensor,; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision，涉及 `apply_rotary_emb_torch, apply_rotary_pos_emb_vision`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +2/-1 (3 lines); hunks: -276,7 +276,8 @@ def apply_rotary_emb_torch(x: torch.Tensor,; symbols: apply_rotary_emb_torch, apply_rotary_pos_emb_vision
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -276,7 +276,8 @@ def apply_rotary_emb_torch(x: torch.Tensor,
-    rotary_emb_function = dispatch_rotary_emb_function()
+    rotary_emb_function = dispatch_rotary_emb_function(
+        default=apply_rotary_emb_torch)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/rotary_embedding/common.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25550 - Add Qwen3-Omni moe thinker

- 链接: https://github.com/vllm-project/vllm/pull/25550
- 状态/时间: merged / 2025-10-10
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/25550 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `19a9b169bf1b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+1795/-36，可读 patch 1940 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add Qwen3-Omni moe thinker」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「Add Qwen3-Omni moe thinker」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` added +1409/-0 (1409 lines); hunks: -0,0 +1,1409; symbols: Qwen3_VisionPatchEmbed, __init__, forward, Qwen3_VisionMLP，涉及 `Qwen3_VisionPatchEmbed, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` added +1409/-0 (1409 lines); hunks: -0,0 +1,1409; symbols: Qwen3_VisionPatchEmbed, __init__, forward, Qwen3_VisionMLP
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -0,0 +1,1409 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The Qwen team.
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` added +1409/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_common.py`, `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #26608 - [MM] Move Qwen3Omni MRoPE impl to model file

- 链接: https://github.com/vllm-project/vllm/pull/26608
- 状态/时间: merged / 2025-10-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/26608 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `ddaff2938e0b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+368/-387，可读 patch 859 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM] Move Qwen3Omni MRoPE impl to model file」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[MM] Move Qwen3Omni MRoPE impl to model file」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +329/-26 (355 lines); hunks: -72,7 +72,12; -96,7 +101,7; symbols: _get_feat_extract_output_lengths, Qwen3_VisionPatchEmbed, __init__, get_supported_mm_limits，涉及 `_get_feat_extract_output_lengths, Qwen3_VisionPatchEmbed, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +329/-26 (355 lines); hunks: -72,7 +72,12; -96,7 +101,7; symbols: _get_feat_extract_output_lengths, Qwen3_VisionPatchEmbed, __init__, get_supported_mm_limits
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -72,7 +72,12 @@
-from .interfaces import MultiModalEmbeddings, SupportsMultiModal, SupportsPP
+from .interfaces import (
+    MultiModalEmbeddings,
+    SupportsMRoPE,
+    SupportsMultiModal,
+    SupportsPP,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +329/-26
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/rotary_embedding/mrope.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/vision.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26815 - [Bugfix] Fix qwen3-omni audio truncation issue

- 链接: https://github.com/vllm-project/vllm/pull/26815
- 状态/时间: merged / 2025-10-15
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/26815 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `8c851f6d044b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+16/-2，可读 patch 58 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix qwen3-omni audio truncation issue」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix] Fix qwen3-omni audio truncation issue」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +16/-2 (18 lines); hunks: -30,7 +30,9; -711,11 +713,12 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> n...; symbols: pad_to_hop_length，涉及 `pad_to_hop_length`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +16/-2 (18 lines); hunks: -30,7 +30,9; -711,11 +713,12 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> n...; symbols: pad_to_hop_length
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -30,7 +30,9 @@
+from packaging.version import Version
+from transformers import __version__ as TRANSFORMERS_VERSION
@@ -711,11 +713,12 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np.ndarray:
+        feature_extractor = self.info.get_feature_extractor()
+        hop_length = feature_extractor.hop_length
-            hop_length = self.info.get_feature_extractor().hop_length
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +16/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27104 - [bugfix] Qwen3-VL fix video incorrect timestamp calculations while do_sample_frames=True

- 链接: https://github.com/vllm-project/vllm/pull/27104
- 状态/时间: merged / 2025-10-17
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/27104 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `4c91a28e301d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 12 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[bugfix] Qwen3-VL fix video incorrect timestamp calculations while do_sample_frames=True」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[bugfix] Qwen3-VL fix video incorrect timestamp calculations while do_sample_frames=True」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +2/-2 (4 lines); hunks: -735,9 +735,9 @@ def _get_video_second_idx(; symbols: _get_video_second_idx，涉及 `_get_video_second_idx`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +2/-2 (4 lines); hunks: -735,9 +735,9 @@ def _get_video_second_idx(; symbols: _get_video_second_idx
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -735,9 +735,9 @@ def _get_video_second_idx(
-            video_fps = sampled_fps if sampled_fps else video_processor.fps
+            sampled_fps = sampled_fps if sampled_fps else video_processor.fps
-            num_frames = int(total_num_frames / metadata["fps"] * video_fps)
+            num_frames = int(total_num_frames / metadata["fps"] * sampled_fps)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27190 - [BUGFIX][ROCM] ViT FlashAttention on ROCm (no GFX9) and contiguous on qwen3vl ROCm TORCH_SDPA

- 链接: https://github.com/vllm-project/vllm/pull/27190
- 状态/时间: merged / 2025-10-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/27190 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+46/-12，可读 patch 106 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BUGFIX][ROCM] ViT FlashAttention on ROCm (no GFX9) and contiguous on qwen3vl ROCm TORCH_SDPA」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/attention/layer.py`；技术摘要: 覆盖「[BUGFIX][ROCM] ViT FlashAttention on ROCm (no GFX9) and contiguous on qwen3vl ROCm TORCH_SDPA」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/attention/layer.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-0 (6 lines); hunks: -429,6 +429,12 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/model_executor/models/qwen2_vl.py` modified +6/-0 (6 lines); hunks: -462,6 +462,12 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/attention/layer.py` modified +29/-11 (40 lines); hunks: -47,6 +47,12; -96,18 +102,29 @@ def maybe_get_vit_flash_attn_backend(; symbols: maybe_get_vit_flash_attn_backend, forward，涉及 `maybe_get_vit_flash_attn_backend, forward`；`vllm/platforms/rocm.py` modified +5/-1 (6 lines); hunks: -205,12 +205,16 @@ class RocmPlatform(Platform):; symbols: RocmPlatform, get_vit_attn_backend，涉及 `RocmPlatform, get_vit_attn_backend`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-0 (6 lines); hunks: -429,6 +429,12 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/qwen2_vl.py` modified +6/-0 (6 lines); hunks: -462,6 +462,12 @@ def forward(; symbols: forward
  - `vllm/attention/layer.py` modified +29/-11 (40 lines); hunks: -47,6 +47,12; -96,18 +102,29 @@ def maybe_get_vit_flash_attn_backend(; symbols: maybe_get_vit_flash_attn_backend, forward
  - `vllm/platforms/rocm.py` modified +5/-1 (6 lines); hunks: -205,12 +205,16 @@ class RocmPlatform(Platform):; symbols: RocmPlatform, get_vit_attn_backend
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -429,6 +429,12 @@ def forward(
+            from vllm.platforms import current_platform
+            if current_platform.is_rocm():
+                q = q.contiguous()
+                k = k.contiguous()
+                v = v.contiguous()
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -462,6 +462,12 @@ def forward(
+            from vllm.platforms import current_platform
+            if current_platform.is_rocm():
+                q = q.contiguous()
+                k = k.contiguous()
+                v = v.contiguous()
diff -- vllm/attention/layer.py
@@ -47,6 +47,12 @@
+if current_platform.is_rocm():
+    from vllm.platforms.rocm import on_gfx9
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +6/-0; `vllm/model_executor/models/qwen2_vl.py` modified +6/-0; `vllm/attention/layer.py` modified +29/-11; `vllm/platforms/rocm.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `vllm/attention/layer.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27705 - [Model] Fix Qwen3VL and Qwen3Omni after torch.compile changes

- 链接: https://github.com/vllm-project/vllm/pull/27705
- 状态/时间: merged / 2025-10-29
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/27705 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `0d8161b07504`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+17/-16，可读 patch 82 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Fix Qwen3VL and Qwen3Omni after torch.compile changes」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[Model] Fix Qwen3VL and Qwen3Omni after torch.compile changes」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-6 (14 lines); hunks: -223,8 +223,8 @@ def forward(; -488,12 +488,13 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[i...; symbols: forward, fast_pos_embed_interpolate, compute_attn_mask_seqlen, get_placeholder_str，涉及 `forward, fast_pos_embed_interpolate, compute_attn_mask_seqlen`；`vllm/model_executor/models/qwen3_vl.py` modified +7/-6 (13 lines); hunks: -231,8 +231,8 @@ def forward(; -512,15 +512,16 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[i...; symbols: forward, fast_pos_embed_interpolate, compute_attn_mask_seqlen，涉及 `forward, fast_pos_embed_interpolate, compute_attn_mask_seqlen`；`vllm/model_executor/models/qwen2_5_vl.py` modified +2/-4 (6 lines); hunks: -836,10 +836,8 @@ def compute_attn_mask_seqlen(; symbols: compute_attn_mask_seqlen，涉及 `compute_attn_mask_seqlen`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-6 (14 lines); hunks: -223,8 +223,8 @@ def forward(; -488,12 +488,13 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[i...; symbols: forward, fast_pos_embed_interpolate, compute_attn_mask_seqlen, get_placeholder_str
  - `vllm/model_executor/models/qwen3_vl.py` modified +7/-6 (13 lines); hunks: -231,8 +231,8 @@ def forward(; -512,15 +512,16 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[i...; symbols: forward, fast_pos_embed_interpolate, compute_attn_mask_seqlen
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-4 (6 lines); hunks: -836,10 +836,8 @@ def compute_attn_mask_seqlen(; symbols: compute_attn_mask_seqlen
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -223,8 +223,8 @@ def forward(
-        max_seqlen: int | None = None,  # Only used for Flash Attention
-        seqlens: list[int] | None = None,  # Only used for xFormers
+        max_seqlen: torch.Tensor,  # Only used for Flash Attention
+        seqlens: torch.Tensor,  # Only used for xFormers
@@ -488,12 +488,13 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> torch.Tensor:
-    ) -> tuple[int | None, list[int] | None]:
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -231,8 +231,8 @@ def forward(
-        max_seqlen: int | None = None,  # Only used for Flash Attention
-        seqlens: list[int] | None = None,  # Only used for xFormers
+        max_seqlen: torch.Tensor,  # Only used for Flash Attention
+        seqlens: torch.Tensor,  # Only used for xFormers
@@ -512,15 +512,16 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> torch.Tensor:
-    ) -> tuple[int | None, list[int] | None]:
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -836,10 +836,8 @@ def compute_attn_mask_seqlen(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-6; `vllm/model_executor/models/qwen3_vl.py` modified +7/-6; `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27790 - [BugFix][VL] Fix FA selection on Qwen2.5-VL

- 链接: https://github.com/vllm-project/vllm/pull/27790
- 状态/时间: merged / 2025-10-30
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/27790 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `e806178d2a9b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+20/-12，可读 patch 90 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BugFix][VL] Fix FA selection on Qwen2.5-VL」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[BugFix][VL] Fix FA selection on Qwen2.5-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +19/-11 (30 lines); hunks: -43,10 +43,7; -318,6 +315,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +19/-11 (30 lines); hunks: -43,10 +43,7; -318,6 +315,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -43,10 +43,7 @@
-from vllm.attention.layer import (
-    check_upstream_fa_availability,
-    maybe_get_vit_flash_attn_backend,
-)
+from vllm.attention.layer import maybe_get_vit_flash_attn_backend
@@ -318,6 +315,7 @@ def __init__(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +19/-11
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27920 - [Bugfix] Fix Qwen Omni audio inference

- 链接: https://github.com/vllm-project/vllm/pull/27920
- 状态/时间: merged / 2025-11-02
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/27920 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `853a8eb53b89`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+2/-10，可读 patch 40 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen Omni audio inference」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen Omni audio inference」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +2/-7 (9 lines); hunks: -130,6 +130,8 @@ class Qwen2_5OmniAudioFeatureInputs(TensorSchema):; -732,13 +734,6 @@ def _process_audio_input(; symbols: Qwen2_5OmniAudioFeatureInputs, _process_audio_input，涉及 `Qwen2_5OmniAudioFeatureInputs, _process_audio_input`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-3 (3 lines); hunks: -99,7 +99,6; -1065,8 +1064,6 @@ def _process_audio_input(; symbols: _process_audio_input，涉及 `_process_audio_input`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +2/-7 (9 lines); hunks: -130,6 +130,8 @@ class Qwen2_5OmniAudioFeatureInputs(TensorSchema):; -732,13 +734,6 @@ def _process_audio_input(; symbols: Qwen2_5OmniAudioFeatureInputs, _process_audio_input
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-3 (3 lines); hunks: -99,7 +99,6; -1065,8 +1064,6 @@ def _process_audio_input(; symbols: _process_audio_input
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -130,6 +130,8 @@ class Qwen2_5OmniAudioFeatureInputs(TensorSchema):
+    audio_feature_lengths: Annotated[torch.Tensor, TensorShape("na")]
@@ -732,13 +734,6 @@ def _process_audio_input(
-        if audio_feature_lengths.shape[0] == 1:
-            audio_feature_lengths = audio_feature_lengths.squeeze(0)
-        elif audio_feature_lengths.shape[1] == 1:
-            audio_feature_lengths = audio_feature_lengths.squeeze(1)
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -99,7 +99,6 @@
-    flatten_bn,
@@ -1065,8 +1064,6 @@ def _process_audio_input(
-        audio_feature_lengths = flatten_bn(audio_feature_lengths, concat=True)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +2/-7; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28271 - [Refactor] Remove redundant TP gather/split in split_qkv in QwenVL

- 链接: https://github.com/vllm-project/vllm/pull/28271
- 状态/时间: merged / 2025-11-12
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/28271 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `48b8456ff992`, `bc5bd45c7d1a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+1/-42，可读 patch 79 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Refactor] Remove redundant TP gather/split in split_qkv in QwenVL」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Refactor] Remove redundant TP gather/split in split_qkv in QwenVL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +0/-30 (30 lines); hunks: -291,25 +291,6 @@ def forward(self, x: torch.Tensor):; -383,21 +364,10 @@ def __init__(; symbols: forward, all_gather_interleave, Qwen2_5_VisionAttention, __init__，涉及 `forward, all_gather_interleave, Qwen2_5_VisionAttention`；`vllm/model_executor/models/qwen2_vl.py` modified +1/-12 (13 lines); hunks: -50,7 +50,7; -396,21 +396,10 @@ def __init__(; symbols: __init__, split_qkv，涉及 `__init__, split_qkv`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +0/-30 (30 lines); hunks: -291,25 +291,6 @@ def forward(self, x: torch.Tensor):; -383,21 +364,10 @@ def __init__(; symbols: forward, all_gather_interleave, Qwen2_5_VisionAttention, __init__
  - `vllm/model_executor/models/qwen2_vl.py` modified +1/-12 (13 lines); hunks: -50,7 +50,7; -396,21 +396,10 @@ def __init__(; symbols: __init__, split_qkv
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -291,25 +291,6 @@ def forward(self, x: torch.Tensor):
-def all_gather_interleave(local_tensor, hidden_size: int, tp_size: int):
-    """All-gather the input tensor interleavely across model parallel group."""
-    import torch.distributed as dist
-    gathered_tensors = [torch.zeros_like(local_tensor) for _ in range(tp_size)]
-    dist.all_gather(
-        gathered_tensors, local_tensor, group=parallel_state.get_tp_group().device_group
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -50,7 +50,7 @@
-from vllm.distributed import parallel_state, tensor_model_parallel_all_gather
+from vllm.distributed import parallel_state
@@ -396,21 +396,10 @@ def __init__(
-        if self.tp_size > 1:
-            qkv = tensor_model_parallel_all_gather(qkv)
-        # 3 * [s, b, head * head_dim]
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +0/-30; `vllm/model_executor/models/qwen2_vl.py` modified +1/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28663 - [Bugfix] resolve Qwen3-VL GPTQModel quantized model loading failure

- 链接: https://github.com/vllm-project/vllm/pull/28663
- 状态/时间: merged / 2025-11-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/28663 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `cec275efcef6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+6/-3，可读 patch 24 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] resolve Qwen3-VL GPTQModel quantized model loading failure」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] resolve Qwen3-VL GPTQModel quantized model loading failure」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +3/-1 (4 lines); hunks: -1138,7 +1138,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +3/-1 (4 lines); hunks: -1138,7 +1138,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1138,7 +1138,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.model = Qwen3LLMModel(vllm_config=vllm_config, prefix=prefix)
+        self.model = Qwen3LLMModel(
+            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
+        )
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/utils.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29232 - Fix EVS crash when using `video_embeds` inputs in Qwen2.5-VL

- 链接: https://github.com/vllm-project/vllm/pull/29232
- 状态/时间: merged / 2025-11-22
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/29232 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `d84d8f4429a5`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+16/-1，可读 patch 45 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix EVS crash when using `video_embeds` inputs in Qwen2.5-VL」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「Fix EVS crash when using `video_embeds` inputs in Qwen2.5-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +16/-1 (17 lines); hunks: -230,6 +230,9 @@ class Qwen2_5_VLVideoEmbeddingInputs(TensorSchema):; -244,6 +247,11 @@ class Qwen2_5_VLVideoEmbeddingInputs(TensorSchema):; symbols: Qwen2_5_VLVideoEmbeddingInputs, _parse_and_validate_video_input, _process_image_input, _postprocess_video_embeds_evs，涉及 `Qwen2_5_VLVideoEmbeddingInputs, _parse_and_validate_video_input, _process_image_input`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +16/-1 (17 lines); hunks: -230,6 +230,9 @@ class Qwen2_5_VLVideoEmbeddingInputs(TensorSchema):; -244,6 +247,11 @@ class Qwen2_5_VLVideoEmbeddingInputs(TensorSchema):; symbols: Qwen2_5_VLVideoEmbeddingInputs, _parse_and_validate_video_input, _process_image_input, _postprocess_video_embeds_evs
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -230,6 +230,9 @@ class Qwen2_5_VLVideoEmbeddingInputs(TensorSchema):
+        - second_per_grid_ts: The video time interval (in seconds) for each
+          grid along the temporal dimension in the 3D position IDs. Returned
+          when `videos` is not `None`.
@@ -244,6 +247,11 @@ class Qwen2_5_VLVideoEmbeddingInputs(TensorSchema):
+    second_per_grid_ts: Annotated[
+        torch.Tensor | None,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +16/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27721 - [Multimodal][Qwen3 Omni] Make Qwen3 Omni work with audio-in-video inputs in V1 engine.

- 链接: https://github.com/vllm-project/vllm/pull/27721
- 状态/时间: merged / 2025-11-24
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/27721 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `839c6b7b72bc`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+467/-59，可读 patch 631 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Multimodal][Qwen3 Omni] Make Qwen3 Omni work with audio-in-video inputs in V1 engine.」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `tests/model_executor/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[Multimodal][Qwen3 Omni] Make Qwen3 Omni work with audio-in-video inputs in V1 engine.」；主要实现面是 `tests/model_executor/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/model_executor/test_qwen3_omni.py` added +221/-0 (221 lines); hunks: -0,0 +1,221; symbols: print_input_ids, mock_qwen3_omni_config, mock_processor, mock_tokenizer，涉及 `print_input_ids, mock_qwen3_omni_config, mock_processor`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +76/-34 (110 lines); hunks: -68,11 +68,11; -87,7 +87,6; symbols: _maybe_apply_prompt_updates, get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video，涉及 `_maybe_apply_prompt_updates, get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video`；`vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-25 (25 lines); hunks: -23,7 +23,6; -387,15 +386,6 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates, _apply_hf_processor_mm_only, _validate_mm_placeholders，涉及 `_maybe_apply_prompt_updates, _apply_hf_processor_mm_only, _validate_mm_placeholders`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni.py` added +221/-0 (221 lines); hunks: -0,0 +1,221; symbols: print_input_ids, mock_qwen3_omni_config, mock_processor, mock_tokenizer
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +76/-34 (110 lines); hunks: -68,11 +68,11; -87,7 +87,6; symbols: _maybe_apply_prompt_updates, get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-25 (25 lines); hunks: -23,7 +23,6; -387,15 +386,6 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates, _apply_hf_processor_mm_only, _validate_mm_placeholders
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni.py
@@ -0,0 +1,221 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from unittest.mock import Mock
+import pytest
+from transformers import PretrainedConfig
+from vllm.multimodal.processing import InputProcessingContext
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -68,11 +68,11 @@
-    BaseMultiModalProcessor,
+    PromptUpdateDetails,
@@ -87,7 +87,6 @@
-    Qwen2_5OmniThinkerProcessingInfo,
@@ -807,24 +806,8 @@ def _maybe_apply_prompt_updates(
-        if use_audio_in_video and "video" in mm_item_counts:
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -23,7 +23,6 @@
```

- 已读文件:
  - tests: `tests/model_executor/test_qwen3_omni.py` added +221/-0
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +76/-34; `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-25
- 验证与风险: diff 自带测试面 `tests/model_executor/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #29896 - feat(model): Add BitsAndBytes quantization support for Qwen3-Omni-MoE

- 链接: https://github.com/vllm-project/vllm/pull/29896
- 状态/时间: merged / 2025-12-02
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/29896 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `a2b053dc858d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+23/-0，可读 patch 41 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「feat(model): Add BitsAndBytes quantization support for Qwen3-Omni-MoE」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「feat(model): Add BitsAndBytes quantization support for Qwen3-Omni-MoE」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +23/-0 (23 lines); hunks: -62,6 +62,7; -1137,6 +1138,18 @@ class Qwen3OmniMoeThinkerForConditionalGeneration(; symbols: Qwen3OmniMoeThinkerForConditionalGeneration, get_placeholder_str, get_mrope_input_positions, get_mm_mapping，涉及 `Qwen3OmniMoeThinkerForConditionalGeneration, get_placeholder_str, get_mrope_input_positions`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +23/-0 (23 lines); hunks: -62,6 +62,7; -1137,6 +1138,18 @@ class Qwen3OmniMoeThinkerForConditionalGeneration(; symbols: Qwen3OmniMoeThinkerForConditionalGeneration, get_placeholder_str, get_mrope_input_positions, get_mm_mapping
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -62,6 +62,7 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -1137,6 +1138,18 @@ class Qwen3OmniMoeThinkerForConditionalGeneration(
+    packed_modules_mapping = {
+        "qkv_proj": [
+            "q_proj",
+            "k_proj",
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +23/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29974 - [ROCm] [Bugfix] [AITER] `compute_attn_mask_seqlen` for qwen3 omni

- 链接: https://github.com/vllm-project/vllm/pull/29974
- 状态/时间: merged / 2025-12-04
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/29974 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `3f1b03739ae1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+4/-1，可读 patch 12 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[ROCm] [Bugfix] [AITER] `compute_attn_mask_seqlen` for qwen3 omni」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[ROCm] [Bugfix] [AITER] `compute_attn_mask_seqlen` for qwen3 omni」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +4/-1 (5 lines); hunks: -494,7 +494,10 @@ def compute_attn_mask_seqlen(; symbols: compute_attn_mask_seqlen，涉及 `compute_attn_mask_seqlen`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +4/-1 (5 lines); hunks: -494,7 +494,10 @@ def compute_attn_mask_seqlen(; symbols: compute_attn_mask_seqlen
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -494,7 +494,10 @@ def compute_attn_mask_seqlen(
-        if self.attn_backend == AttentionBackendEnum.FLASH_ATTN:
+        if self.attn_backend in {
+            AttentionBackendEnum.FLASH_ATTN,
+            AttentionBackendEnum.ROCM_AITER_FA,
+        }:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30037 - support qwen3-vl handle requests with embeddings

- 链接: https://github.com/vllm-project/vllm/pull/30037
- 状态/时间: merged / 2025-12-04
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/30037 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `6dcb07f676ae`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+7/-2，可读 patch 30 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「support qwen3-vl handle requests with embeddings」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「support qwen3-vl handle requests with embeddings」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +5/-2 (7 lines); hunks: -103,7 +103,7; -884,7 +884,10 @@ def _get_dummy_videos(; symbols: _get_dummy_videos, Qwen3VLMultiModalProcessor, _get_data_parser, _call_hf_processor，涉及 `_get_dummy_videos, Qwen3VLMultiModalProcessor, _get_data_parser`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +5/-2 (7 lines); hunks: -103,7 +103,7; -884,7 +884,10 @@ def _get_dummy_videos(; symbols: _get_dummy_videos, Qwen3VLMultiModalProcessor, _get_data_parser, _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -103,7 +103,7 @@
-from .qwen2_vl import Qwen2VLProcessingInfo
+from .qwen2_vl import Qwen2VLMultiModalDataParser, Qwen2VLProcessingInfo
@@ -884,7 +884,10 @@ def _get_dummy_videos(
-        return MultiModalDataParser(video_needs_metadata=True)
+        return Qwen2VLMultiModalDataParser(
+            self.info.get_hf_config().vision_config.spatial_merge_size,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +5/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29752 - [Feature]Add EVS (Efficient Video Sampling) Support for Qwen3-VL

- 链接: https://github.com/vllm-project/vllm/pull/29752
- 状态/时间: merged / 2025-12-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/29752 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `ae88aada38ec`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+424/-12，可读 patch 539 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feature]Add EVS (Efficient Video Sampling) Support for Qwen3-VL」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Feature]Add EVS (Efficient Video Sampling) Support for Qwen3-VL」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +424/-12 (436 lines); hunks: -67,12 +67,19; -92,6 +99,7; symbols: get_video_replacement_qwen3vl, Qwen3VLForConditionalGeneration, __init__, _process_video_input，涉及 `get_video_replacement_qwen3vl, Qwen3VLForConditionalGeneration, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +424/-12 (436 lines); hunks: -67,12 +67,19; -92,6 +99,7; symbols: get_video_replacement_qwen3vl, Qwen3VLForConditionalGeneration, __init__, _process_video_input
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -67,12 +67,19 @@
+from vllm.multimodal.evs import (
+    compute_mrope_for_media,
+    compute_retained_tokens_count,
+    compute_retention_mask,
+    recompute_mrope_positions,
+)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +424/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30542 - [Bugfix] Revert Qwen2-VL part of change in #28271

- 链接: https://github.com/vllm-project/vllm/pull/30542
- 状态/时间: merged / 2025-12-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/30542 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `48b8456ff992`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+12/-1，可读 patch 31 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Revert Qwen2-VL part of change in #28271」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Bugfix] Revert Qwen2-VL part of change in #28271」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +12/-1 (13 lines); hunks: -49,7 +49,7; -359,10 +359,21 @@ def __init__(; symbols: __init__, split_qkv，涉及 `__init__, split_qkv`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +12/-1 (13 lines); hunks: -49,7 +49,7; -359,10 +359,21 @@ def __init__(; symbols: __init__, split_qkv
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -49,7 +49,7 @@
-from vllm.distributed import parallel_state
+from vllm.distributed import parallel_state, tensor_model_parallel_all_gather
@@ -359,10 +359,21 @@ def __init__(
+        if self.tp_size > 1:
+            qkv = tensor_model_parallel_all_gather(qkv)
+        # 3 * [s, b, head * head_dim]
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +12/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30883 - [Chore] Remove v0 dead code for Qwen2.5-omni

- 链接: https://github.com/vllm-project/vllm/pull/30883
- 状态/时间: merged / 2025-12-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/30883 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `6fe588765287`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+0/-22，可读 patch 36 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Chore] Remove v0 dead code for Qwen2.5-omni」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[Chore] Remove v0 dead code for Qwen2.5-omni」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-22 (22 lines); hunks: -70,7 +70,6; -1150,27 +1149,6 @@ def embed_input_ids(; symbols: embed_input_ids, embed_multimodal_v0, forward，涉及 `embed_input_ids, embed_multimodal_v0, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-22 (22 lines); hunks: -70,7 +70,6; -1150,27 +1149,6 @@ def embed_input_ids(; symbols: embed_input_ids, embed_multimodal_v0, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -70,7 +70,6 @@
-    NestedTensors,
@@ -1150,27 +1149,6 @@ def embed_input_ids(
-    def embed_multimodal_v0(self, **kwargs: object) -> NestedTensors | None:
-        audio_input = self._parse_and_validate_audio_input(**kwargs)
-        image_input = self._parse_and_validate_image_input(**kwargs)
-        video_input = self._parse_and_validate_video_input(**kwargs)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +0/-22
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31007 - [Qwen3-Omni] fixed _get_feat_extract_output_lengths function

- 链接: https://github.com/vllm-project/vllm/pull/31007
- 状态/时间: merged / 2025-12-24
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/31007 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `bb24592d139b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+8/-12，可读 patch 65 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Qwen3-Omni] fixed _get_feat_extract_output_lengths function」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Qwen3-Omni] fixed _get_feat_extract_output_lengths function」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-12 (20 lines); hunks: -118,7 +118,7 @@ def _get_feat_extract_output_lengths(input_lengths: torch.Te...; -921,13 +921,11 @@ def _get_prompt_updates(; symbols: _get_feat_extract_output_lengths, Qwen3_VisionPatchEmbed, _get_prompt_updates, _process_audio_input，涉及 `_get_feat_extract_output_lengths, Qwen3_VisionPatchEmbed, _get_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-12 (20 lines); hunks: -118,7 +118,7 @@ def _get_feat_extract_output_lengths(input_lengths: torch.Te...; -921,13 +921,11 @@ def _get_prompt_updates(; symbols: _get_feat_extract_output_lengths, Qwen3_VisionPatchEmbed, _get_prompt_updates, _process_audio_input
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -118,7 +118,7 @@ def _get_feat_extract_output_lengths(input_lengths: torch.Tensor):
-    return feat_lengths, output_lengths
+    return output_lengths
@@ -921,13 +921,11 @@ def _get_prompt_updates(
-            _, audio_output_lens = _get_feat_extract_output_lengths(
-                audio_feature_lengths
-            )
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31436 - Add GLM-ASR multimodal support

- 链接: https://github.com/vllm-project/vllm/pull/31436
- 状态/时间: merged / 2025-12-31
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/31436 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`；关联提交 `d722e9e614f6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+764/-2，可读 patch 833 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add GLM-ASR multimodal support」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`；技术摘要: 覆盖「Add GLM-ASR multimodal support」；主要实现面是 `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/glmasr.py` added +545/-0 (545 lines); hunks: -0,0 +1,545; symbols: GlmAsrFeatureInputs, GlmAsrEmbeddingInputs, GlmAsrMultiModalProjector, __init__，涉及 `GlmAsrFeatureInputs, GlmAsrEmbeddingInputs, GlmAsrMultiModalProjector`；`vllm/model_executor/models/glmasr_utils.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: _calculate_conv_output_length, _as_list_chunk_counts, _normalize_chunk_counts, _get_audio_output_lengths_from_lengths，涉及 `_calculate_conv_output_length, _as_list_chunk_counts, _normalize_chunk_counts`。
- 代码 diff 细节:
  - `vllm/model_executor/models/glmasr.py` added +545/-0 (545 lines); hunks: -0,0 +1,545; symbols: GlmAsrFeatureInputs, GlmAsrEmbeddingInputs, GlmAsrMultiModalProjector, __init__
  - `vllm/model_executor/models/glmasr_utils.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: _calculate_conv_output_length, _as_list_chunk_counts, _normalize_chunk_counts, _get_audio_output_lengths_from_lengths
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/glmasr.py
@@ -0,0 +1,545 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Iterable, Mapping, Sequence
+from typing import Annotated, Any, Literal, TypeAlias, cast
+import numpy as np
+import torch
diff -- vllm/model_executor/models/glmasr_utils.py
@@ -0,0 +1,165 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Sequence
+from typing import cast
+import torch
+import torch.nn as nn
```

- 已读文件:
  - runtime: `vllm/model_executor/models/glmasr.py` added +545/-0; `vllm/model_executor/models/glmasr_utils.py` added +165/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_common.py`, `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #29255 - Improve HF qwen3_omni: preserve audio_sample_rate in kwargs restructuring

- 链接: https://github.com/vllm-project/vllm/pull/29255
- 状态/时间: merged / 2026-01-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/29255 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `97a01308e9ce`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+312/-3，可读 patch 337 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Improve HF qwen3_omni: preserve audio_sample_rate in kwargs restructuring」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「Improve HF qwen3_omni: preserve audio_sample_rate in kwargs restructuring」；主要实现面是 `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/multimodal/processing/test_qwen3_omni.py` added +285/-0 (285 lines); hunks: -0,0 +1,285; symbols: test_processor_with_audio_sample_rate, test_longer_audio_generates_more_tokens, get_token_count, TestQwen3OmniAudioSampleRatePreservation，涉及 `test_processor_with_audio_sample_rate, test_longer_audio_generates_more_tokens, get_token_count`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +25/-0 (25 lines); hunks: -751,6 +751,9 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np....; -760,6 +763,28 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np...; symbols: pad_to_hop_length，涉及 `pad_to_hop_length`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen3_omni.py` added +285/-0 (285 lines); hunks: -0,0 +1,285; symbols: test_processor_with_audio_sample_rate, test_longer_audio_generates_more_tokens, get_token_count, TestQwen3OmniAudioSampleRatePreservation
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +25/-0 (25 lines); hunks: -751,6 +751,9 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np....; -760,6 +763,28 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np...; symbols: pad_to_hop_length
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen3_omni.py
@@ -0,0 +1,285 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for Qwen3 Omni audio processing and sample rate handling."""
+from typing import Any
+import numpy as np
+import pytest
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -751,6 +751,9 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np.ndarray:
+                # Extract audio_sample_rate before restructuring
+                audio_sample_rate = mm_kwargs.pop("audio_sample_rate", None)
@@ -760,6 +763,28 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np.ndarray:
+                # Validate and conditionally pass audio_sample_rate
+                # WhisperFeatureExtractor has a fixed sampling rate, and vLLM's
+                # audio loader already resamples audio to the target rate.
```

- 已读文件:
  - tests: `tests/models/multimodal/processing/test_qwen3_omni.py` added +285/-0
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +25/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_qwen3_omni.py`, `tests/multimodal/test_processing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #31790 - [Bugfix]: avoid overriding audio/text kwargs (Qwen3-Omni)

- 链接: https://github.com/vllm-project/vllm/pull/31790
- 状态/时间: merged / 2026-01-06
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/31790 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `2c1a4f2488da`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+8/-6，可读 patch 27 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix]: avoid overriding audio/text kwargs (Qwen3-Omni)」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix]: avoid overriding audio/text kwargs (Qwen3-Omni)」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-6 (14 lines); hunks: -750,18 +750,20 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> n...; symbols: pad_to_hop_length，涉及 `pad_to_hop_length`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-6 (14 lines); hunks: -750,18 +750,20 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> n...; symbols: pad_to_hop_length
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -750,18 +750,20 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np.ndarray:
+            mm_kwargs["audio_kwargs"] = dict(mm_kwargs.get("audio_kwargs") or {})
+            mm_kwargs["text_kwargs"] = dict(mm_kwargs.get("text_kwargs") or {})
-                mm_kwargs["audio_kwargs"] = {
-                    "truncation": mm_kwargs.pop("truncation", False)
-                }
-                mm_kwargs["text_kwargs"] = {
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31779 - [Refactor] GLM-ASR Modeling

- 链接: https://github.com/vllm-project/vllm/pull/31779
- 状态/时间: merged / 2026-01-07
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/31779 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`；关联提交 `974138751bdb`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+672/-41，可读 patch 868 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Refactor] GLM-ASR Modeling」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`；技术摘要: 覆盖「[Refactor] GLM-ASR Modeling」；主要实现面是 `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/glmasr.py` modified +644/-36 (680 lines); hunks: -8,18 +8,22; -35,6 +39,8; symbols: GlmAsrEncoderRotaryEmbedding, __init__, forward, GlmAsrEncoderAttention，涉及 `GlmAsrEncoderRotaryEmbedding, __init__, forward`；`vllm/model_executor/models/glmasr_utils.py` modified +28/-5 (33 lines); hunks: -71,14 +71,37 @@ def _get_audio_output_lengths_for_tower(; symbols: _get_audio_output_lengths_for_tower, _flatten_audio_features_by_length，涉及 `_get_audio_output_lengths_for_tower, _flatten_audio_features_by_length`。
- 代码 diff 细节:
  - `vllm/model_executor/models/glmasr.py` modified +644/-36 (680 lines); hunks: -8,18 +8,22; -35,6 +39,8; symbols: GlmAsrEncoderRotaryEmbedding, __init__, forward, GlmAsrEncoderAttention
  - `vllm/model_executor/models/glmasr_utils.py` modified +28/-5 (33 lines); hunks: -71,14 +71,37 @@ def _get_audio_output_lengths_for_tower(; symbols: _get_audio_output_lengths_for_tower, _flatten_audio_features_by_length
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/glmasr.py
@@ -8,18 +8,22 @@
-from transformers.models.glmasr import GlmAsrConfig, GlmAsrEncoder, GlmAsrProcessor
+from transformers.models.glmasr import GlmAsrConfig, GlmAsrProcessor
+from vllm.attention.layers.mm_encoder_attention import MMEncoderAttention
+from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
+    QKVParallelLinear,
+from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
diff -- vllm/model_executor/models/glmasr_utils.py
@@ -71,14 +71,37 @@ def _get_audio_output_lengths_for_tower(
+    """
+    Calculate the output lengths after audio processing.
+    The output length accounts for:
+    1. Convolution layers (downsampling)
+    2. Merge factor (further downsampling during projection)
+    Args:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/glmasr.py` modified +644/-36; `vllm/model_executor/models/glmasr_utils.py` modified +28/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31890 - [Models] Allow converting Qwen3-VL into Reranker model

- 链接: https://github.com/vllm-project/vllm/pull/31890
- 状态/时间: merged / 2026-01-08
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/31890 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/pooling/score/template/qwen3_vl_reranker.jinja`；关联提交 `eac3b96ec04d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+287/-13，可读 patch 415 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Models] Allow converting Qwen3-VL into Reranker model」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `examples/pooling/score/template/qwen3_vl_reranker.jinja`, `vllm/model_executor/models/adapters.py`, `vllm/model_executor/models/config.py`；技术摘要: 覆盖「[Models] Allow converting Qwen3-VL into Reranker model」；主要实现面是 `examples/pooling/score/template/qwen3_vl_reranker.jinja`, `vllm/model_executor/models/adapters.py`, `vllm/model_executor/models/config.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `examples/pooling/score/template/qwen3_vl_reranker.jinja` added +23/-0 (23 lines); hunks: -0,0 +1,23；`vllm/model_executor/models/adapters.py` modified +36/-13 (49 lines); hunks: -333,9 +333,14 @@ def _init_pooler(self, vllm_config: "VllmConfig", prefix: s...; -366,9 +371,14 @@ def auto_set_score_bias(weights):; symbols: _init_pooler, load_weights, auto_set_score_bias, SequenceClassificationConfig，涉及 `_init_pooler, load_weights, auto_set_score_bias`；`vllm/model_executor/models/config.py` modified +5/-0 (5 lines); hunks: -256,6 +256,10 @@ def verify_and_update_model_config(model_config: "ModelConf...; -551,6 +555,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") -> N...; symbols: verify_and_update_model_config, Qwen3VLForSequenceClassificationConfig, JinaVLForSequenceClassificationConfig, verify_and_update_config，涉及 `verify_and_update_model_config, Qwen3VLForSequenceClassificationConfig, JinaVLForSequenceClassificationConfig`；`vllm/entrypoints/score_utils.py` modified +2/-0 (2 lines); hunks: -11,6 +11,7; -27,6 +28,7。
- 代码 diff 细节:
  - `examples/pooling/score/template/qwen3_vl_reranker.jinja` added +23/-0 (23 lines); hunks: -0,0 +1,23
  - `vllm/model_executor/models/adapters.py` modified +36/-13 (49 lines); hunks: -333,9 +333,14 @@ def _init_pooler(self, vllm_config: "VllmConfig", prefix: s...; -366,9 +371,14 @@ def auto_set_score_bias(weights):; symbols: _init_pooler, load_weights, auto_set_score_bias, SequenceClassificationConfig
  - `vllm/model_executor/models/config.py` modified +5/-0 (5 lines); hunks: -256,6 +256,10 @@ def verify_and_update_model_config(model_config: "ModelConf...; -551,6 +555,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") -> N...; symbols: verify_and_update_model_config, Qwen3VLForSequenceClassificationConfig, JinaVLForSequenceClassificationConfig, verify_and_update_config
  - `vllm/entrypoints/score_utils.py` modified +2/-0 (2 lines); hunks: -11,6 +11,7; -27,6 +28,7
- 关键代码摘录:

```diff
diff -- examples/pooling/score/template/qwen3_vl_reranker.jinja
@@ -0,0 +1,23 @@
+<|im_start|>system
+Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
+<|im_start|>user
+<Instruct>: {{
+    messages
+    | selectattr("role", "eq", "system")
diff -- vllm/model_executor/models/adapters.py
@@ -333,9 +333,14 @@ def _init_pooler(self, vllm_config: "VllmConfig", prefix: str = ""):
-            text_config = self.config.get_text_config()
-            tokens = getattr(text_config, "classifier_from_token", None)
-            method = getattr(text_config, "method", None)
+            hf_config = self.config
+            text_config = hf_config.get_text_config()
+            tokens = getattr(
diff -- vllm/model_executor/models/config.py
@@ -256,6 +256,10 @@ def verify_and_update_model_config(model_config: "ModelConfig") -> None:
```

- 已读文件:
  - docs: `examples/pooling/score/template/qwen3_vl_reranker.jinja` added +23/-0
  - runtime: `vllm/model_executor/models/adapters.py` modified +36/-13; `vllm/model_executor/models/config.py` modified +5/-0; `vllm/entrypoints/score_utils.py` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #32126 - [Model] Use mm_position to compute mrope positions for Qwen2-VL/2.5-VL

- 链接: https://github.com/vllm-project/vllm/pull/32126
- 状态/时间: merged / 2026-01-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/32126 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `542a4059b2bb`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+113/-190，可读 patch 377 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Use mm_position to compute mrope positions for Qwen2-VL/2.5-VL」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[Model] Use mm_position to compute mrope positions for Qwen2-VL/2.5-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +57/-95 (152 lines); hunks: -26,11 +26,12; -1044,121 +1045,82 @@ class Qwen2_5_VLForConditionalGeneration(; symbols: Qwen2_5_VLForConditionalGeneration, iter_mm_grid_thw, get_mrope_input_positions, get_placeholder_str，涉及 `Qwen2_5_VLForConditionalGeneration, iter_mm_grid_thw, get_mrope_input_positions`；`vllm/model_executor/models/qwen2_vl.py` modified +56/-95 (151 lines); hunks: -26,7 +26,7; -1137,121 +1137,82 @@ class Qwen2VLForConditionalGeneration(; symbols: Qwen2VLForConditionalGeneration, iter_mm_grid_thw, get_mrope_input_positions, get_placeholder_str，涉及 `Qwen2VLForConditionalGeneration, iter_mm_grid_thw, get_mrope_input_positions`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +57/-95 (152 lines); hunks: -26,11 +26,12; -1044,121 +1045,82 @@ class Qwen2_5_VLForConditionalGeneration(; symbols: Qwen2_5_VLForConditionalGeneration, iter_mm_grid_thw, get_mrope_input_positions, get_placeholder_str
  - `vllm/model_executor/models/qwen2_vl.py` modified +56/-95 (151 lines); hunks: -26,7 +26,7; -1137,121 +1137,82 @@ class Qwen2VLForConditionalGeneration(; symbols: Qwen2VLForConditionalGeneration, iter_mm_grid_thw, get_mrope_input_positions, get_placeholder_str
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -26,11 +26,12 @@
-from collections.abc import Callable, Iterable, Mapping, Sequence
+from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
+import numpy as np
@@ -1044,121 +1045,82 @@ class Qwen2_5_VLForConditionalGeneration(
+    def iter_mm_grid_thw(
+        self, mm_features: list[MultiModalFeatureSpec]
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -26,7 +26,7 @@
-from collections.abc import Callable, Iterable, Mapping, Sequence
+from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
@@ -1137,121 +1137,82 @@ class Qwen2VLForConditionalGeneration(
+    def iter_mm_grid_thw(
+        self, mm_features: list[MultiModalFeatureSpec]
+    ) -> Iterator[tuple[int, int, int, int, float]]:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +57/-95; `vllm/model_executor/models/qwen2_vl.py` modified +56/-95
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32167 - [Model] Re-implement Qwen3Omni Audio Encoder

- 链接: https://github.com/vllm-project/vllm/pull/32167
- 状态/时间: merged / 2026-01-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/32167 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `b8199f604931`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+428/-29，可读 patch 527 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Re-implement Qwen3Omni Audio Encoder」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Model] Re-implement Qwen3Omni Audio Encoder」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +428/-29 (457 lines); hunks: -31,29 +31,34; -104,11 +109,6; symbols: _get_feat_extract_output_lengths, SinusoidsPositionEmbedding, __init__, forward，涉及 `_get_feat_extract_output_lengths, SinusoidsPositionEmbedding, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +428/-29 (457 lines); hunks: -31,29 +31,34; -104,11 +109,6; symbols: _get_feat_extract_output_lengths, SinusoidsPositionEmbedding, __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -31,29 +31,34 @@
-from transformers import PretrainedConfig
-from transformers import __version__ as TRANSFORMERS_VERSION
+    Qwen3OmniMoeAudioEncoderConfig,
-from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
-    Qwen3OmniMoeAudioEncoder,
-)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +428/-29
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32540 - [Bugfix] Fix GLM-ASR audio encoder RoPE dim

- 链接: https://github.com/vllm-project/vllm/pull/32540
- 状态/时间: merged / 2026-01-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/32540 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/glmasr.py`；关联提交 `38bf2ffb21d5`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+40/-30，可读 patch 98 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix GLM-ASR audio encoder RoPE dim」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/glmasr.py`；技术摘要: 覆盖「[Bugfix] Fix GLM-ASR audio encoder RoPE dim」；主要实现面是 `vllm/model_executor/models/glmasr.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/glmasr.py` modified +12/-2 (14 lines); hunks: -181,6 +181,12 @@ def __init__(; -226,8 +232,12 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/glmasr.py` modified +12/-2 (14 lines); hunks: -181,6 +181,12 @@ def __init__(; -226,8 +232,12 @@ def forward(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/glmasr.py
@@ -181,6 +181,12 @@ def __init__(
+        rope_params = getattr(config, "rope_parameters", None)
+        if rope_params:
+            partial_rotary_factor = rope_params.get("partial_rotary_factor", 0.5)
+        else:
+            partial_rotary_factor = getattr(config, "partial_rotary_factor", 0.5)
+        self.rotary_dim = int(self.head_dim * partial_rotary_factor)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/glmasr.py` modified +12/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/glmasr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32772 - [Model] Use mm_position to compute mrope positions for Qwen2.5-Omni

- 链接: https://github.com/vllm-project/vllm/pull/32772
- 状态/时间: merged / 2026-01-25
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/32772 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `a698e8e7ad4b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+386/-201，可读 patch 689 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Use mm_position to compute mrope positions for Qwen2.5-Omni」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`；技术摘要: 覆盖「[Model] Use mm_position to compute mrope positions for Qwen2.5-Omni」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +351/-198 (549 lines); hunks: -22,10 +22,11; -85,6 +86,7; symbols: _get_mm_fields_config, _derive_audio_from_video_placeholders, _maybe_apply_prompt_updates，涉及 `_get_mm_fields_config, _derive_audio_from_video_placeholders, _maybe_apply_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +351/-198 (549 lines); hunks: -22,10 +22,11; -85,6 +86,7; symbols: _get_mm_fields_config, _derive_audio_from_video_placeholders, _maybe_apply_prompt_updates
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -22,10 +22,11 @@
-from collections.abc import Callable, Iterable, Mapping, Sequence
+from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
+import numpy as np
@@ -85,6 +86,7 @@
+    PromptUpdateDetails,
@@ -103,7 +105,6 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +351/-198
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/v1/worker/gpu_model_runner.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33010 - [Model] Use mm_position to compute mrope positions for Qwen3-Omni

- 链接: https://github.com/vllm-project/vllm/pull/33010
- 状态/时间: merged / 2026-01-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/33010 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `6ca2c91b9663`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+293/-298，可读 patch 675 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Use mm_position to compute mrope positions for Qwen3-Omni」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Model] Use mm_position to compute mrope positions for Qwen3-Omni」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +237/-295 (532 lines); hunks: -22,7 +22,7; -104,10 +104,7; symbols: load_weights, get_mrope_input_positions, _compute_audio_token_count, _get_audio_for_video_mapping，涉及 `load_weights, get_mrope_input_positions, _compute_audio_token_count`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +237/-295 (532 lines); hunks: -22,7 +22,7; -104,10 +104,7; symbols: load_weights, get_mrope_input_positions, _compute_audio_token_count, _get_audio_for_video_mapping
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -22,7 +22,7 @@
-from collections.abc import Callable, Iterable, Mapping, Sequence
+from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
@@ -104,10 +104,7 @@
-from .vision import (
-    get_llm_pos_ids_for_vision,
-    get_vit_attn_backend,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +237/-295
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33312 - [Models] Qwen3-ASR

- 链接: https://github.com/vllm-project/vllm/pull/33312
- 状态/时间: merged / 2026-01-29
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/33312 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`, `vllm/transformers_utils/configs/qwen3_asr.py`, `vllm/transformers_utils/processors/qwen3_asr.py`；关联提交 `8b3f0a99dd50`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 9 个文件，+1269/-0，可读 patch 1335 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Models] Qwen3-ASR」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_asr.py`, `vllm/transformers_utils/configs/qwen3_asr.py`, `vllm/transformers_utils/processors/qwen3_asr.py`；技术摘要: 覆盖「[Models] Qwen3-ASR」；主要实现面是 `vllm/model_executor/models/qwen3_asr.py`, `vllm/transformers_utils/configs/qwen3_asr.py`, `vllm/transformers_utils/processors/qwen3_asr.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr.py` added +567/-0 (567 lines); hunks: -0,0 +1,567; symbols: _get_feat_extract_output_lengths, Qwen3ASRProcessingInfo, get_hf_config, get_hf_processor，涉及 `_get_feat_extract_output_lengths, Qwen3ASRProcessingInfo, get_hf_config`；`vllm/transformers_utils/configs/qwen3_asr.py` added +436/-0 (436 lines); hunks: -0,0 +1,436; symbols: Qwen3ASRAudioEncoderConfig, to, __init__, Qwen3ASRTextConfig，涉及 `Qwen3ASRAudioEncoderConfig, to, __init__`；`vllm/transformers_utils/processors/qwen3_asr.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: Qwen3ASRProcessorKwargs, _get_feat_extract_output_lengths, Qwen3ASRProcessor, __init__，涉及 `Qwen3ASRProcessorKwargs, _get_feat_extract_output_lengths, Qwen3ASRProcessor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr.py` added +567/-0 (567 lines); hunks: -0,0 +1,567; symbols: _get_feat_extract_output_lengths, Qwen3ASRProcessingInfo, get_hf_config, get_hf_processor
  - `vllm/transformers_utils/configs/qwen3_asr.py` added +436/-0 (436 lines); hunks: -0,0 +1,436; symbols: Qwen3ASRAudioEncoderConfig, to, __init__, Qwen3ASRTextConfig
  - `vllm/transformers_utils/processors/qwen3_asr.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: Qwen3ASRProcessorKwargs, _get_feat_extract_output_lengths, Qwen3ASRProcessor, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -0,0 +1,567 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2026 The Qwen team.
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- vllm/transformers_utils/configs/qwen3_asr.py
@@ -0,0 +1,436 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# ruff: noqa
+# mypy: ignore-errors
+# coding=utf-8
+# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
diff -- vllm/transformers_utils/processors/qwen3_asr.py
@@ -0,0 +1,231 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr.py` added +567/-0; `vllm/transformers_utils/configs/qwen3_asr.py` added +436/-0; `vllm/transformers_utils/processors/qwen3_asr.py` added +231/-0
- 验证与风险: diff 自带测试面 `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #33410 - [Bugfix] Fix `Qwen3ASR` language asr tag in output

- 链接: https://github.com/vllm-project/vllm/pull/33410
- 状态/时间: merged / 2026-01-31
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/33410 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`；关联提交 `e77f162cf59d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+42/-2，可读 patch 83 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix `Qwen3ASR` language asr tag in output」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_asr.py`；技术摘要: 覆盖「[Bugfix] Fix `Qwen3ASR` language asr tag in output」；主要实现面是 `vllm/model_executor/models/qwen3_asr.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr.py` modified +20/-1 (21 lines); hunks: -90,6 +90,7; -556,7 +557,7 @@ def get_generation_prompt(; symbols: _get_feat_extract_output_lengths, get_generation_prompt, post_process_output，涉及 `_get_feat_extract_output_lengths, get_generation_prompt, post_process_output`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr.py` modified +20/-1 (21 lines); hunks: -90,6 +90,7; -556,7 +557,7 @@ def get_generation_prompt(; symbols: _get_feat_extract_output_lengths, get_generation_prompt, post_process_output
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -90,6 +90,7 @@
+_ASR_TEXT_TAG = "<asr_text>"
@@ -556,7 +557,7 @@ def get_generation_prompt(
-                f"<|im_start|>assistant\nlanguage {full_lang_name_to}<asr_text>"
+                f"<|im_start|>assistant\nlanguage {full_lang_name_to}{_ASR_TEXT_TAG}"
@@ -565,3 +566,21 @@ def get_generation_prompt(
+    @classmethod
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr.py` modified +20/-1
- 验证与风险: runtime 路径改动集中在 `vllm/entrypoints/openai/translations/speech_to_text.py`, `vllm/model_executor/models/interfaces.py`, `vllm/model_executor/models/qwen3_asr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33077 - [BUGFIX] Fix hipErrorIllegalState in Qwen3-Omni during startup profiling allow inference Omni on ROCM

- 链接: https://github.com/vllm-project/vllm/pull/33077
- 状态/时间: merged / 2026-02-01
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/33077 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `cd86fff38fee`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+31/-7，可读 patch 45 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BUGFIX] Fix hipErrorIllegalState in Qwen3-Omni during startup profiling allow inference Omni on ROCM」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[BUGFIX] Fix hipErrorIllegalState in Qwen3-Omni during startup profiling allow inference Omni on ROCM」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +31/-7 (38 lines); hunks: -907,13 +907,37 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +31/-7 (38 lines); hunks: -907,13 +907,37 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -907,13 +907,37 @@ def forward(
-        cu_seqlens = torch.repeat_interleave(
-            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
-        ).cumsum(
-            dim=0,
-            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
-        )
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +31/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33644 - [Bugfix] fix qwen3-asr response error

- 链接: https://github.com/vllm-project/vllm/pull/33644
- 状态/时间: merged / 2026-02-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/33644 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`；关联提交 `ceab70c89d2b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+7/-6，可读 patch 27 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] fix qwen3-asr response error」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_asr.py`；技术摘要: 覆盖「[Bugfix] fix qwen3-asr response error」；主要实现面是 `vllm/model_executor/models/qwen3_asr.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr.py` modified +7/-6 (13 lines); hunks: -125,6 +125,13 @@ def get_feature_extractor(self, **kwargs: object) -> Whispe...; -194,12 +201,6 @@ def _parse_audio_data(; symbols: get_feature_extractor, get_supported_mm_limits, get_data_parser, Qwen3ASRDummyInputsBuilder，涉及 `get_feature_extractor, get_supported_mm_limits, get_data_parser`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr.py` modified +7/-6 (13 lines); hunks: -125,6 +125,13 @@ def get_feature_extractor(self, **kwargs: object) -> Whispe...; -194,12 +201,6 @@ def _parse_audio_data(; symbols: get_feature_extractor, get_supported_mm_limits, get_data_parser, Qwen3ASRDummyInputsBuilder
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -125,6 +125,13 @@ def get_feature_extractor(self, **kwargs: object) -> WhisperFeatureExtractor:
+    def get_data_parser(self) -> MultiModalDataParser:
+        feature_extractor = self.get_feature_extractor()
+        return Qwen3ASRMultiModalDataParser(
+            target_sr=feature_extractor.sampling_rate,
+            expected_hidden_size=self._get_expected_hidden_size(),
+        )
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr.py` modified +7/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_asr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29828 - [Model] Add transcription support for Qwen3-Omni

- 链接: https://github.com/vllm-project/vllm/pull/29828
- 状态/时间: merged / 2026-02-04
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/29828 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `535de06cb1d9`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+104/-2，可读 patch 177 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Add transcription support for Qwen3-Omni」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Model] Add transcription support for Qwen3-Omni」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +102/-2 (104 lines); hunks: -24,7 +24,7; -48,8 +48,9; symbols: _get_feat_extract_output_lengths, Qwen3OmniMoeThinkerForConditionalGeneration, get_placeholder_str, _compute_interleaved_positions，涉及 `_get_feat_extract_output_lengths, Qwen3OmniMoeThinkerForConditionalGeneration, get_placeholder_str`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +102/-2 (104 lines); hunks: -24,7 +24,7; -48,8 +48,9; symbols: _get_feat_extract_output_lengths, Qwen3OmniMoeThinkerForConditionalGeneration, get_placeholder_str, _compute_interleaved_positions
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -24,7 +24,7 @@
-from typing import Any
+from typing import Any, Literal, cast
@@ -48,8 +48,9 @@
-from vllm.config import VllmConfig
+from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
+from vllm.inputs.data import PromptType
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +102/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33605 - [Bugfix][Model] Fix audio-in-video support for Qwen2.5-Omni and Qwen3-Omni

- 链接: https://github.com/vllm-project/vllm/pull/33605
- 状态/时间: merged / 2026-02-04
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/33605 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `f8516a1ab95f`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+172/-12，可读 patch 247 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][Model] Fix audio-in-video support for Qwen2.5-Omni and Qwen3-Omni」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix][Model] Fix audio-in-video support for Qwen2.5-Omni and Qwen3-Omni」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +123/-3 (126 lines); hunks: -113,6 +113,95; -1286,17 +1375,48 @@ def embed_input_ids(; symbols: check_interleaved_audio_video, merge_interleaved_embeddings, Qwen2_5OmniAudioFeatureInputs, embed_input_ids，涉及 `check_interleaved_audio_video, merge_interleaved_embeddings, Qwen2_5OmniAudioFeatureInputs`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +49/-9 (58 lines); hunks: -92,6 +92,8; -1780,6 +1782,19 @@ def embed_input_ids(; symbols: embed_input_ids，涉及 `embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +123/-3 (126 lines); hunks: -113,6 +113,95; -1286,17 +1375,48 @@ def embed_input_ids(; symbols: check_interleaved_audio_video, merge_interleaved_embeddings, Qwen2_5OmniAudioFeatureInputs, embed_input_ids
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +49/-9 (58 lines); hunks: -92,6 +92,8; -1780,6 +1782,19 @@ def embed_input_ids(; symbols: embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -113,6 +113,95 @@
+def check_interleaved_audio_video(
+    is_video: torch.Tensor,
+    is_audio: torch.Tensor,
+    num_video: int,
+    num_audio: int,
+) -> bool:
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -92,6 +92,8 @@
+    check_interleaved_audio_video,
+    merge_interleaved_embeddings,
@@ -1780,6 +1782,19 @@ def embed_input_ids(
+        # Detect interleaved audio-in-video early, since it affects
+        # both the deepstack path and the final embedding merge.
+        video_token_id = self.config.video_token_id
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +123/-3; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +49/-9
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34613 - [Realtime] Add Qwen3-ASR realtime streaming support

- 链接: https://github.com/vllm-project/vllm/pull/34613
- 状态/时间: merged / 2026-02-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34613 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr_realtime.py`；关联提交 `11be2c74dc1e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+256/-1，可读 patch 286 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Realtime] Add Qwen3-ASR realtime streaming support」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_asr_realtime.py`；技术摘要: 覆盖「[Realtime] Add Qwen3-ASR realtime streaming support」；主要实现面是 `vllm/model_executor/models/qwen3_asr_realtime.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr_realtime.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: Qwen3ASRRealtimeBuffer, __init__, write_audio, read_audio，涉及 `Qwen3ASRRealtimeBuffer, __init__, write_audio`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr_realtime.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: Qwen3ASRRealtimeBuffer, __init__, write_audio, read_audio
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr_realtime.py
@@ -0,0 +1,239 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2026 The Qwen team.
+# Copyright 2023 The vLLM team.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr_realtime.py` added +239/-0
- 验证与风险: diff 自带测试面 `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #35368 - [Bugfix] Fix Qwen2.5-Omni and Qwen3-Omni mixed-modality embed regression

- 链接: https://github.com/vllm-project/vllm/pull/35368
- 状态/时间: merged / 2026-02-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35368 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `c0615a296d44`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+379/-21，可读 patch 437 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen2.5-Omni and Qwen3-Omni mixed-modality embed regression」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen2.5-Omni and Qwen3-Omni mixed-modality embed regression」；主要实现面是 `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` added +358/-0 (358 lines); hunks: -0,0 +1,358; symbols: make_token_seq, make_interleaved_seq, TestCheckInterleavedAudioVideo, test_non_interleaved_audio_then_video，涉及 `make_token_seq, make_interleaved_seq, TestCheckInterleavedAudioVideo`；`vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +14/-16 (30 lines); hunks: -1376,23 +1376,12 @@ def embed_input_ids(; -1403,6 +1392,12 @@ def embed_input_ids(; symbols: embed_input_ids, forward，涉及 `embed_input_ids, forward`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +7/-5 (12 lines); hunks: -1904,15 +1904,17 @@ def embed_input_ids(; symbols: embed_input_ids, forward，涉及 `embed_input_ids, forward`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` added +358/-0 (358 lines); hunks: -0,0 +1,358; symbols: make_token_seq, make_interleaved_seq, TestCheckInterleavedAudioVideo, test_non_interleaved_audio_then_video
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +14/-16 (30 lines); hunks: -1376,23 +1376,12 @@ def embed_input_ids(; -1403,6 +1392,12 @@ def embed_input_ids(; symbols: embed_input_ids, forward
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +7/-5 (12 lines); hunks: -1904,15 +1904,17 @@ def embed_input_ids(; symbols: embed_input_ids, forward
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen2_5_omni_embed.py
@@ -0,0 +1,358 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""
+Unit tests for Qwen2.5-Omni embed_input_ids to verify embeddings are
+correctly assigned to audio/image/video token positions.
+Regression test for: https://github.com/vllm-project/vllm/issues/34506
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -1376,23 +1376,12 @@ def embed_input_ids(
-        from .utils import _merge_multimodal_embeddings
-        inputs_embeds = self._embed_text_input_ids(
-            input_ids,
-            self.get_language_model().embed_input_ids,
-            is_multimodal=is_multimodal,
-            handle_oov_mm_token=handle_oov_mm_token,
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1904,15 +1904,17 @@ def embed_input_ids(
```

- 已读文件:
  - tests: `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` added +358/-0
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +14/-16; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +7/-5
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #35741 - [Bugfix] Fix missing sequence_lengths in qwen3_omni_moe_thinker

- 链接: https://github.com/vllm-project/vllm/pull/35741
- 状态/时间: merged / 2026-03-02
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35741 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `fa6a6be51978`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+17/-0，可读 patch 45 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix missing sequence_lengths in qwen3_omni_moe_thinker」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix] Fix missing sequence_lengths in qwen3_omni_moe_thinker」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +17/-0 (17 lines); hunks: -648,13 +648,15 @@ def forward(; -975,6 +977,20 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +17/-0 (17 lines); hunks: -648,13 +648,15 @@ def forward(; -975,6 +977,20 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -648,13 +648,15 @@ def forward(
+        sequence_lengths: torch.Tensor | None,  # Only used for FlashInfer CuDNN backend
+            sequence_lengths=sequence_lengths,
@@ -975,6 +977,20 @@ def forward(
+        # Recompute cu_seqlens in numpy from grid_thw to avoid GPU->CPU sync
+        grid_thw_np = grid_thw.cpu().numpy()
+        cu_seqlens_np = np.repeat(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +17/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35869 - [Bugfix] Add missing dynamic_arg_dims for Qwen3-ASR torch.compile

- 链接: https://github.com/vllm-project/vllm/pull/35869
- 状态/时间: merged / 2026-03-04
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35869 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr_realtime.py`；关联提交 `36bf2131816e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+0/-2，可读 patch 16 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Add missing dynamic_arg_dims for Qwen3-ASR torch.compile」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_asr_realtime.py`；技术摘要: 覆盖「[Bugfix] Add missing dynamic_arg_dims for Qwen3-ASR torch.compile」；主要实现面是 `vllm/model_executor/models/qwen3_asr_realtime.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr_realtime.py` modified +0/-2 (2 lines); hunks: -22,7 +22,6; -177,7 +176,6 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates, Qwen3ASRRealtimeGeneration，涉及 `_maybe_apply_prompt_updates, Qwen3ASRRealtimeGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr_realtime.py` modified +0/-2 (2 lines); hunks: -22,7 +22,6; -177,7 +176,6 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates, Qwen3ASRRealtimeGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr_realtime.py
@@ -22,7 +22,6 @@
-from vllm.compilation.decorators import support_torch_compile
@@ -177,7 +176,6 @@ def _maybe_apply_prompt_updates(
-@support_torch_compile
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr_realtime.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_asr_realtime.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35994 - [BUGFIX]Fix Qwen-Omni models audio max_token_per_item estimation error leading to encoder_cache_size is 0

- 链接: https://github.com/vllm-project/vllm/pull/35994
- 状态/时间: merged / 2026-03-05
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35994 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_audio.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `e998fa76b99a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+86/-0，可读 patch 107 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BUGFIX]Fix Qwen-Omni models audio max_token_per_item estimation error leading to encoder_cache_size is 0」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen2_audio.py`；技术摘要: 覆盖「[BUGFIX]Fix Qwen-Omni models audio max_token_per_item estimation error leading to encoder_cache_size is 0」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen2_audio.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +33/-0 (33 lines); hunks: -353,6 +353,39 @@ def get_target_channels(self) -> int:; symbols: get_target_channels, get_supported_mm_limits, get_mm_max_tokens_per_item, Qwen2_5OmniThinkerDummyInputsBuilder，涉及 `get_target_channels, get_supported_mm_limits, get_mm_max_tokens_per_item`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +33/-0 (33 lines); hunks: -1163,6 +1163,39 @@ def get_feature_extractor(self, **kwargs: object):; symbols: get_feature_extractor, get_supported_mm_limits, get_mm_max_tokens_per_item，涉及 `get_feature_extractor, get_supported_mm_limits, get_mm_max_tokens_per_item`；`vllm/model_executor/models/qwen2_audio.py` modified +20/-0 (20 lines); hunks: -179,6 +179,26 @@ def get_target_channels(self) -> int:; symbols: get_target_channels, get_supported_mm_limits, get_mm_max_tokens_per_item, Qwen2AudioDummyInputsBuilder，涉及 `get_target_channels, get_supported_mm_limits, get_mm_max_tokens_per_item`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +33/-0 (33 lines); hunks: -353,6 +353,39 @@ def get_target_channels(self) -> int:; symbols: get_target_channels, get_supported_mm_limits, get_mm_max_tokens_per_item, Qwen2_5OmniThinkerDummyInputsBuilder
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +33/-0 (33 lines); hunks: -1163,6 +1163,39 @@ def get_feature_extractor(self, **kwargs: object):; symbols: get_feature_extractor, get_supported_mm_limits, get_mm_max_tokens_per_item
  - `vllm/model_executor/models/qwen2_audio.py` modified +20/-0 (20 lines); hunks: -179,6 +179,26 @@ def get_target_channels(self) -> int:; symbols: get_target_channels, get_supported_mm_limits, get_mm_max_tokens_per_item, Qwen2AudioDummyInputsBuilder
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -353,6 +353,39 @@ def get_target_channels(self) -> int:
+    def get_mm_max_tokens_per_item(
+        self,
+        seq_len: int,
+        mm_counts: Mapping[str, int] | None = None,
+    ) -> Mapping[str, int] | None:
+        mm_counts = mm_counts or {}
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1163,6 +1163,39 @@ def get_feature_extractor(self, **kwargs: object):
+    def get_mm_max_tokens_per_item(
+        self,
+        seq_len: int,
+        mm_counts: Mapping[str, int] | None = None,
+    ) -> Mapping[str, int] | None:
+        mm_counts = mm_counts or {}
diff -- vllm/model_executor/models/qwen2_audio.py
@@ -179,6 +179,26 @@ def get_target_channels(self) -> int:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +33/-0; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +33/-0; `vllm/model_executor/models/qwen2_audio.py` modified +20/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen2_audio.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36108 - refactor funasr model.

- 链接: https://github.com/vllm-project/vllm/pull/36108
- 状态/时间: merged / 2026-03-05
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/36108 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `3ee68590c7fa`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+24/-57，可读 patch 184 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「refactor funasr model.」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「refactor funasr model.」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-1 (2 lines); hunks: -1794,7 +1794,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModal...; symbols: embed_multimodal，涉及 `embed_multimodal`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-1 (2 lines); hunks: -1794,7 +1794,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModal...; symbols: embed_multimodal
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1794,7 +1794,7 @@ def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
-        # tensor correspoending to a multimodal data item (image or video).
+        # tensor corresponding to a multimodal data item (image or video).
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/funasr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/transformers_utils/processors/funasr_processor.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36136 - [Bugfix] Fix Qwen3-VL timestamp mismatch when using num_frames without fps

- 链接: https://github.com/vllm-project/vllm/pull/36136
- 状态/时间: merged / 2026-03-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/36136 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `724759684cd9`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+116/-4，可读 patch 150 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen3-VL timestamp mismatch when using num_frames without fps」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen3-VL timestamp mismatch when using num_frames without fps」；主要实现面是 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/multimodal/processing/test_qwen3_vl.py` added +94/-0 (94 lines); hunks: -0,0 +1,94; symbols: _build_video_mm_data, test_processor_num_frames_timestamp，涉及 `_build_video_mm_data, test_processor_num_frames_timestamp`；`vllm/model_executor/models/qwen3_vl.py` modified +22/-4 (26 lines); hunks: -768,6 +768,7 @@ def _get_video_second_idx(; -782,11 +783,20 @@ def _get_video_second_idx(; symbols: _get_video_second_idx, _call_hf_processor, default，涉及 `_get_video_second_idx, _call_hf_processor, default`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen3_vl.py` added +94/-0 (94 lines); hunks: -0,0 +1,94; symbols: _build_video_mm_data, test_processor_num_frames_timestamp
  - `vllm/model_executor/models/qwen3_vl.py` modified +22/-4 (26 lines); hunks: -768,6 +768,7 @@ def _get_video_second_idx(; -782,11 +783,20 @@ def _get_video_second_idx(; symbols: _get_video_second_idx, _call_hf_processor, default
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen3_vl.py
@@ -0,0 +1,94 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Regression tests for Qwen3-VL processor.
+Covers the fix for num_frames-based timestamp calculation
+(issue vllm-project/vllm#35909).
+"""
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -768,6 +768,7 @@ def _get_video_second_idx(
+        sampled_num_frames: int | None = None,
@@ -782,11 +783,20 @@ def _get_video_second_idx(
-            # here video_fps is the fps of the sampled video, and
-            # metadata["fps"] refers to the fps of the original video.
-            sampled_fps = sampled_fps if sampled_fps else video_processor.fps
-            num_frames = int(total_num_frames / metadata["fps"] * sampled_fps)
```

- 已读文件:
  - tests: `tests/models/multimodal/processing/test_qwen3_vl.py` added +94/-0
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +22/-4
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36800 - [Bugfix] Fix Qwen2.5-omni/Qwen3-omni mm_processor cache for audio_in_video request

- 链接: https://github.com/vllm-project/vllm/pull/36800
- 状态/时间: merged / 2026-03-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/36800 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `abf61aaa8ef2`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+128/-12，可读 patch 169 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen2.5-omni/Qwen3-omni mm_processor cache for audio_in_video request」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen2.5-omni/Qwen3-omni mm_processor cache for audio_in_video request」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +11/-12 (23 lines); hunks: -80,8 +80,6; -609,6 +607,17 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates, get_replacement_qwen2_use_audio_in_video, _cached_apply_hf_processor, _apply_hf_processor_main，涉及 `_maybe_apply_prompt_updates, get_replacement_qwen2_use_audio_in_video, _cached_apply_hf_processor`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +11/-0 (11 lines); hunks: -1326,6 +1326,17 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates，涉及 `_maybe_apply_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +11/-12 (23 lines); hunks: -80,8 +80,6; -609,6 +607,17 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates, get_replacement_qwen2_use_audio_in_video, _cached_apply_hf_processor, _apply_hf_processor_main
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +11/-0 (11 lines); hunks: -1326,6 +1326,17 @@ def _maybe_apply_prompt_updates(; symbols: _maybe_apply_prompt_updates
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -80,8 +80,6 @@
-    ProcessorInputs,
-    TimingContext,
@@ -609,6 +607,17 @@ def _maybe_apply_prompt_updates(
+            # for mutilmodality cache
+            if any(item is None for item in mm_kwargs["video"]):
+                video_token_id = self.info.get_hf_config().video_token_id
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1326,6 +1326,17 @@ def _maybe_apply_prompt_updates(
+            # for mutilmodality cache
+            if any(item is None for item in mm_kwargs["video"]):
+                video_token_id = self.info.get_hf_config().video_token_id
+                audio_token_id = self.info.get_hf_config().audio_token_id
+                video_audio_item_num = sum(
+                    id in (video_token_id, audio_token_id) for id in prompt_ids
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +11/-12; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +11/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_audio_in_video.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37147 - [Bugfix] Fix Qwen2.5-Omni/Qwen3-Omni use_audio_in_video with multi-video inputs

- 链接: https://github.com/vllm-project/vllm/pull/37147
- 状态/时间: merged / 2026-03-16
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37147 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `912fbe9555f9`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+117/-17，可读 patch 187 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen2.5-Omni/Qwen3-Omni use_audio_in_video with multi-video inputs」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen2.5-Omni/Qwen3-Omni use_audio_in_video with multi-video inputs」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +1/-3 (4 lines); hunks: -774,9 +774,7 @@ def get_replacement_qwen2_vision(item_idx: int, modality: str):; symbols: get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video，涉及 `get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-3 (4 lines); hunks: -1489,9 +1489,7 @@ def get_replacement_qwen2_vision(item_idx: int, modality:...; symbols: get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video，涉及 `get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +1/-3 (4 lines); hunks: -774,9 +774,7 @@ def get_replacement_qwen2_vision(item_idx: int, modality: str):; symbols: get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-3 (4 lines); hunks: -1489,9 +1489,7 @@ def get_replacement_qwen2_vision(item_idx: int, modality:...; symbols: get_replacement_qwen2_vision, get_replacement_qwen2_use_audio_in_video
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -774,9 +774,7 @@ def get_replacement_qwen2_vision(item_idx: int, modality: str):
-            audio_num_features = audio_output_lengths[
-                audio_in_video_item_idx + item_idx
-            ]
+            audio_num_features = audio_output_lengths[audio_in_video_item_idx]
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1489,9 +1489,7 @@ def get_replacement_qwen2_vision(item_idx: int, modality: str):
-            audio_num_features = audio_output_lengths[
-                audio_in_video_item_idx + item_idx
-            ]
+            audio_num_features = audio_output_lengths[audio_in_video_item_idx]
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +1/-3; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-3
- 验证与风险: diff 自带测试面 `tests/entrypoints/openai/test_audio_in_video.py`, `tests/models/multimodal/processing/test_audio_in_video.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37183 - Remove unused EVS functions in qwen3_vl.py

- 链接: https://github.com/vllm-project/vllm/pull/37183
- 状态/时间: merged / 2026-03-16
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37183 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `43a73f853bac`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+0/-101，可读 patch 108 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Remove unused EVS functions in qwen3_vl.py」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「Remove unused EVS functions in qwen3_vl.py」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +0/-101 (101 lines); hunks: -1960,107 +1960,6 @@ def _iter_mm_grid_hw(; symbols: _iter_mm_grid_hw, _get_evs_mask_segments, _extract_frame_offsets_from_mask, _get_actual_frame_token_counts，涉及 `_iter_mm_grid_hw, _get_evs_mask_segments, _extract_frame_offsets_from_mask`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +0/-101 (101 lines); hunks: -1960,107 +1960,6 @@ def _iter_mm_grid_hw(; symbols: _iter_mm_grid_hw, _get_evs_mask_segments, _extract_frame_offsets_from_mask, _get_actual_frame_token_counts
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1960,107 +1960,6 @@ def _iter_mm_grid_hw(
-    def _get_evs_mask_segments(
-        self, mm_position: PlaceholderRange, expected_frames: int
-    ) -> list[torch.Tensor] | None:
-        """Extract contiguous segments from EVS is_embed mask.
-        The EVS (Efficient Video Sampling) mask marks which placeholder
-        positions should be filled with video embeddings. This method splits
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +0/-101
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37439 - [Bugfix] Fix incorrect use of merge_size in Qwen3-VL video timestamp calculation

- 链接: https://github.com/vllm-project/vllm/pull/37439
- 状态/时间: merged / 2026-03-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37439 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `738d0a281fab`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 18 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix incorrect use of merge_size in Qwen3-VL video timestamp calculation」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] Fix incorrect use of merge_size in Qwen3-VL video timestamp calculation」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +2/-2 (4 lines); hunks: -767,7 +767,7 @@ def _get_video_second_idx(; -806,7 +806,7 @@ def _get_video_second_idx(; symbols: _get_video_second_idx，涉及 `_get_video_second_idx`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +2/-2 (4 lines); hunks: -767,7 +767,7 @@ def _get_video_second_idx(; -806,7 +806,7 @@ def _get_video_second_idx(; symbols: _get_video_second_idx
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -767,7 +767,7 @@ def _get_video_second_idx(
-        merge_size = video_processor.merge_size
+        temporal_patch_size = video_processor.temporal_patch_size
@@ -806,7 +806,7 @@ def _get_video_second_idx(
-        timestamps = self._calculate_timestamps(indices, video_fps, merge_size)
+        timestamps = self._calculate_timestamps(indices, video_fps, temporal_patch_size)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35963 - [Feature] ViT Full CUDA Graph

- 链接: https://github.com/vllm-project/vllm/pull/35963
- 状态/时间: merged / 2026-03-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35963 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+1584/-31，可读 patch 1731 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feature] ViT Full CUDA Graph」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/interfaces.py`, `vllm/v1/worker/gpu/mm/encoder_cudagraph.py`；技术摘要: 覆盖「[Feature] ViT Full CUDA Graph」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/interfaces.py`, `vllm/v1/worker/gpu/mm/encoder_cudagraph.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +270/-30 (300 lines); hunks: -103,6 +103,7; -528,54 +529,120 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[...; symbols: fast_pos_embed_interpolate, forward, prepare_encoder_metadata, __init__，涉及 `fast_pos_embed_interpolate, forward, prepare_encoder_metadata`；`vllm/model_executor/models/interfaces.py` modified +141/-0 (141 lines); hunks: -13,6 +13,7; -46,6 +47,11; symbols: supports_xdrope, SupportsEncoderCudaGraph, get_encoder_cudagraph_config, get_encoder_cudagraph_budget_range，涉及 `supports_xdrope, SupportsEncoderCudaGraph, get_encoder_cudagraph_config`；`vllm/v1/worker/gpu/mm/encoder_cudagraph.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: BudgetGraphMetadata, EncoderCudaGraphManager, __init__, _generate_budgets，涉及 `BudgetGraphMetadata, EncoderCudaGraphManager, __init__`；`tests/v1/cudagraph/test_encoder_cudagraph.py` added +451/-0 (451 lines); hunks: -0,0 +1,451; symbols: _make_manager_with_budgets, TestGenerateBudgets, test_exact_powers_of_2, test_max_not_power_of_2，涉及 `_make_manager_with_budgets, TestGenerateBudgets, test_exact_powers_of_2`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +270/-30 (300 lines); hunks: -103,6 +103,7; -528,54 +529,120 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[...; symbols: fast_pos_embed_interpolate, forward, prepare_encoder_metadata, __init__
  - `vllm/model_executor/models/interfaces.py` modified +141/-0 (141 lines); hunks: -13,6 +13,7; -46,6 +47,11; symbols: supports_xdrope, SupportsEncoderCudaGraph, get_encoder_cudagraph_config, get_encoder_cudagraph_budget_range
  - `vllm/v1/worker/gpu/mm/encoder_cudagraph.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: BudgetGraphMetadata, EncoderCudaGraphManager, __init__, _generate_budgets
  - `tests/v1/cudagraph/test_encoder_cudagraph.py` added +451/-0 (451 lines); hunks: -0,0 +1,451; symbols: _make_manager_with_budgets, TestGenerateBudgets, test_exact_powers_of_2, test_max_not_power_of_2
  - `vllm/v1/worker/gpu/mm/encoder_cudagraph_defs.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: EncoderCudaGraphConfig, EncoderCudaGraphCaptureInputs, EncoderCudaGraphReplayBuffers
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -103,6 +103,7 @@
+    SupportsEncoderCudaGraph,
@@ -528,54 +529,120 @@ def fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> torch.Tensor:
-    def forward(
+    def prepare_encoder_metadata(
-        x: torch.Tensor,
-        grid_thw: torch.Tensor | list[list[int]],
diff -- vllm/model_executor/models/interfaces.py
@@ -13,6 +13,7 @@
+    Any,
@@ -46,6 +47,11 @@
+    from vllm.v1.worker.gpu.mm.encoder_cudagraph_defs import (
+        EncoderCudaGraphCaptureInputs,
+        EncoderCudaGraphConfig,
+        EncoderCudaGraphReplayBuffers,
diff -- vllm/v1/worker/gpu/mm/encoder_cudagraph.py
@@ -0,0 +1,576 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +270/-30; `vllm/model_executor/models/interfaces.py` modified +141/-0; `vllm/v1/worker/gpu/mm/encoder_cudagraph.py` added +576/-0; `vllm/v1/worker/gpu/mm/encoder_cudagraph_defs.py` added +66/-0; `vllm/v1/worker/gpu_model_runner.py` modified +48/-1; `vllm/config/compilation.py` modified +32/-0
  - tests: `tests/v1/cudagraph/test_encoder_cudagraph.py` added +451/-0
- 验证与风险: diff 自带测试面 `tests/v1/cudagraph/test_encoder_cudagraph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37247 - [Model] Implement LoRA support for Qwen3ASRForConditionalGeneration

- 链接: https://github.com/vllm-project/vllm/pull/37247
- 状态/时间: merged / 2026-04-10
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37247 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `8d0f908b98cd`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+63/-5，可读 patch 126 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Implement LoRA support for Qwen3ASRForConditionalGeneration」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Model] Implement LoRA support for Qwen3ASRForConditionalGeneration」；主要实现面是 `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr.py` modified +26/-0 (26 lines); hunks: -37,6 +37,7; -266,7 +267,21 @@ class Qwen3ASRForConditionalGeneration(; symbols: Qwen3ASRForConditionalGeneration, get_mm_mapping, get_num_mm_encoder_tokens, get_speech_to_text_config，涉及 `Qwen3ASRForConditionalGeneration, get_mm_mapping, get_num_mm_encoder_tokens`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +22/-3 (25 lines); hunks: -57,6 +57,7; -357,7 +358,13 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr.py` modified +26/-0 (26 lines); hunks: -37,6 +37,7; -266,7 +267,21 @@ class Qwen3ASRForConditionalGeneration(; symbols: Qwen3ASRForConditionalGeneration, get_mm_mapping, get_num_mm_encoder_tokens, get_speech_to_text_config
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +22/-3 (25 lines); hunks: -57,6 +57,7; -357,7 +358,13 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -37,6 +37,7 @@
+    SupportsLoRA,
@@ -266,7 +267,21 @@ class Qwen3ASRForConditionalGeneration(
+    SupportsLoRA,
+    # LoRA support
+    packed_modules_mapping = {
+        "qkv_proj": [
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -57,6 +57,7 @@
+    ReplicatedLinear,
@@ -357,7 +358,13 @@ def __init__(
-        self.conv_out = nn.Linear(conv_out_dim, config.d_model, bias=False)
+        self.conv_out = ReplicatedLinear(
+            conv_out_dim,
+            config.d_model,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr.py` modified +26/-0; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +22/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/v1/worker/gpu_model_runner.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38061 - [MM][Perf][CG] Support ViT full CUDA graph for Qwen3-VL video inference

- 链接: https://github.com/vllm-project/vllm/pull/38061
- 状态/时间: merged / 2026-04-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38061 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `80118853f42a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+583/-68，可读 patch 1042 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM][Perf][CG] Support ViT full CUDA graph for Qwen3-VL video inference」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[MM][Perf][CG] Support ViT full CUDA graph for Qwen3-VL video inference」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +138/-42 (180 lines); hunks: -99,6 +99,7; -689,6 +690,7 @@ def prepare_encoder_metadata(; symbols: prepare_encoder_metadata, get_encoder_cudagraph_config，涉及 `prepare_encoder_metadata, get_encoder_cudagraph_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +138/-42 (180 lines); hunks: -99,6 +99,7; -689,6 +690,7 @@ def prepare_encoder_metadata(; symbols: prepare_encoder_metadata, get_encoder_cudagraph_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -99,6 +99,7 @@
+from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphReplayBuffers
@@ -689,6 +690,7 @@ def prepare_encoder_metadata(
+        max_frames_per_batch: int | None = None,
@@ -701,6 +703,10 @@ def prepare_encoder_metadata(
+            max_frames_per_batch: If set, overrides max_batch_size for
+                cu_seqlens padding. For video inputs each item contributes
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +138/-42
- 验证与风险: diff 自带测试面 `tests/v1/cudagraph/test_encoder_cudagraph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40160 - [Bugfix] Fix k_proj's bias for GLM-ASR

- 链接: https://github.com/vllm-project/vllm/pull/40160
- 状态/时间: merged / 2026-04-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/40160 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/glmasr.py`；关联提交 `aeee7ef93910`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-1，可读 patch 18 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix k_proj's bias for GLM-ASR」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/glmasr.py`；技术摘要: 覆盖「[Bugfix] Fix k_proj's bias for GLM-ASR」；主要实现面是 `vllm/model_executor/models/glmasr.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/glmasr.py` modified +3/-1 (4 lines); hunks: -66,7 +66,7; -499,6 +499,8 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: GlmAsrEncoderRotaryEmbedding, load_weights，涉及 `GlmAsrEncoderRotaryEmbedding, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/glmasr.py` modified +3/-1 (4 lines); hunks: -66,7 +66,7; -499,6 +499,8 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: GlmAsrEncoderRotaryEmbedding, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/glmasr.py
@@ -66,7 +66,7 @@
-from .whisper import ISO639_1_SUPPORTED_LANGS
+from .whisper import ISO639_1_SUPPORTED_LANGS, _create_fake_bias_for_k_proj
@@ -499,6 +499,8 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+        weights = _create_fake_bias_for_k_proj(weights, ".k_proj.weight")
```

- 已读文件:
  - runtime: `vllm/model_executor/models/glmasr.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/glmasr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36464 - [Examples] Resettle generate examples.

- 链接: https://github.com/vllm-project/vllm/pull/36464
- 状态/时间: merged / 2026-04-27
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 36 个文件，+46/-50，可读 patch 267 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Examples] Resettle generate examples.」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `docs/features/multimodal_inputs.md`, `examples/generate/multimodal/qwen2_5_omni/README.md`, `docs/features/reasoning_outputs.md`；技术摘要: 覆盖「[Examples] Resettle generate examples.」；主要实现面是 `docs/features/multimodal_inputs.md`, `examples/generate/multimodal/qwen2_5_omni/README.md`, `docs/features/reasoning_outputs.md`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/features/multimodal_inputs.md` modified +7/-7 (14 lines); hunks: -68,7 +68,7 @@ You can pass a single image to the `'image'` field of the mult...; -101,7 +101,7 @@ To substitute multiple images inside the same text prompt, y...；`examples/generate/multimodal/qwen2_5_omni/README.md` renamed +6/-6 (12 lines); hunks: -6,15 +6,15 @@ This folder provides several example scripts on how to inferen...; -24,16 +24,16 @@ You can also test Qwen2.5-Omni on a single modality:；`docs/features/reasoning_outputs.md` modified +1/-1 (2 lines); hunks: -202,7 +202,7 @@ The reasoning content is also available when both tool calli...；`examples/generate/multimodal/vision_language_offline.py` renamed +1/-1 (2 lines); hunks: -1402,7 +1402,7 @@ def run_mantis(questions: list[str], modality: str) -> Mod...; symbols: run_mantis, run_minicpmv_base，涉及 `run_mantis, run_minicpmv_base`。
- 代码 diff 细节:
  - `docs/features/multimodal_inputs.md` modified +7/-7 (14 lines); hunks: -68,7 +68,7 @@ You can pass a single image to the `'image'` field of the mult...; -101,7 +101,7 @@ To substitute multiple images inside the same text prompt, y...
  - `examples/generate/multimodal/qwen2_5_omni/README.md` renamed +6/-6 (12 lines); hunks: -6,15 +6,15 @@ This folder provides several example scripts on how to inferen...; -24,16 +24,16 @@ You can also test Qwen2.5-Omni on a single modality:
  - `docs/features/reasoning_outputs.md` modified +1/-1 (2 lines); hunks: -202,7 +202,7 @@ The reasoning content is also available when both tool calli...
  - `examples/generate/multimodal/vision_language_offline.py` renamed +1/-1 (2 lines); hunks: -1402,7 +1402,7 @@ def run_mantis(questions: list[str], modality: str) -> Mod...; symbols: run_mantis, run_minicpmv_base
  - `examples/generate/multimodal/audio_language_offline.py` renamed +0/-0 (0 lines)
- 关键代码摘录:

```diff
diff -- docs/features/multimodal_inputs.md
@@ -68,7 +68,7 @@ You can pass a single image to the `'image'` field of the multi-modal dictionary
-Full example: [examples/offline_inference/vision_language.py](../../examples/offline_inference/vision_language.py)
+Full example: [examples/generate/multimodal/vision_language_offline.py](../../examples/generate/multimodal/vision_language_offline.py)
@@ -101,7 +101,7 @@ To substitute multiple images inside the same text prompt, you can pass in a lis
-Full example: [examples/offline_inference/vision_language_multi_image.py](../../examples/offline_inference/vision_language_multi_image.py)
+Full example: [examples/generate/multimodal/vision_language_multi_image_offline.py](../../examples/generate/multimodal/vision_language_multi_image_offline.py)
@@ -287,13 +287,13 @@ Instead of NumPy arrays, you can also pass `'torch.Tensor'` instances, as shown
diff -- examples/generate/multimodal/qwen2_5_omni/README.md
@@ -6,15 +6,15 @@ This folder provides several example scripts on how to inference Qwen2.5-Omni of
-python examples/offline_inference/qwen2_5_omni/only_thinker.py \
+python examples/generate/multimodal/qwen2_5_omni/only_thinker.py \
-python examples/offline_inference/qwen2_5_omni/only_thinker.py \
+python examples/generate/multimodal/qwen2_5_omni/only_thinker.py \
-python examples/offline_inference/qwen2_5_omni/only_thinker.py \
+python examples/generate/multimodal/qwen2_5_omni/only_thinker.py \
diff -- docs/features/reasoning_outputs.md
@@ -202,7 +202,7 @@ The reasoning content is also available when both tool calling and the reasoning
```

- 已读文件:
  - docs: `docs/features/multimodal_inputs.md` modified +7/-7; `examples/generate/multimodal/qwen2_5_omni/README.md` renamed +6/-6; `docs/features/reasoning_outputs.md` modified +1/-1; `examples/generate/multimodal/vision_language_offline.py` renamed +1/-1; `examples/generate/multimodal/audio_language_offline.py` renamed +0/-0; `examples/generate/multimodal/encoder_decoder_multimodal_offline.py` renamed +0/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/features/multimodal_inputs.md`, `docs/features/reasoning_outputs.md`, `docs/serving/openai_compatible_server.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38065 - [Perf] FP8 FlashInfer Attn for ViT

- 链接: https://github.com/vllm-project/vllm/pull/38065
- 状态/时间: merged / 2026-04-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38065 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 18 个文件，+1830/-50，可读 patch 2151 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Perf] FP8 FlashInfer Attn for ViT」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/layers/attention/mm_encoder_attention.py`, `vllm/model_executor/models/vision.py`, `vllm/config/multimodal.py`；技术摘要: 覆盖「[Perf] FP8 FlashInfer Attn for ViT」；主要实现面是 `vllm/model_executor/layers/attention/mm_encoder_attention.py`, `vllm/model_executor/models/vision.py`, `vllm/config/multimodal.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/layers/attention/mm_encoder_attention.py` modified +336/-15 (351 lines); hunks: -1,13 +1,32; -20,6 +39,108; symbols: _load_fp8_scales_file, _maybe_save_fp8_scales, maybe_recompute_cu_seqlens, __init__，涉及 `_load_fp8_scales_file, _maybe_save_fp8_scales, maybe_recompute_cu_seqlens`；`vllm/model_executor/models/vision.py` modified +32/-28 (60 lines); hunks: -10,14 +10,15; -102,45 +103,48 @@ def get_vit_attn_backend(; symbols: get_vit_attn_backend, get_multimodal_config, get_fp8_padded_hidden_size, is_vit_use_data_parallel，涉及 `get_vit_attn_backend, get_multimodal_config, get_fp8_padded_hidden_size`；`vllm/config/multimodal.py` modified +51/-0 (51 lines); hunks: -2,6 +2,7; -158,6 +159,24 @@ class MultiModalConfig:; symbols: MultiModalConfig, _validate_multimodal_config, compute_hash，涉及 `MultiModalConfig, _validate_multimodal_config, compute_hash`；`tests/config/test_multimodal_config.py` modified +18/-0 (18 lines); hunks: -41,3 +41,21 @@ def test_language_model_only_affects_model_hash():; symbols: test_language_model_only_affects_model_hash, test_mm_encoder_fp8_scale_path_requires_fp8, test_mm_encoder_attn_dtype_hash_updates，涉及 `test_language_model_only_affects_model_hash, test_mm_encoder_fp8_scale_path_requires_fp8, test_mm_encoder_attn_dtype_hash_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/layers/attention/mm_encoder_attention.py` modified +336/-15 (351 lines); hunks: -1,13 +1,32; -20,6 +39,108; symbols: _load_fp8_scales_file, _maybe_save_fp8_scales, maybe_recompute_cu_seqlens, __init__
  - `vllm/model_executor/models/vision.py` modified +32/-28 (60 lines); hunks: -10,14 +10,15; -102,45 +103,48 @@ def get_vit_attn_backend(; symbols: get_vit_attn_backend, get_multimodal_config, get_fp8_padded_hidden_size, is_vit_use_data_parallel
  - `vllm/config/multimodal.py` modified +51/-0 (51 lines); hunks: -2,6 +2,7; -158,6 +159,24 @@ class MultiModalConfig:; symbols: MultiModalConfig, _validate_multimodal_config, compute_hash
  - `tests/config/test_multimodal_config.py` modified +18/-0 (18 lines); hunks: -41,3 +41,21 @@ def test_language_model_only_affects_model_hash():; symbols: test_language_model_only_affects_model_hash, test_mm_encoder_fp8_scale_path_requires_fp8, test_mm_encoder_attn_dtype_hash_updates
  - `vllm/model_executor/model_loader/utils.py` modified +9/-5 (14 lines); hunks: -15,7 +15,11; -106,12 +110,12 @@ def process_weights_after_loading(; symbols: process_weights_after_loading
- 关键代码摘录:

```diff
diff -- vllm/model_executor/layers/attention/mm_encoder_attention.py
@@ -1,13 +1,32 @@
+import functools
+import json
+from vllm.config import MultiModalConfig
+from vllm.kernels.triton.qkv_padded_fp8_quant import (
+    quantize_fp8_maybe_pad_head_dim,
+)
diff -- vllm/model_executor/models/vision.py
@@ -10,14 +10,15 @@
-from vllm.config import MultiModalConfig, VllmConfig, get_current_vllm_config
+from vllm.config import MultiModalConfig, get_current_vllm_config_or_none
+from vllm.utils.math_utils import round_up
@@ -102,45 +103,48 @@ def get_vit_attn_backend(
-    try:
-        vllm_config: VllmConfig = get_current_vllm_config()
diff -- vllm/config/multimodal.py
@@ -2,6 +2,7 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/layers/attention/mm_encoder_attention.py` modified +336/-15; `vllm/model_executor/models/vision.py` modified +32/-28; `vllm/config/multimodal.py` modified +51/-0; `vllm/model_executor/model_loader/utils.py` modified +9/-5; `vllm/model_executor/models/qwen3_vl.py` modified +9/-0
  - tests: `tests/config/test_multimodal_config.py` modified +18/-0; `tests/kernels/core/test_vit_fp8_attn.py` added +279/-0
  - other: `benchmarks/kernels/benchmark_vit_fp8_attn.py` added +324/-0
- 验证与风险: diff 自带测试面 `tests/config/test_multimodal_config.py`, `tests/kernels/core/test_vit_fp8_attn.py`, `tests/kernels/core/test_vit_fp8_quant.py`, `tests/kernels/core/test_vit_fp8_scaling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40932 - [Bugfix] Remove invalid deepstack boundary check for Qwen3-VL

- 链接: https://github.com/vllm-project/vllm/pull/40932
- 状态/时间: merged / 2026-04-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/40932 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `22631f80a01a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+0/-22，可读 patch 50 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Remove invalid deepstack boundary check for Qwen3-VL」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] Remove invalid deepstack boundary check for Qwen3-VL」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-11 (11 lines); hunks: -1778,11 +1778,6 @@ def _get_deepstack_input_embeds(; -1824,12 +1819,6 @@ def _clear_deepstack_input_embeds(self, num_tokens: int)...; symbols: _get_deepstack_input_embeds, _clear_deepstack_input_embeds，涉及 `_get_deepstack_input_embeds, _clear_deepstack_input_embeds`；`vllm/model_executor/models/qwen3_vl.py` modified +0/-11 (11 lines); hunks: -1707,11 +1707,6 @@ def _get_deepstack_input_embeds(; -1753,12 +1748,6 @@ def _clear_deepstack_input_embeds(self, num_tokens: int)...; symbols: _get_deepstack_input_embeds, _clear_deepstack_input_embeds，涉及 `_get_deepstack_input_embeds, _clear_deepstack_input_embeds`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-11 (11 lines); hunks: -1778,11 +1778,6 @@ def _get_deepstack_input_embeds(; -1824,12 +1819,6 @@ def _clear_deepstack_input_embeds(self, num_tokens: int)...; symbols: _get_deepstack_input_embeds, _clear_deepstack_input_embeds
  - `vllm/model_executor/models/qwen3_vl.py` modified +0/-11 (11 lines); hunks: -1707,11 +1707,6 @@ def _get_deepstack_input_embeds(; -1753,12 +1748,6 @@ def _clear_deepstack_input_embeds(self, num_tokens: int)...; symbols: _get_deepstack_input_embeds, _clear_deepstack_input_embeds
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1778,11 +1778,6 @@ def _get_deepstack_input_embeds(
-        if num_tokens > self.deepstack_input_embeds_num_tokens:
-            raise ValueError(
-                "Requested more deepstack tokens than available in buffer: "
-                f"{num_tokens=} > {self.deepstack_input_embeds_num_tokens=}"
-            )
@@ -1824,12 +1819,6 @@ def _clear_deepstack_input_embeds(self, num_tokens: int) -> None:
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1707,11 +1707,6 @@ def _get_deepstack_input_embeds(
-        if num_tokens > self.deepstack_input_embeds_num_tokens:
-            raise ValueError(
-                "Requested more deepstack tokens than available in buffer: "
-                f"{num_tokens=} > {self.deepstack_input_embeds_num_tokens=}"
-            )
@@ -1753,12 +1748,6 @@ def _clear_deepstack_input_embeds(self, num_tokens: int) -> None:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-11; `vllm/model_executor/models/qwen3_vl.py` modified +0/-11
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40967 - [Model] Add MiMo-V2.5 support

- 链接: https://github.com/vllm-project/vllm/pull/40967
- 状态/时间: merged / 2026-04-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/40967 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 16 个文件，+4737/-5，可读 patch 4920 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Add MiMo-V2.5 support」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/mimo_v2_omni.py`, `vllm/model_executor/models/mimo_audio.py`, `vllm/transformers_utils/processors/mimo_v2_omni.py`；技术摘要: 覆盖「[Model] Add MiMo-V2.5 support」；主要实现面是 `vllm/model_executor/models/mimo_v2_omni.py`, `vllm/model_executor/models/mimo_audio.py`, `vllm/transformers_utils/processors/mimo_v2_omni.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/mimo_v2_omni.py` added +1488/-0 (1488 lines); hunks: -0,0 +1,1488; symbols: MiMoVisionMLP, MiMoVisionPatchEmbed, MiMoVisionPatchMerger, __init__，涉及 `MiMoVisionMLP, MiMoVisionPatchEmbed, MiMoVisionPatchMerger`；`vllm/model_executor/models/mimo_audio.py` added +1389/-0 (1389 lines); hunks: -0,0 +1,1389; symbols: _vq_default, _ema_inplace, _laplace_smoothing, _uniform_init，涉及 `_vq_default, _ema_inplace, _laplace_smoothing`；`vllm/transformers_utils/processors/mimo_v2_omni.py` added +1285/-0 (1285 lines); hunks: -0,0 +1,1285; symbols: ImageInput, VideoInput, AudioInput, VideoAudioInput，涉及 `ImageInput, VideoInput, AudioInput`；`vllm/model_executor/models/mimo_v2_mtp.py` added +373/-0 (373 lines); hunks: -0,0 +1,373; symbols: MiMoV2MTPLayer, __init__, forward, _MiMoV2MTPLayers，涉及 `MiMoV2MTPLayer, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/mimo_v2_omni.py` added +1488/-0 (1488 lines); hunks: -0,0 +1,1488; symbols: MiMoVisionMLP, MiMoVisionPatchEmbed, MiMoVisionPatchMerger, __init__
  - `vllm/model_executor/models/mimo_audio.py` added +1389/-0 (1389 lines); hunks: -0,0 +1,1389; symbols: _vq_default, _ema_inplace, _laplace_smoothing, _uniform_init
  - `vllm/transformers_utils/processors/mimo_v2_omni.py` added +1285/-0 (1285 lines); hunks: -0,0 +1,1285; symbols: ImageInput, VideoInput, AudioInput, VideoAudioInput
  - `vllm/model_executor/models/mimo_v2_mtp.py` added +373/-0 (373 lines); hunks: -0,0 +1,373; symbols: MiMoV2MTPLayer, __init__, forward, _MiMoV2MTPLayers
  - `vllm/transformers_utils/configs/mimo_v2_omni.py` added +65/-0 (65 lines); hunks: -0,0 +1,65; symbols: Mimo_VLVisionConfig, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/mimo_v2_omni.py
@@ -0,0 +1,1488 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import math
+from collections.abc import Callable, Iterable, Mapping, Sequence
+from functools import partial
+from typing import Any
diff -- vllm/model_executor/models/mimo_audio.py
@@ -0,0 +1,1389 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MiMo audio: tokenizer, encoding utilities, and audio encoder.
+Ported from SGLang's mimo_audio.py.
+Audio tokenizer adapted from https://github.com/XiaomiMiMo/MiMo-Audio-Tokenizer.git
+"""
diff -- vllm/transformers_utils/processors/mimo_v2_omni.py
@@ -0,0 +1,1285 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/mimo_v2_omni.py` added +1488/-0; `vllm/model_executor/models/mimo_audio.py` added +1389/-0; `vllm/transformers_utils/processors/mimo_v2_omni.py` added +1285/-0; `vllm/model_executor/models/mimo_v2_mtp.py` added +373/-0; `vllm/transformers_utils/configs/mimo_v2_omni.py` added +65/-0; `vllm/model_executor/models/mimo_v2.py` renamed +22/-2
  - tests: `tests/models/registry.py` modified +18/-0
- 验证与风险: diff 自带测试面 `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40830 - [MM][CG] Support ViT CG for Qwen2.5-VL

- 链接: https://github.com/vllm-project/vllm/pull/40830
- 状态/时间: merged / 2026-05-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `964a4bc2a57a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+539/-22，可读 patch 669 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM][CG] Support ViT CG for Qwen2.5-VL」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py`；技术摘要: 覆盖「[MM][CG] Support ViT CG for Qwen2.5-VL」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +429/-21 (450 lines); hunks: -85,11 +85,13; -771,22 +773,54 @@ def invert_permutation(perm: torch.Tensor) -> torch.Tensor:; symbols: invert_permutation, forward, prepare_encoder_metadata，涉及 `invert_permutation, forward, prepare_encoder_metadata`；`tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +95/-0 (95 lines); hunks: -3,6 +3,7; -11,6 +12,7; symbols: qwen2_5_vl_chat_template, _window_attention_regression_image, _encoder_cudagraph_config, test_qwen2_5_vl_evs_batched_videos，涉及 `qwen2_5_vl_chat_template, _window_attention_regression_image, _encoder_cudagraph_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +429/-21 (450 lines); hunks: -85,11 +85,13; -771,22 +773,54 @@ def invert_permutation(perm: torch.Tensor) -> torch.Tensor:; symbols: invert_permutation, forward, prepare_encoder_metadata
  - `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +95/-0 (95 lines); hunks: -3,6 +3,7; -11,6 +12,7; symbols: qwen2_5_vl_chat_template, _window_attention_regression_image, _encoder_cudagraph_config, test_qwen2_5_vl_evs_batched_videos
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -85,11 +85,13 @@
+from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphReplayBuffers
+    SupportsEncoderCudaGraph,
@@ -771,22 +773,54 @@ def invert_permutation(perm: torch.Tensor) -> torch.Tensor:
-    def forward(
+    def prepare_encoder_metadata(
-        x: torch.Tensor,
diff -- tests/models/multimodal/generation/test_qwen2_5_vl.py
@@ -3,6 +3,7 @@
+from vllm.assets.image import ImageAsset
@@ -11,6 +12,7 @@
+IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
@@ -28,6 +30,25 @@ def qwen2_5_vl_chat_template(*query):
+WINDOW_ATTN_IMAGE_PROMPT = qwen2_5_vl_chat_template(
+    IMAGE_PLACEHOLDER,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +429/-21
  - tests: `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +95/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/generation/test_qwen2_5_vl.py`, `tests/models/multimodal/generation/test_vit_cudagraph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41736 - [MM][CG] Support ViT CG for Qwen2-VL

- 链接: https://github.com/vllm-project/vllm/pull/41736
- 状态/时间: merged / 2026-05-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_vl.py`；关联提交 `b3c69595a63f`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+315/-21，可读 patch 415 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM][CG] Support ViT CG for Qwen2-VL」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen2_vl.py`；技术摘要: 覆盖「[MM][CG] Support ViT CG for Qwen2-VL」；主要实现面是 `vllm/model_executor/models/qwen2_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_vl.py` modified +300/-20 (320 lines); hunks: -89,9 +89,11; -646,38 +648,84 @@ def compute_attn_mask_seqlen(self, cu_seqlens: torch.Tenso...; symbols: compute_attn_mask_seqlen, prepare_encoder_metadata, forward, _get_mm_fields_config，涉及 `compute_attn_mask_seqlen, prepare_encoder_metadata, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_vl.py` modified +300/-20 (320 lines); hunks: -89,9 +89,11; -646,38 +648,84 @@ def compute_attn_mask_seqlen(self, cu_seqlens: torch.Tenso...; symbols: compute_attn_mask_seqlen, prepare_encoder_metadata, forward, _get_mm_fields_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -89,9 +89,11 @@
+from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphReplayBuffers
+    SupportsEncoderCudaGraph,
@@ -646,38 +648,84 @@ def compute_attn_mask_seqlen(self, cu_seqlens: torch.Tensor) -> int | None:
+    def prepare_encoder_metadata(
+        self,
+        grid_thw: list[list[int]],
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +300/-20
- 验证与风险: diff 自带测试面 `tests/models/multimodal/generation/test_vit_cudagraph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42394 - [Bugfix][Qwen3-VL] Fix pipeline-parallel deepstack initialization

- 链接: https://github.com/vllm-project/vllm/pull/42394
- 状态/时间: merged / 2026-05-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42394 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `cee6751e5483`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 18 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][Qwen3-VL] Fix pipeline-parallel deepstack initialization」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；技术摘要: 覆盖「[Bugfix][Qwen3-VL] Fix pipeline-parallel deepstack initialization」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +1/-1 (2 lines); hunks: -1697,7 +1697,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-1 (2 lines); hunks: -454,7 +454,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +1/-1 (2 lines); hunks: -1697,7 +1697,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-1 (2 lines); hunks: -454,7 +454,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1697,7 +1697,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
-            assert self.language_model.start_layer >= len(
+            assert self.language_model.model.start_layer >= len(
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -454,7 +454,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            assert self.language_model.start_layer >= len(
+            assert self.language_model.model.start_layer >= len(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +1/-1; `vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38040 - [Fix] Misc Fixes in ViT CUDA Graph

- 链接: https://github.com/vllm-project/vllm/pull/38040
- 状态/时间: merged / 2026-05-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38040 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+242/-21，可读 patch 309 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Fix] Misc Fixes in ViT CUDA Graph」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `tests/v1/cudagraph/test_encoder_cudagraph.py`, `vllm/v1/worker/encoder_cudagraph.py`；技术摘要: 覆盖「[Fix] Misc Fixes in ViT CUDA Graph」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `tests/v1/cudagraph/test_encoder_cudagraph.py`, `vllm/v1/worker/encoder_cudagraph.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +10/-9 (19 lines); hunks: -1768,14 +1768,12 @@ def get_encoder_cudagraph_config(self):; -1923,7 +1921,10 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: get_encoder_cudagraph_config, prepare_encoder_cudagraph_capture_inputs，涉及 `get_encoder_cudagraph_config, prepare_encoder_cudagraph_capture_inputs`；`tests/v1/cudagraph/test_encoder_cudagraph.py` modified +172/-0 (172 lines); hunks: -32,6 +32,68; -760,3 +822,113 @@ def test_image_and_video_share_manager(self):; symbols: _MockCompilationConfig, __init__, _MockMultimodalConfig, get_limit_per_prompt，涉及 `_MockCompilationConfig, __init__, _MockMultimodalConfig`；`vllm/v1/worker/encoder_cudagraph.py` modified +52/-12 (64 lines); hunks: -72,25 +72,65 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/config/compilation.py` modified +8/-0 (8 lines); hunks: -1005,6 +1005,14 @@ def __post_init__(self) -> None:; symbols: __post_init__，涉及 `__post_init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +10/-9 (19 lines); hunks: -1768,14 +1768,12 @@ def get_encoder_cudagraph_config(self):; -1923,7 +1921,10 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: get_encoder_cudagraph_config, prepare_encoder_cudagraph_capture_inputs
  - `tests/v1/cudagraph/test_encoder_cudagraph.py` modified +172/-0 (172 lines); hunks: -32,6 +32,68; -760,3 +822,113 @@ def test_image_and_video_share_manager(self):; symbols: _MockCompilationConfig, __init__, _MockMultimodalConfig, get_limit_per_prompt
  - `vllm/v1/worker/encoder_cudagraph.py` modified +52/-12 (64 lines); hunks: -72,25 +72,65 @@ def __init__(; symbols: __init__
  - `vllm/config/compilation.py` modified +8/-0 (8 lines); hunks: -1005,6 +1005,14 @@ def __post_init__(self) -> None:; symbols: __post_init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1768,14 +1768,12 @@ def get_encoder_cudagraph_config(self):
-        modalities = ["image"]
-        # NOTE: When EVS (Efficient Video Sampling) pruning is enabled, the number
-        # of tokens becomes data-dependent (i.e., the retained tokens are
-        # dynamically selected based on inter-frame differences) and therefore
-        # cannot be captured by CUDA Graphs. As a result, video CUDA Graphs are
-        # only enabled when EVS is disabled.
diff -- tests/v1/cudagraph/test_encoder_cudagraph.py
@@ -32,6 +32,68 @@
+class _MockCompilationConfig:
+    """Minimal mock for VllmConfig.compilation_config."""
+    def __init__(
+        self,
+        token_budgets: list[int] | None = None,
+        max_mm_items: int = 0,
diff -- vllm/v1/worker/encoder_cudagraph.py
@@ -72,25 +72,65 @@ def __init__(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +10/-9; `vllm/v1/worker/encoder_cudagraph.py` modified +52/-12; `vllm/config/compilation.py` modified +8/-0
  - tests: `tests/v1/cudagraph/test_encoder_cudagraph.py` modified +172/-0
- 验证与风险: diff 自带测试面 `tests/v1/cudagraph/test_encoder_cudagraph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42412 - [Feature] Add instruction support for score/rerank chat templates

- 链接: https://github.com/vllm-project/vllm/pull/42412
- 状态/时间: merged / 2026-05-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42412 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+182/-12，可读 patch 285 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feature] Add instruction support for score/rerank chat templates」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py`, `vllm/entrypoints/pooling/scoring/protocol.py`, `vllm/entrypoints/pooling/scoring/io_processor.py`；技术摘要: 覆盖「[Feature] Add instruction support for score/rerank chat templates」；主要实现面是 `tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py`, `vllm/entrypoints/pooling/scoring/protocol.py`, `vllm/entrypoints/pooling/scoring/io_processor.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py` modified +132/-0 (132 lines); hunks: -377,3 +377,135 @@ async def test_score_api_queries_list_documents_list(; symbols: test_score_api_queries_list_documents_list, test_score_api_instruction_field, test_rerank_api_instruction_field, test_rerank_api_instruction_field_matches_chat_template_kwargs，涉及 `test_score_api_queries_list_documents_list, test_score_api_instruction_field, test_rerank_api_instruction_field`；`vllm/entrypoints/pooling/scoring/protocol.py` modified +31/-2 (33 lines); hunks: -1,9 +1,9; -35,8 +35,37 @@ class ScoringRequestMixin(PoolingBasicRequestMixin, ClassifyR...; symbols: ScoringRequestMixin, _merge_instruction_into_kwargs, build_tok_params，涉及 `ScoringRequestMixin, _merge_instruction_into_kwargs, build_tok_params`；`vllm/entrypoints/pooling/scoring/io_processor.py` modified +17/-2 (19 lines); hunks: -157,7 +157,7 @@ def pre_process_online(self, ctx: ScoringServeContext):; -384,7 +384,7 @@ def pre_process_online(self, ctx: ScoringServeContext):; symbols: pre_process_online, pre_process_offline, _pre_process, get_score_prompt，涉及 `pre_process_online, pre_process_offline, _pre_process`；`examples/pooling/score/template/qwen3_vl_reranker.jinja` modified +1/-7 (8 lines); hunks: -1,13 +1,7。
- 代码 diff 细节:
  - `tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py` modified +132/-0 (132 lines); hunks: -377,3 +377,135 @@ async def test_score_api_queries_list_documents_list(; symbols: test_score_api_queries_list_documents_list, test_score_api_instruction_field, test_rerank_api_instruction_field, test_rerank_api_instruction_field_matches_chat_template_kwargs
  - `vllm/entrypoints/pooling/scoring/protocol.py` modified +31/-2 (33 lines); hunks: -1,9 +1,9; -35,8 +35,37 @@ class ScoringRequestMixin(PoolingBasicRequestMixin, ClassifyR...; symbols: ScoringRequestMixin, _merge_instruction_into_kwargs, build_tok_params
  - `vllm/entrypoints/pooling/scoring/io_processor.py` modified +17/-2 (19 lines); hunks: -157,7 +157,7 @@ def pre_process_online(self, ctx: ScoringServeContext):; -384,7 +384,7 @@ def pre_process_online(self, ctx: ScoringServeContext):; symbols: pre_process_online, pre_process_offline, _pre_process, get_score_prompt
  - `examples/pooling/score/template/qwen3_vl_reranker.jinja` modified +1/-7 (8 lines); hunks: -1,13 +1,7
  - `examples/pooling/score/template/qwen3_reranker.jinja` modified +1/-1 (2 lines); hunks: -1,7 +1,7
- 关键代码摘录:

```diff
diff -- tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py
@@ -377,3 +377,135 @@ async def test_score_api_queries_list_documents_list(
+INSTRUCTION = (
+    "Given a multimodal retrieval query, retrieve candidates that "
+    "visually or textually match the requested scene, object, or action."
+)
+@pytest.mark.asyncio
+async def test_score_api_instruction_field(
diff -- vllm/entrypoints/pooling/scoring/protocol.py
@@ -1,9 +1,9 @@
-from typing import TypeAlias
+from typing import Any, TypeAlias
-from pydantic import BaseModel, Field
+from pydantic import BaseModel, Field, model_validator
@@ -35,8 +35,37 @@ class ScoringRequestMixin(PoolingBasicRequestMixin, ClassifyRequestMixin):
+    instruction: str | None = Field(
diff -- vllm/entrypoints/pooling/scoring/io_processor.py
@@ -157,7 +157,7 @@ def pre_process_online(self, ctx: ScoringServeContext):
```

- 已读文件:
  - tests: `tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py` modified +132/-0
  - runtime: `vllm/entrypoints/pooling/scoring/protocol.py` modified +31/-2; `vllm/entrypoints/pooling/scoring/io_processor.py` modified +17/-2
  - docs: `examples/pooling/score/template/qwen3_vl_reranker.jinja` modified +1/-7; `examples/pooling/score/template/qwen3_reranker.jinja` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42716 - Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer

- 链接: https://github.com/vllm-project/vllm/pull/42716
- 状态/时间: merged / 2026-05-17
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42716 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `a94189295b8b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+4/-4，可读 patch 22 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl_moe.py`；技术摘要: 覆盖「Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer」；主要实现面是 `vllm/model_executor/models/qwen3_vl_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-2 (4 lines); hunks: -152,8 +152,8 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights，涉及 `load_fused_expert_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-2 (4 lines); hunks: -152,8 +152,8 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -152,8 +152,8 @@ def load_fused_expert_weights(
-                shard_id,
-                expert_id,
+                shard_id=shard_id,
+                expert_id=expert_id,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42347 - [Perf][4/n] Eliminate various GPU CPU syncs

- 链接: https://github.com/vllm-project/vllm/pull/42347
- 状态/时间: merged / 2026-05-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 23 个文件，+129/-108，可读 patch 606 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Perf][4/n] Eliminate various GPU CPU syncs」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/utils.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/granite_speech.py`；技术摘要: 覆盖「[Perf][4/n] Eliminate various GPU CPU syncs」；主要实现面是 `vllm/model_executor/models/utils.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/granite_speech.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/utils.py` modified +7/-15 (22 lines); hunks: -30,10 +30,8; -498,10 +496,9 @@ def isin_list(; symbols: isin_list, extract_layer_index, cast_overflow_tensors, fast_topk，涉及 `isin_list, extract_layer_index, cast_overflow_tensors`；`vllm/model_executor/models/qwen2_5_vl.py` modified +12/-7 (19 lines); hunks: -84,6 +84,7; -679,6 +680,7 @@ def rotary_pos_emb_thw(self, t, h, w):; symbols: rotary_pos_emb_thw, get_rope_by_thw, _get_mm_fields_config, _call_hf_processor，涉及 `rotary_pos_emb_thw, get_rope_by_thw, _get_mm_fields_config`；`vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -143,7 +143,7 @@ def _get_mm_fields_config(; -717,13 +717,13 @@ def _build_input_features_mask(; symbols: _get_mm_fields_config, _get_prompt_updates, _build_input_features_mask, _pad_and_stack_input_features，涉及 `_get_mm_fields_config, _get_prompt_updates, _build_input_features_mask`；`vllm/model_executor/models/phi4mm_audio.py` modified +9/-3 (12 lines); hunks: -586,7 +586,9 @@ def forward_embeddings(; -605,7 +607,9 @@ def forward_embeddings(; symbols: forward_embeddings, calculate_hs_mask，涉及 `forward_embeddings, calculate_hs_mask`。
- 代码 diff 细节:
  - `vllm/model_executor/models/utils.py` modified +7/-15 (22 lines); hunks: -30,10 +30,8; -498,10 +496,9 @@ def isin_list(; symbols: isin_list, extract_layer_index, cast_overflow_tensors, fast_topk
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +12/-7 (19 lines); hunks: -84,6 +84,7; -679,6 +680,7 @@ def rotary_pos_emb_thw(self, t, h, w):; symbols: rotary_pos_emb_thw, get_rope_by_thw, _get_mm_fields_config, _call_hf_processor
  - `vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -143,7 +143,7 @@ def _get_mm_fields_config(; -717,13 +717,13 @@ def _build_input_features_mask(; symbols: _get_mm_fields_config, _get_prompt_updates, _build_input_features_mask, _pad_and_stack_input_features
  - `vllm/model_executor/models/phi4mm_audio.py` modified +9/-3 (12 lines); hunks: -586,7 +586,9 @@ def forward_embeddings(; -605,7 +607,9 @@ def forward_embeddings(; symbols: forward_embeddings, calculate_hs_mask
  - `vllm/model_executor/models/bert.py` modified +3/-6 (9 lines); hunks: -559,13 +559,10 @@ def _encode_token_type_ids(; symbols: _encode_token_type_ids, _decode_token_type_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/utils.py
@@ -30,10 +30,8 @@
-from vllm.utils.platform_utils import (
-    is_pin_memory_available,
-)
+    async_tensor_h2d,
@@ -498,10 +496,9 @@ def isin_list(
-    test_elements = torch.tensor(
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -84,6 +84,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -679,6 +680,7 @@ def rotary_pos_emb_thw(self, t, h, w):
+        pos_ids = pos_ids.to(cos.device, non_blocking=True)
@@ -737,9 +739,10 @@ def get_rope_by_thw(self, t, h, w):
-        cos_thw = cos_thw[window_index_thw, :, :]
+        window_index_thw_dev = window_index_thw.to(cos_thw.device, non_blocking=True)
diff -- vllm/model_executor/models/granite_speech.py
@@ -143,7 +143,7 @@ def _get_mm_fields_config(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/utils.py` modified +7/-15; `vllm/model_executor/models/qwen2_5_vl.py` modified +12/-7; `vllm/model_executor/models/granite_speech.py` modified +7/-7; `vllm/model_executor/models/phi4mm_audio.py` modified +9/-3; `vllm/model_executor/models/bert.py` modified +3/-6; `vllm/model_executor/models/qwen3_vl.py` modified +6/-3
- 验证与风险: diff 自带测试面 `tests/v1/logits_processors/test_correctness.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42787 - [MM] Enable FlashInfer metadata support for Qwen2.5-VL vision attention

- 链接: https://github.com/vllm-project/vllm/pull/42787
- 状态/时间: merged / 2026-05-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42787 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `a0be71ee47d3`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+72/-13，可读 patch 183 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM] Enable FlashInfer metadata support for Qwen2.5-VL vision attention」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[MM] Enable FlashInfer metadata support for Qwen2.5-VL vision attention」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +72/-13 (85 lines); hunks: -113,6 +113,7; -369,7 +370,8 @@ def forward(; symbols: forward, __init__，涉及 `forward, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +72/-13 (85 lines); hunks: -113,6 +113,7; -369,7 +370,8 @@ def forward(; symbols: forward, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -113,6 +113,7 @@
+    get_fp8_padded_hidden_size,
@@ -369,7 +370,8 @@ def forward(
-        sequence_lengths: torch.Tensor,  # Only used for FlashInfer CuDNN backend
+        # Only used for FlashInfer CuDNN backend.
+        sequence_lengths: torch.Tensor | None,
@@ -426,6 +428,7 @@ def forward(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +72/-13
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43617 - Fix Qwen3-VL and Qwen3-omni-thinker accuracy degradation from deepstack inputs under torch.compile

- 链接: https://github.com/vllm-project/vllm/pull/43617
- 状态/时间: merged / 2026-05-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/43617 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `5963c194787d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+28/-22，可读 patch 92 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix Qwen3-VL and Qwen3-omni-thinker accuracy degradation from deepstack inputs under torch.compile」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「Fix Qwen3-VL and Qwen3-omni-thinker accuracy degradation from deepstack inputs under torch.compile」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +14/-11 (25 lines); hunks: -1778,8 +1778,8 @@ def _get_deepstack_input_embeds(; -1791,22 +1791,25 @@ def _get_deepstack_input_embeds(; symbols: _get_deepstack_input_embeds, _resize_deepstack_input_embeds, _set_deepstack_input_embeds，涉及 `_get_deepstack_input_embeds, _resize_deepstack_input_embeds, _set_deepstack_input_embeds`；`vllm/model_executor/models/qwen3_vl.py` modified +14/-11 (25 lines); hunks: -1715,8 +1715,8 @@ def _get_deepstack_input_embeds(; -1728,22 +1728,25 @@ def _get_deepstack_input_embeds(; symbols: _get_deepstack_input_embeds, _resize_deepstack_input_embeds, _set_deepstack_input_embeds，涉及 `_get_deepstack_input_embeds, _resize_deepstack_input_embeds, _set_deepstack_input_embeds`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +14/-11 (25 lines); hunks: -1778,8 +1778,8 @@ def _get_deepstack_input_embeds(; -1791,22 +1791,25 @@ def _get_deepstack_input_embeds(; symbols: _get_deepstack_input_embeds, _resize_deepstack_input_embeds, _set_deepstack_input_embeds
  - `vllm/model_executor/models/qwen3_vl.py` modified +14/-11 (25 lines); hunks: -1715,8 +1715,8 @@ def _get_deepstack_input_embeds(; -1728,22 +1728,25 @@ def _get_deepstack_input_embeds(; symbols: _get_deepstack_input_embeds, _resize_deepstack_input_embeds, _set_deepstack_input_embeds
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1778,8 +1778,8 @@ def _get_deepstack_input_embeds(
-        if getattr(self, "deepstack_input_embeds_num_tokens", 0) == 0:
-            return None
+        if num_tokens > self.deepstack_input_embeds[0].size(0):
+            self._resize_deepstack_input_embeds(num_tokens)
@@ -1791,22 +1791,25 @@ def _get_deepstack_input_embeds(
+    def _resize_deepstack_input_embeds(self, num_tokens: int) -> None:
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1715,8 +1715,8 @@ def _get_deepstack_input_embeds(
-        if getattr(self, "deepstack_input_embeds_num_tokens", 0) == 0:
-            return None
+        if num_tokens > self.deepstack_input_embeds[0].size(0):
+            self._resize_deepstack_input_embeds(num_tokens)
@@ -1728,22 +1728,25 @@ def _get_deepstack_input_embeds(
+    def _resize_deepstack_input_embeds(self, num_tokens: int) -> None:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +14/-11; `vllm/model_executor/models/qwen3_vl.py` modified +14/-11
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43647 - [ROCm][CI] Fix ROCm multimodal Qwen2.5-VL activation compile and Phi4MM ragged image mask handling

- 链接: https://github.com/vllm-project/vllm/pull/43647
- 状态/时间: merged / 2026-05-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/43647 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `5bdb181df5bd`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+52/-9，可读 patch 104 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[ROCm][CI] Fix ROCm multimodal Qwen2.5-VL activation compile and Phi4MM ragged image mask handling」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[ROCm][CI] Fix ROCm multimodal Qwen2.5-VL activation compile and Phi4MM ragged image mask handling」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-1 (6 lines); hunks: -81,6 +81,7; -641,7 +642,10 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-1 (6 lines); hunks: -81,6 +81,7; -641,7 +642,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -81,6 +81,7 @@
+from vllm.platforms import current_platform
@@ -641,7 +642,10 @@ def __init__(
-                    act_fn=get_act_and_mul_fn(vision_config.hidden_act),
+                    act_fn=get_act_and_mul_fn(
+                        vision_config.hidden_act,
+                        compile_native=not current_platform.is_rocm(),
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/activation.py`, `vllm/model_executor/models/phi4mm.py`, `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42796 - [MM][CG] Avoid over-padding Qwen2.5-VL encoder cudagraph window metadata

- 链接: https://github.com/vllm-project/vllm/pull/42796
- 状态/时间: merged / 2026-05-28
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42796 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `9006204e90d3`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+108/-16，可读 patch 214 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM][CG] Avoid over-padding Qwen2.5-VL encoder cudagraph window metadata」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen2_5_vl.py`；技术摘要: 覆盖「[MM][CG] Avoid over-padding Qwen2.5-VL encoder cudagraph window metadata」；主要实现面是 `vllm/model_executor/models/qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_vl.py` modified +82/-11 (93 lines); hunks: -122,6 +122,39; -796,6 +829,38 @@ def invert_permutation(perm: torch.Tensor) -> torch.Tensor:; symbols: _pad_cumulative_seqlens_buffer, _pad_flashinfer_cu_seqlens_buffer, invert_permutation, get_encoder_cudagraph_max_window_seqs，涉及 `_pad_cumulative_seqlens_buffer, _pad_flashinfer_cu_seqlens_buffer, invert_permutation`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +82/-11 (93 lines); hunks: -122,6 +122,39; -796,6 +829,38 @@ def invert_permutation(perm: torch.Tensor) -> torch.Tensor:; symbols: _pad_cumulative_seqlens_buffer, _pad_flashinfer_cu_seqlens_buffer, invert_permutation, get_encoder_cudagraph_max_window_seqs
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -122,6 +122,39 @@
+def _pad_cumulative_seqlens_buffer(
+    dst: torch.Tensor,
+    src: torch.Tensor,
+) -> None:
+    n = src.shape[0]
+    dst.zero_()
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +82/-11
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/v1/worker/encoder_cudagraph.py`, `vllm/v1/worker/encoder_cudagraph_defs.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44205 - [Bugfix] fix EVS for qwen3-vl

- 链接: https://github.com/vllm-project/vllm/pull/44205
- 状态/时间: merged / 2026-06-04
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/44205 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `4b87b3e845fc`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+4/-4，可读 patch 22 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] fix EVS for qwen3-vl」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] fix EVS for qwen3-vl」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +4/-4 (8 lines); hunks: -2269,6 +2269,8 @@ def _create_final_video_embeddings(; -2283,10 +2285,8 @@ def _create_final_video_embeddings(; symbols: _create_final_video_embeddings，涉及 `_create_final_video_embeddings`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +4/-4 (8 lines); hunks: -2269,6 +2269,8 @@ def _create_final_video_embeddings(; -2283,10 +2285,8 @@ def _create_final_video_embeddings(; symbols: _create_final_video_embeddings
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -2269,6 +2269,8 @@ def _create_final_video_embeddings(
+        device = video_embeddings.device
@@ -2283,10 +2285,8 @@ def _create_final_video_embeddings(
-        repl_token_ids = torch.tensor(video_repl.full)
-        embed_token_id = _cached_tensor(
-            self.config.video_token_id, repl_token_ids.device
-        )
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44264 - [Bugfix][Model] Qwen3-Omni: move cu_seqlens to GPU before VIT attention

- 链接: https://github.com/vllm-project/vllm/pull/44264
- 状态/时间: merged / 2026-06-09
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/44264 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `540aaf21406b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-0，可读 patch 10 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][Model] Qwen3-Omni: move cu_seqlens to GPU before VIT attention」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix][Model] Qwen3-Omni: move cu_seqlens to GPU before VIT attention」；主要实现面是 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +3/-0 (3 lines); hunks: -991,6 +991,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +3/-0 (3 lines); hunks: -991,6 +991,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -991,6 +991,9 @@ def forward(
+        # Move cu_seqlens to GPU; grid_thw may be on CPU during profile_run
+        # and FA3 vit attention requires cu_seqlens on CUDA.
+        cu_seqlens = cu_seqlens.to(self.device, non_blocking=True)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35415 - feat(qwen3-asr): support prompt parameter in v1/audio/transcriptions

- 链接: https://github.com/vllm-project/vllm/pull/35415
- 状态/时间: merged / 2026-06-10
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35415 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py`, `vllm/model_executor/models/qwen3_asr.py`；关联提交 `12f3f19c1959`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+145/-13，可读 patch 241 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「feat(qwen3-asr): support prompt parameter in v1/audio/transcriptions」；模型线: Qwen VLM/Omni/ASR；类别: 文档/测试/CI；主要 diff: `vllm/model_executor/models/qwen3_asr.py`, `tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py`；技术摘要: 覆盖「feat(qwen3-asr): support prompt parameter in v1/audio/transcriptions」；主要实现面是 `vllm/model_executor/models/qwen3_asr.py`, `tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr.py` modified +54/-12 (66 lines); hunks: -25,6 +25,7; -90,6 +91,31; symbols: _sanitize_transcription_user_text, _get_feat_extract_output_lengths, get_speech_to_text_config, get_generation_prompt，涉及 `_sanitize_transcription_user_text, _get_feat_extract_output_lengths, get_speech_to_text_config`；`tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: test_sanitize_strips_control_tokens, test_sanitize_handles_falsy_inputs, test_sanitize_is_idempotent，涉及 `test_sanitize_strips_control_tokens, test_sanitize_handles_falsy_inputs, test_sanitize_is_idempotent`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr.py` modified +54/-12 (66 lines); hunks: -25,6 +25,7; -90,6 +91,31; symbols: _sanitize_transcription_user_text, _get_feat_extract_output_lengths, get_speech_to_text_config, get_generation_prompt
  - `tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: test_sanitize_strips_control_tokens, test_sanitize_handles_falsy_inputs, test_sanitize_is_idempotent
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -25,6 +25,7 @@
+import regex as re
@@ -90,6 +91,31 @@
+# User-supplied `prompt` / `response_prefix` must not inject extra ChatML turns.
+_CHATML_LIKE_TOKEN = re.compile(r"<\|[^|]+\|>")
+def _sanitize_transcription_user_text(text: str) -> str:
+    """Strip ChatML-style special tokens from user-controlled transcription fields.
diff -- tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py
@@ -0,0 +1,64 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Unit tests for ``Qwen3ASR``'s user-text sanitizer.
+The sanitizer is the security boundary between user-supplied transcription
+fields (``prompt`` / ``response_prefix``) and the structured ChatML prompt
+template. It must strip both ``<|...|>`` control tokens and the
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr.py` modified +54/-12
  - tests: `tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py` added +64/-0
- 验证与风险: diff 自带测试面 `tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45131 - Deprecated 1st generation Qwen and QwenVL models

- 链接: https://github.com/vllm-project/vllm/pull/45131
- 状态/时间: merged / 2026-06-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 27 个文件，+6/-1349，可读 patch 1585 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Deprecated 1st generation Qwen and QwenVL models」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen_vl.py`, `vllm/model_executor/models/qwen.py`, `vllm/tokenizers/qwen_vl.py`；技术摘要: 覆盖「Deprecated 1st generation Qwen and QwenVL models」；主要实现面是 `vllm/model_executor/models/qwen_vl.py`, `vllm/model_executor/models/qwen.py`, `vllm/tokenizers/qwen_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen_vl.py` removed +0/-688 (688 lines); hunks: -1,688 +0,0; symbols: QwenImagePixelInputs, QwenImageEmbeddingInputs, VisualAttention, __init__，涉及 `QwenImagePixelInputs, QwenImageEmbeddingInputs, VisualAttention`；`vllm/model_executor/models/qwen.py` removed +0/-377 (377 lines); hunks: -1,377 +0,0; symbols: QWenMLP, __init__, forward, QWenAttention，涉及 `QWenMLP, __init__, forward`；`vllm/tokenizers/qwen_vl.py` removed +0/-71 (71 lines); hunks: -1,71 +0,0; symbols: get_qwen_vl_tokenizer, TokenizerWithoutImagePad, tokenize, _decode，涉及 `get_qwen_vl_tokenizer, TokenizerWithoutImagePad, tokenize`；`examples/generate/multimodal/vision_language_multi_image_offline.py` modified +0/-44 (44 lines); hunks: -1042,49 +1042,6 @@ def load_phi4siglip(question: str, image_urls: list[str])...; -1544,7 +1501,6 @@ def load_molmo2(question: str, image_urls: list[str]) -> M...; symbols: load_phi4siglip, load_qwen_vl_chat, load_qwen2_vl, load_molmo2，涉及 `load_phi4siglip, load_qwen_vl_chat, load_qwen2_vl`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen_vl.py` removed +0/-688 (688 lines); hunks: -1,688 +0,0; symbols: QwenImagePixelInputs, QwenImageEmbeddingInputs, VisualAttention, __init__
  - `vllm/model_executor/models/qwen.py` removed +0/-377 (377 lines); hunks: -1,377 +0,0; symbols: QWenMLP, __init__, forward, QWenAttention
  - `vllm/tokenizers/qwen_vl.py` removed +0/-71 (71 lines); hunks: -1,71 +0,0; symbols: get_qwen_vl_tokenizer, TokenizerWithoutImagePad, tokenize, _decode
  - `examples/generate/multimodal/vision_language_multi_image_offline.py` modified +0/-44 (44 lines); hunks: -1042,49 +1042,6 @@ def load_phi4siglip(question: str, image_urls: list[str])...; -1544,7 +1501,6 @@ def load_molmo2(question: str, image_urls: list[str]) -> M...; symbols: load_phi4siglip, load_qwen_vl_chat, load_qwen2_vl, load_molmo2
  - `vllm/transformers_utils/processors/qwen_vl.py` removed +0/-42 (42 lines); hunks: -1,42 +0,0; symbols: QwenVLImageProcessorFast, QwenVLProcessor, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen_vl.py
@@ -1,688 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-# Adapted from
-# https://huggingface.co/Qwen/Qwen-VL/blob/main/modeling_qwen.py
-# Copyright (c) Alibaba Cloud.
-"""Inference-only Qwen-VL model compatible with HuggingFace weights."""
diff -- vllm/model_executor/models/qwen.py
@@ -1,377 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-# Adapted from
-# https://huggingface.co/Qwen/Qwen-7B/blob/main/modeling_qwen.py
-# Copyright (c) Alibaba Cloud.
-# LICENSE: https://huggingface.co/Qwen/Qwen-7B/blob/main/LICENSE
diff -- vllm/tokenizers/qwen_vl.py
@@ -1,71 +0,0 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen_vl.py` removed +0/-688; `vllm/model_executor/models/qwen.py` removed +0/-377; `vllm/tokenizers/qwen_vl.py` removed +0/-71; `vllm/transformers_utils/processors/qwen_vl.py` removed +0/-42
  - docs: `examples/generate/multimodal/vision_language_multi_image_offline.py` modified +0/-44; `examples/generate/multimodal/vision_language_offline.py` modified +0/-22
  - tests: `tests/models/registry.py` modified +0/-18; `tests/tokenizers_/conftest.py` removed +0/-14
- 验证与风险: diff 自带测试面 `tests/distributed/test_pipeline_parallel.py`, `tests/models/multimodal/conftest.py`, `tests/models/multimodal/generation/test_common.py`, `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45161 - Deprecate Transformers v4 support

- 链接: https://github.com/vllm-project/vllm/pull/45161
- 状态/时间: merged / 2026-06-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/45161 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 19 个文件，+62/-268，可读 patch 612 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Deprecate Transformers v4 support」；模型线: Qwen VLM/Omni/ASR；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/transformers/base.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/model_loader/weight_utils.py`；技术摘要: 覆盖「Deprecate Transformers v4 support」；主要实现面是 `vllm/model_executor/models/transformers/base.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/model_loader/weight_utils.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/transformers/base.py` modified +16/-42 (58 lines); hunks: -27,6 +27,10; -212,16 +216,9 @@ def _patch_config(self):; symbols: _patch_config, _get_decoder_cls, _create_hf_to_vllm_mapper, _get_tie_word_embeddings，涉及 `_patch_config, _get_decoder_cls, _create_hf_to_vllm_mapper`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-36 (36 lines); hunks: -30,9 +30,7; -1261,40 +1259,6 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) ->...; symbols: pad_to_hop_length，涉及 `pad_to_hop_length`；`vllm/model_executor/model_loader/weight_utils.py` modified +1/-18 (19 lines); hunks: -77,30 +77,13; symbols: enable_hf_transfer, enable_xet_high_performance, DisabledTqdm，涉及 `enable_hf_transfer, enable_xet_high_performance, DisabledTqdm`；`vllm/transformers_utils/configs/qwen3_5.py` modified +5/-12 (17 lines); hunks: -94,18 +94,11 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/transformers/base.py` modified +16/-42 (58 lines); hunks: -27,6 +27,10; -212,16 +216,9 @@ def _patch_config(self):; symbols: _patch_config, _get_decoder_cls, _create_hf_to_vllm_mapper, _get_tie_word_embeddings
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-36 (36 lines); hunks: -30,9 +30,7; -1261,40 +1259,6 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) ->...; symbols: pad_to_hop_length
  - `vllm/model_executor/model_loader/weight_utils.py` modified +1/-18 (19 lines); hunks: -77,30 +77,13; symbols: enable_hf_transfer, enable_xet_high_performance, DisabledTqdm
  - `vllm/transformers_utils/configs/qwen3_5.py` modified +5/-12 (17 lines); hunks: -94,18 +94,11 @@ def __init__(; symbols: __init__
  - `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +5/-12 (17 lines); hunks: -100,18 +100,11 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/transformers/base.py
@@ -27,6 +27,10 @@
+from transformers.conversion_mapping import (
+    WeightRenaming,
+    get_model_conversion_mapping,
+)
@@ -212,16 +216,9 @@ def _patch_config(self):
-        - Propagates this dtype to any sub-configs because Transformers model
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -30,9 +30,7 @@
-from packaging.version import Version
-from transformers import __version__ as TRANSFORMERS_VERSION
@@ -1261,40 +1259,6 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np.ndarray:
-            if Version(TRANSFORMERS_VERSION) < Version("4.58.0"):
-                # Extract audio_sample_rate before restructuring
-                audio_sample_rate = mm_kwargs.pop("audio_sample_rate", None)
diff -- vllm/model_executor/model_loader/weight_utils.py
@@ -77,30 +77,13 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/transformers/base.py` modified +16/-42; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +0/-36; `vllm/model_executor/model_loader/weight_utils.py` modified +1/-18; `vllm/transformers_utils/configs/qwen3_5.py` modified +5/-12; `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +5/-12; `vllm/model_executor/models/ultravox.py` modified +0/-15
- 验证与风险: runtime 路径改动集中在 `vllm/config/vllm.py`, `vllm/model_executor/model_loader/weight_utils.py`, `vllm/model_executor/models/gemma3n_mm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42700 - [Bugfix] Replace deprecated Qwen2VLImageProcessorFast with Qwen2VLImageProcessor

- 链接: https://github.com/vllm-project/vllm/pull/42700
- 状态/时间: merged / 2026-06-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42700 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-3，可读 patch 27 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Replace deprecated Qwen2VLImageProcessorFast with Qwen2VLImageProcessor」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] Replace deprecated Qwen2VLImageProcessorFast with Qwen2VLImageProcessor」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +3/-3 (6 lines); hunks: -34,7 +34,7; -871,7 +871,7 @@ def get_hf_processor(self, **kwargs: object) -> Qwen3VLProce...; symbols: get_hf_processor, get_image_processor, get_video_processor, _get_vision_info，涉及 `get_hf_processor, get_image_processor, get_video_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +3/-3 (6 lines); hunks: -34,7 +34,7; -871,7 +871,7 @@ def get_hf_processor(self, **kwargs: object) -> Qwen3VLProce...; symbols: get_hf_processor, get_image_processor, get_video_processor, _get_vision_info
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -34,7 +34,7 @@
-from transformers.models.qwen2_vl import Qwen2VLImageProcessorFast
+from transformers.models.qwen2_vl import Qwen2VLImageProcessor
@@ -871,7 +871,7 @@ def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
-    def get_image_processor(self, **kwargs: object) -> Qwen2VLImageProcessorFast:
+    def get_image_processor(self, **kwargs: object) -> Qwen2VLImageProcessor:
@@ -891,7 +891,7 @@ def _get_vision_info(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43586 - [MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR

- 链接: https://github.com/vllm-project/vllm/pull/43586
- 状态/时间: merged / 2026-06-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 16 个文件，+809/-69，可读 patch 1559 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/deepseek_ocr.py`, `docs/design/cuda_graphs_multimodal.md`, `tests/models/multimodal/generation/test_vit_cudagraph.py`；技术摘要: 覆盖「[MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR」；主要实现面是 `vllm/model_executor/models/deepseek_ocr.py`, `docs/design/cuda_graphs_multimodal.md`, `tests/models/multimodal/generation/test_vit_cudagraph.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/deepseek_ocr.py` modified +375/-5 (380 lines); hunks: -4,7 +4,7; -15,6 +15,7; symbols: get_replacement_deepseek_vl2, DeepseekOCRForCausalLM, __init__, _encode_local_features，涉及 `get_replacement_deepseek_vl2, DeepseekOCRForCausalLM, __init__`；`docs/design/cuda_graphs_multimodal.md` modified +63/-16 (79 lines); hunks: -2,6 +2,8; -11,6 +13,8 @@ Vision encoder inference incurs CUDA kernel launch overhead on...; symbols: BudgetGraphMetadata，涉及 `BudgetGraphMetadata`；`tests/models/multimodal/generation/test_vit_cudagraph.py` modified +41/-15 (56 lines); hunks: -29,6 +29,7 @@ class VitCudagraphTestConfig:; -75,15 +76,16 @@ def step3_vl_chat_template(content: str) -> str:; symbols: VitCudagraphTestConfig, params_with_marks, step3_vl_chat_template，涉及 `VitCudagraphTestConfig, params_with_marks, step3_vl_chat_template`；`examples/generate/multimodal/vision_language_offline.py` modified +3/-2 (5 lines); hunks: -2533,15 +2533,16 @@ def run_tarsier2(questions: list[str], modality: str) ->...; symbols: run_tarsier2，涉及 `run_tarsier2`。
- 代码 diff 细节:
  - `vllm/model_executor/models/deepseek_ocr.py` modified +375/-5 (380 lines); hunks: -4,7 +4,7; -15,6 +15,7; symbols: get_replacement_deepseek_vl2, DeepseekOCRForCausalLM, __init__, _encode_local_features
  - `docs/design/cuda_graphs_multimodal.md` modified +63/-16 (79 lines); hunks: -2,6 +2,8; -11,6 +13,8 @@ Vision encoder inference incurs CUDA kernel launch overhead on...; symbols: BudgetGraphMetadata
  - `tests/models/multimodal/generation/test_vit_cudagraph.py` modified +41/-15 (56 lines); hunks: -29,6 +29,7 @@ class VitCudagraphTestConfig:; -75,15 +76,16 @@ def step3_vl_chat_template(content: str) -> str:; symbols: VitCudagraphTestConfig, params_with_marks, step3_vl_chat_template
  - `examples/generate/multimodal/vision_language_offline.py` modified +3/-2 (5 lines); hunks: -2533,15 +2533,16 @@ def run_tarsier2(questions: list[str], modality: str) ->...; symbols: run_tarsier2
  - `vllm/model_executor/models/interfaces.py` modified +5/-0 (5 lines); hunks: -1623,6 +1623,7 @@ def postprocess_encoder_output(; -1643,6 +1644,7 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: postprocess_encoder_output, prepare_encoder_cudagraph_capture_inputs, prepare_encoder_cudagraph_replay_buffers, encoder_cudagraph_forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/deepseek_ocr.py
@@ -4,7 +4,7 @@
-from typing import Annotated, Literal
+from typing import Annotated, Any, Literal
@@ -15,6 +15,7 @@
+    SupportsEncoderCudaGraph,
@@ -52,6 +53,7 @@
+    IMAGE_SIZE,
diff -- docs/design/cuda_graphs_multimodal.md
@@ -2,6 +2,8 @@
+For two-tower vision encoders (e.g., DeepSeek-OCR's SAM + CLIP with dynamic tiling), a **dual-path graph** mode captures two independent sets of CUDA graphs — one for the global i
@@ -11,6 +13,8 @@ Vision encoder inference incurs CUDA kernel launch overhead on the host side. Th
+For two-tower vision encoders such as DeepSeek-OCR (SAM + CLIP with dynamic tiling), the global image path and local patch path have independent token profiles (272 tokens per glo
@@ -37,17 +41,57 @@ class BudgetGraphMetadata:
+When `EncoderCudaGraphConfig.enable_dual_path_graph` is `True`, the manager generates two independent budget lists — `global_token_budgets` (multiples of `global_token_per_image`)
+For dual-path models, the manager routes to `_execute_local_dual_path()`, which constrains both global and local token budgets simultaneously during packing (see [Dual-Path graph
diff -- tests/models/multimodal/generation/test_vit_cudagraph.py
@@ -29,6 +29,7 @@ class VitCudagraphTestConfig:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/deepseek_ocr.py` modified +375/-5; `vllm/model_executor/models/interfaces.py` modified +5/-0; `vllm/model_executor/models/step3_vl.py` modified +5/-0; `vllm/model_executor/models/glm4_1v.py` modified +4/-0; `vllm/model_executor/models/internvl.py` modified +4/-0
  - docs: `docs/design/cuda_graphs_multimodal.md` modified +63/-16; `examples/generate/multimodal/vision_language_offline.py` modified +3/-2
  - tests: `tests/models/multimodal/generation/test_vit_cudagraph.py` modified +41/-15
- 验证与风险: diff 自带测试面 `tests/models/multimodal/generation/test_vit_cudagraph.py`, `tests/v1/cudagraph/test_encoder_cudagraph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46026 - [Perf] Optimize Qwen3-VL multi-video prompt processing

- 链接: https://github.com/vllm-project/vllm/pull/46026
- 状态/时间: merged / 2026-06-20
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/46026 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `d272418f459a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+124/-26，可读 patch 214 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Perf] Optimize Qwen3-VL multi-video prompt processing」；模型线: Qwen VLM/Omni/ASR；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_vl.py`, `tests/models/multimodal/processing/test_qwen3_vl.py`；技术摘要: 覆盖「[Perf] Optimize Qwen3-VL multi-video prompt processing」；主要实现面是 `vllm/model_executor/models/qwen3_vl.py`, `tests/models/multimodal/processing/test_qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl.py` modified +78/-26 (104 lines); hunks: -1202,6 +1202,49 @@ def _get_dummy_videos(; -1211,15 +1254,23 @@ def _call_hf_processor(; symbols: _get_dummy_videos, _replace_video_token_placeholders, Qwen3VLMultiModalProcessor, _call_hf_processor，涉及 `_get_dummy_videos, _replace_video_token_placeholders, Qwen3VLMultiModalProcessor`；`tests/models/multimodal/processing/test_qwen3_vl.py` modified +46/-0 (46 lines); hunks: -92,3 +92,49 @@ def test_processor_num_frames_timestamp(; symbols: test_processor_num_frames_timestamp, test_processor_multi_video，涉及 `test_processor_num_frames_timestamp, test_processor_multi_video`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +78/-26 (104 lines); hunks: -1202,6 +1202,49 @@ def _get_dummy_videos(; -1211,15 +1254,23 @@ def _call_hf_processor(; symbols: _get_dummy_videos, _replace_video_token_placeholders, Qwen3VLMultiModalProcessor, _call_hf_processor
  - `tests/models/multimodal/processing/test_qwen3_vl.py` modified +46/-0 (46 lines); hunks: -92,3 +92,49 @@ def test_processor_num_frames_timestamp(; symbols: test_processor_num_frames_timestamp, test_processor_multi_video
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1202,6 +1202,49 @@ def _get_dummy_videos(
+def _replace_video_token_placeholders(
+    prompt_ids: list[int],
+    target: list[int],
+    replacements: list[list[int]],
+) -> list[int]:
+    """Replace each 3-token video placeholder with its expanded sequence.
diff -- tests/models/multimodal/processing/test_qwen3_vl.py
@@ -92,3 +92,49 @@ def test_processor_num_frames_timestamp(
+@pytest.mark.parametrize("model_id", [MODEL_ID])
+@pytest.mark.parametrize("num_videos", [2, 4])
+def test_processor_multi_video(
+    model_id: str,
+    num_videos: int,
+) -> None:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +78/-26
  - tests: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +46/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45424 - [Core] Ensure memory is pinned prior to async h2d copy

- 链接: https://github.com/vllm-project/vllm/pull/45424
- 状态/时间: merged / 2026-06-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/45424 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 49 个文件，+254/-264，可读 patch 1718 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Core] Ensure memory is pinned prior to async h2d copy」；模型线: Qwen VLM/Omni/ASR；类别: 模型实现调整；主要 diff: `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/model_executor/layers/pooler/seqwise/methods.py`, `vllm/multimodal/inputs.py`；技术摘要: 覆盖「[Core] Ensure memory is pinned prior to async h2d copy」；主要实现面是 `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/model_executor/layers/pooler/seqwise/methods.py`, `vllm/multimodal/inputs.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/layers/attention/mla_attention.py` modified +10/-8 (18 lines); hunks: -1684,12 +1684,13 @@ def build(; -1746,12 +1747,13 @@ def build(; symbols: build，涉及 `build`；`vllm/model_executor/layers/pooler/seqwise/methods.py` modified +8/-8 (16 lines); hunks: -10,6 +10,7; -74,15 +75,14 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/multimodal/inputs.py` modified +14/-2 (16 lines); hunks: -488,7 +488,13 @@ def _reduce_data(; -538,7 +544,13 @@ def _reduce_data(; symbols: _reduce_data，涉及 `_reduce_data`；`vllm/model_executor/models/moonvit.py` modified +3/-2 (5 lines); hunks: -66,6 +66,7; -758,7 +759,7 @@ def prepare_encoder_metadata(; symbols: _apply_rope_input_validation, prepare_encoder_metadata，涉及 `_apply_rope_input_validation, prepare_encoder_metadata`。
- 代码 diff 细节:
  - `vllm/model_executor/layers/attention/mla_attention.py` modified +10/-8 (18 lines); hunks: -1684,12 +1684,13 @@ def build(; -1746,12 +1747,13 @@ def build(; symbols: build
  - `vllm/model_executor/layers/pooler/seqwise/methods.py` modified +8/-8 (16 lines); hunks: -10,6 +10,7; -74,15 +75,14 @@ def forward(; symbols: forward
  - `vllm/multimodal/inputs.py` modified +14/-2 (16 lines); hunks: -488,7 +488,13 @@ def _reduce_data(; -538,7 +544,13 @@ def _reduce_data(; symbols: _reduce_data
  - `vllm/model_executor/models/moonvit.py` modified +3/-2 (5 lines); hunks: -66,6 +66,7; -758,7 +759,7 @@ def prepare_encoder_metadata(; symbols: _apply_rope_input_validation, prepare_encoder_metadata
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-3 (5 lines); hunks: -83,9 +83,8; -825,7 +824,7 @@ def compute_attn_mask_seqlen(; symbols: compute_attn_mask_seqlen, invert_permutation
- 关键代码摘录:

```diff
diff -- vllm/model_executor/layers/attention/mla_attention.py
@@ -1684,12 +1684,13 @@ def build(
-                chunk_starts = (
+                chunk_starts = torch.empty(
+                    num_chunks, num_prefills, dtype=torch.int32, pin_memory=True
+                ).copy_(
+                    .multiply_(max_context_chunk)
-                    .expand(-1, num_prefills)
diff -- vllm/model_executor/layers/pooler/seqwise/methods.py
@@ -10,6 +10,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -74,15 +75,14 @@ def forward(
-        # Build segment_ids on CPU so repeat_interleave doesn't need to sync
-        # GPU->CPU to learn its data-dependent output length, then upload
-        # non-blocking. eg. [2, 1, 3] -> [0, 0, 1, 2, 2, 2]
+        prompt_lens = async_tensor_h2d(
diff -- vllm/multimodal/inputs.py
@@ -488,7 +488,13 @@ def _reduce_data(
```

- 已读文件:
  - runtime: `vllm/model_executor/layers/attention/mla_attention.py` modified +10/-8; `vllm/model_executor/layers/pooler/seqwise/methods.py` modified +8/-8; `vllm/multimodal/inputs.py` modified +14/-2; `vllm/model_executor/models/moonvit.py` modified +3/-2; `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-3; `vllm/model_executor/layers/attention/mm_encoder_attention.py` modified +2/-1
- 验证与风险: diff 自带测试面 `tests/v1/logits_processors/test_correctness.py`, `tests/v1/streaming_input/test_gpu_model_runner_streaming.py`, `tests/v1/worker/test_gpu_input_batch.py`, `tests/v1/worker/test_gpu_model_runner.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46305 - [Bugfix][Qwen3-VL] Fix multi-video crash with list-valued fps/num_frames

- 链接: https://github.com/vllm-project/vllm/pull/46305
- 状态/时间: merged / 2026-06-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/46305 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `12fe2a9aac8e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+59/-2，可读 patch 89 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][Qwen3-VL] Fix multi-video crash with list-valued fps/num_frames」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix][Qwen3-VL] Fix multi-video crash with list-valued fps/num_frames」；主要实现面是 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +46/-0 (46 lines); hunks: -138,3 +138,49 @@ def test_processor_multi_video(; symbols: test_processor_multi_video, test_processor_multi_video_list_kwargs，涉及 `test_processor_multi_video, test_processor_multi_video_list_kwargs`；`vllm/model_executor/models/qwen3_vl.py` modified +13/-2 (15 lines); hunks: -1271,7 +1271,7 @@ def _call_hf_processor(; -1282,6 +1282,12 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen3_vl.py` modified +46/-0 (46 lines); hunks: -138,3 +138,49 @@ def test_processor_multi_video(; symbols: test_processor_multi_video, test_processor_multi_video_list_kwargs
  - `vllm/model_executor/models/qwen3_vl.py` modified +13/-2 (15 lines); hunks: -1271,7 +1271,7 @@ def _call_hf_processor(; -1282,6 +1282,12 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen3_vl.py
@@ -138,3 +138,49 @@ def test_processor_multi_video(
+@pytest.mark.parametrize("model_id", [MODEL_ID])
+@pytest.mark.parametrize(
+    "hf_mm_kwargs",
+    [{"num_frames": [8, 16]}, {"fps": [2.0, 4.0]}],
+)
+def test_processor_multi_video_list_kwargs(
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1271,7 +1271,7 @@ def _call_hf_processor(
-            for item in videos:
+            for item_idx, item in enumerate(videos):
@@ -1282,6 +1282,12 @@ def _call_hf_processor(
+                sampled_fps = video_mm_kwargs.get("fps")
+                if is_list_of(sampled_fps, float):
+                    video_mm_kwargs["fps"] = sampled_fps[item_idx]
```

- 已读文件:
  - tests: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +46/-0
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +13/-2
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42478 - [Bugfix] Fix Qwen3-ASR transcription streaming postprocessing

- 链接: https://github.com/vllm-project/vllm/pull/42478
- 状态/时间: merged / 2026-07-09
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42478 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`；关联提交 `a07765c6bd10`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+207/-17，可读 patch 335 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen3-ASR transcription streaming postprocessing」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_asr.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen3-ASR transcription streaming postprocessing」；主要实现面是 `vllm/model_executor/models/qwen3_asr.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_asr.py` modified +54/-8 (62 lines); hunks: -38,6 +38,7; -93,6 +94,53; symbols: _post_process_qwen3_asr_output, Qwen3ASRStreamingPostProcessor, __init__, process_delta，涉及 `_post_process_qwen3_asr_output, Qwen3ASRStreamingPostProcessor, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr.py` modified +54/-8 (62 lines); hunks: -38,6 +38,7; -93,6 +94,53; symbols: _post_process_qwen3_asr_output, Qwen3ASRStreamingPostProcessor, __init__, process_delta
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -38,6 +38,7 @@
+    StreamingTranscriptionPostProcessor,
@@ -93,6 +94,53 @@
+_LANGUAGE_PREFIX = "language "
+_MAX_STREAMING_PREFIX_CHARS = 50
+def _post_process_qwen3_asr_output(text: str) -> str:
+    if not text or _ASR_TEXT_TAG not in text:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_asr.py` modified +54/-8
- 验证与风险: diff 自带测试面 `tests/entrypoints/speech_to_text/transcription/test_transcription_inter_chunk_spacing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43117 - fix(processor): route MiMo-V2-Omni media fetch through MediaConnector

- 链接: https://github.com/vllm-project/vllm/pull/43117
- 状态/时间: merged / 2026-07-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/43117 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/transformers_utils/processors/mimo_v2_omni.py`；关联提交 `54503ecec0f3`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+22/-76，可读 patch 190 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「fix(processor): route MiMo-V2-Omni media fetch through MediaConnector」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/transformers_utils/processors/mimo_v2_omni.py`；技术摘要: 覆盖「fix(processor): route MiMo-V2-Omni media fetch through MediaConnector」；主要实现面是 `vllm/transformers_utils/processors/mimo_v2_omni.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +22/-76 (98 lines); hunks: -7,33 +7,21; -62,7 +50,7; symbols: ImageInput, VideoInput, AudioInput, _smart_resize，涉及 `ImageInput, VideoInput, AudioInput`。
- 代码 diff 细节:
  - `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +22/-76 (98 lines); hunks: -7,33 +7,21; -62,7 +50,7; symbols: ImageInput, VideoInput, AudioInput, _smart_resize
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/processors/mimo_v2_omni.py
@@ -7,33 +7,21 @@
-import copy
-import io
-from io import BytesIO
-import requests
-try:
-    from torchcodec.decoders import AudioDecoder
```

- 已读文件:
  - runtime: `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +22/-76
- 验证与风险: runtime 路径改动集中在 `vllm/transformers_utils/processors/mimo_v2_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48072 - [CI][CPU] Add Qwen2-VL multimodal tests for CPU backend and fix incompatibilities

- 链接: https://github.com/vllm-project/vllm/pull/48072
- 状态/时间: merged / 2026-07-12
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/48072 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_qwen2_5_vl.py`；关联提交 `8e981630c933`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+33/-7，可读 patch 90 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI][CPU] Add Qwen2-VL multimodal tests for CPU backend and fix incompatibilities」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `tests/models/multimodal/generation/test_qwen2_5_vl.py`；技术摘要: 覆盖「[CI][CPU] Add Qwen2-VL multimodal tests for CPU backend and fix incompatibilities」；主要实现面是 `tests/models/multimodal/generation/test_qwen2_5_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +19/-6 (25 lines); hunks: -5,6 +5,7; -52,11 +53,15 @@ def _encoder_cudagraph_config(*, max_vision_items: int) -> d...; symbols: _encoder_cudagraph_config, test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos，涉及 `_encoder_cudagraph_config, test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos`。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +19/-6 (25 lines); hunks: -5,6 +5,7; -52,11 +53,15 @@ def _encoder_cudagraph_config(*, max_vision_items: int) -> d...; symbols: _encoder_cudagraph_config, test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/generation/test_qwen2_5_vl.py
@@ -5,6 +5,7 @@
+from vllm.platforms import current_platform
@@ -52,11 +53,15 @@ def _encoder_cudagraph_config(*, max_vision_items: int) -> dict:
-@pytest.mark.parametrize("video_pruning_rate", [0.0, 0.75])
+@pytest.mark.parametrize(
+    "video_pruning_rate", [0.0] if current_platform.is_cpu() else [0.0, 0.75]
+)
```

- 已读文件:
  - tests: `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +19/-6
- 验证与风险: diff 自带测试面 `.buildkite/hardware_tests/cpu.yaml`, `tests/models/multimodal/generation/test_qwen2_5_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44863 - [BugFix] Initialize model_config for Qwen3-VL MoE

- 链接: https://github.com/vllm-project/vllm/pull/44863
- 状态/时间: merged / 2026-07-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/44863 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `9a21f0d1a314`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BugFix] Initialize model_config for Qwen3-VL MoE」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_vl_moe.py`；技术摘要: 覆盖「[BugFix] Initialize model_config for Qwen3-VL MoE」；主要实现面是 `vllm/model_executor/models/qwen3_vl_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-0 (1 lines); hunks: -216,6 +216,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-0 (1 lines); hunks: -216,6 +216,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -216,6 +216,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.model_config = vllm_config.model_config
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46213 - [Bugfix][Multimodal] Fix Qwen3-Omni use_audio_in_video with mixed image/video inputs

- 链接: https://github.com/vllm-project/vllm/pull/46213
- 状态/时间: merged / 2026-07-17
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/46213 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `69d4f5ef6323`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+266/-83，可读 patch 555 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][Multimodal] Fix Qwen3-Omni use_audio_in_video with mixed image/video inputs」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；技术摘要: 覆盖「[Bugfix][Multimodal] Fix Qwen3-Omni use_audio_in_video with mixed image/video inputs」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +77/-66 (143 lines); hunks: -138,42 +138,44 @@ def check_interleaved_audio_video(; -182,58 +184,69 @@ def merge_interleaved_embeddings(; symbols: check_interleaved_audio_video, merge_interleaved_embeddings, _merge_embedding_group, embed_input_ids，涉及 `check_interleaved_audio_video, merge_interleaved_embeddings, _merge_embedding_group`；`tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +87/-7 (94 lines); hunks: -19,6 +19,7; -27,6 +28,10; symbols: _mm_embed, test_interleaved, test_multi_video_with_boundary_tokens, test_batched_non_interleaved_no_false_positive，涉及 `_mm_embed, test_interleaved, test_multi_video_with_boundary_tokens`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +5/-5 (10 lines); hunks: -1833,9 +1833,11 @@ def embed_input_ids(; -1856,9 +1858,9 @@ def embed_input_ids(; symbols: embed_input_ids，涉及 `embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +77/-66 (143 lines); hunks: -138,42 +138,44 @@ def check_interleaved_audio_video(; -182,58 +184,69 @@ def merge_interleaved_embeddings(; symbols: check_interleaved_audio_video, merge_interleaved_embeddings, _merge_embedding_group, embed_input_ids
  - `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +87/-7 (94 lines); hunks: -19,6 +19,7; -27,6 +28,10; symbols: _mm_embed, test_interleaved, test_multi_video_with_boundary_tokens, test_batched_non_interleaved_no_false_positive
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +5/-5 (10 lines); hunks: -1833,9 +1833,11 @@ def embed_input_ids(; -1856,9 +1858,9 @@ def embed_input_ids(; symbols: embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -138,42 +138,44 @@ def check_interleaved_audio_video(
-    Check if video and audio positions are interleaved in the multimodal region.
-    Returns True only for the use_audio_in_video=True case, where video and
-    audio tokens alternate within a single contiguous region with no gaps.
-    A simple range-overlap check produces false positives when multiple
-    non-interleaved requests are batched together: audio tokens from request N
-    fall between video tokens from request N and request N+1, making the
diff -- tests/models/multimodal/processing/test_qwen2_5_omni_embed.py
@@ -19,6 +19,7 @@
+from vllm.multimodal.utils import set_mm_embedding_modality
@@ -27,6 +28,10 @@
+def _mm_embed(shape: tuple[int, ...], value: float, modality: str) -> torch.Tensor:
+    return set_mm_embedding_modality(torch.full(shape, value), modality)
@@ -116,6 +121,24 @@ def test_interleaved(self):
+    def test_multi_video_with_boundary_tokens(self):
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1833,9 +1833,11 @@ def embed_input_ids(
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +77/-66; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +5/-5
  - tests: `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +87/-7
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `tests/v1/worker/test_encoder_runner.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49015 - [Bugfix] Qwen3-VL/Qwen-Omni: honor max_pixels/min_pixels for video prompts

- 链接: https://github.com/vllm-project/vllm/pull/49015
- 状态/时间: merged / 2026-07-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/49015 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `7c2acd38b72d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+30/-0，可读 patch 44 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Qwen3-VL/Qwen-Omni: honor max_pixels/min_pixels for video prompts」；模型线: Qwen VLM/Omni/ASR；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；技术摘要: 覆盖「[Bugfix] Qwen3-VL/Qwen-Omni: honor max_pixels/min_pixels for video prompts」；主要实现面是 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +17/-0 (17 lines); hunks: -509,6 +509,23 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`；`vllm/model_executor/models/qwen3_vl.py` modified +13/-0 (13 lines); hunks: -1272,6 +1272,19 @@ def _call_hf_processor(; symbols: _call_hf_processor，涉及 `_call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +17/-0 (17 lines); hunks: -509,6 +509,23 @@ def _call_hf_processor(; symbols: _call_hf_processor
  - `vllm/model_executor/models/qwen3_vl.py` modified +13/-0 (13 lines); hunks: -1272,6 +1272,19 @@ def _call_hf_processor(; symbols: _call_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -509,6 +509,23 @@ def _call_hf_processor(
+        merged = self.info.ctx.get_merged_mm_kwargs(mm_kwargs)
+        if mm_data.get("videos") and (
+            merged.keys() & {"size", "min_pixels", "max_pixels"}
+        ):
+            mm_kwargs = dict(mm_kwargs)
+            video_size = dict(self.info.get_hf_processor().video_processor.size)
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1272,6 +1272,19 @@ def _call_hf_processor(
+                merged = self.info.ctx.get_merged_mm_kwargs(mm_kwargs)
+                if merged.keys() & {"size", "min_pixels", "max_pixels"}:
+                    video_size = dict(self.info.get_video_processor().size)
+                    size_override = merged.get("size")
+                    if size_override is not None:
+                        video_size = video_size | size_override
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +17/-0; `vllm/model_executor/models/qwen3_vl.py` modified +13/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48420 - [Bugfix] Fix Qwen3-Omni crash on video with no audio track when use_audio_in_video=True

- 链接: https://github.com/vllm-project/vllm/pull/48420
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `6a9109d865d8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+57/-1，可读 patch 83 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +18/-1 (19 lines); hunks: -508,6 +508,20 @@ def _call_hf_processor(; -911,7 +925,10 @@ def _apply_hf_processor_mm_only(; symbols: _call_hf_processor, _apply_hf_processor_mm_only，涉及 `_call_hf_processor, _apply_hf_processor_mm_only`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +7/-0 (7 lines); hunks: -1224,6 +1224,13 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) ->...; symbols: pad_to_hop_length，涉及 `pad_to_hop_length`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +18/-1 (19 lines); hunks: -508,6 +508,20 @@ def _call_hf_processor(; -911,7 +925,10 @@ def _apply_hf_processor_mm_only(; symbols: _call_hf_processor, _apply_hf_processor_mm_only
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +7/-0 (7 lines); hunks: -1224,6 +1224,13 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) ->...; symbols: pad_to_hop_length
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -508,6 +508,20 @@ def _call_hf_processor(
+        elif (
+            mm_kwargs.get("use_audio_in_video")
+            and "audio" not in mm_data
+            and mm_data.get("videos")
+        ):
+            # A subclass (e.g. Qwen3-Omni) may have already popped "audios"
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1224,6 +1224,13 @@ def pad_to_hop_length(x: np.ndarray, hop_length: int) -> np.ndarray:
+        elif mm_kwargs.get("use_audio_in_video") and mm_data.get("videos"):
+            # mm_data can be empty on a multimodal-processor-cache hit, where
+            # there's nothing to (re-)process this call and the real result
+            # comes from the cache — not a genuine "no audio" case.
+            raise ValueError(
+                "Video doesn't have audio track with `audio_in_video=True`"
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +18/-1; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +7/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_audio_in_video.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40116 - Add torch compile for qwen3_vl encoder

- 链接: https://github.com/vllm-project/vllm/pull/40116
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `653ebb52dffd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+22/-1，可读 patch 44 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +22/-1 (23 lines); hunks: -48,7 +48,10; -356,6 +359,13 @@ def pos_embed_interpolate_native(; symbols: pos_embed_interpolate_native, Qwen3_VisionPatchEmbed, __init__, forward，涉及 `pos_embed_interpolate_native, Qwen3_VisionPatchEmbed, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +22/-1 (23 lines); hunks: -48,7 +48,10; -356,6 +359,13 @@ def pos_embed_interpolate_native(; symbols: pos_embed_interpolate_native, Qwen3_VisionPatchEmbed, __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -48,7 +48,10 @@
-from vllm.compilation.decorators import support_torch_compile
+from vllm.compilation.decorators import (
+    should_torch_compile_mm_encoder,
+    support_torch_compile,
+)
@@ -356,6 +359,13 @@ def pos_embed_interpolate_native(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +22/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52560 - [Model] Add Qwen3-Omni DSpark support

- 链接: https://github.com/vllm-project/vllm/pull/52560
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `2f55ef254c70`；保留自原 history/skill 显式引用
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+731/-22，可读 patch 952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_omni.py` modified +171/-1 (172 lines); hunks: -1,9 +1,13; -218,5 +222,171 @@ def test_qwen3_omni_get_updates_use_audio_in_video(; symbols: test_qwen3_omni_get_updates_use_audio_in_video, test_qwen3_omni_exposes_eagle3_to_its_text_backbone, DummyBackbone, __init__，涉及 `test_qwen3_omni_get_updates_use_audio_in_video, test_qwen3_omni_exposes_eagle3_to_its_text_backbone, DummyBackbone`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +11/-1 (12 lines); hunks: -83,6 +83,7; -1067,7 +1068,7 @@ def forward(; symbols: forward, Qwen3OmniMoeThinkerForConditionalGeneration，涉及 `forward, Qwen3OmniMoeThinkerForConditionalGeneration`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni.py` modified +171/-1 (172 lines); hunks: -1,9 +1,13; -218,5 +222,171 @@ def test_qwen3_omni_get_updates_use_audio_in_video(; symbols: test_qwen3_omni_get_updates_use_audio_in_video, test_qwen3_omni_exposes_eagle3_to_its_text_backbone, DummyBackbone, __init__
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +11/-1 (12 lines); hunks: -83,6 +83,7; -1067,7 +1068,7 @@ def forward(; symbols: forward, Qwen3OmniMoeThinkerForConditionalGeneration
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni.py
@@ -1,9 +1,13 @@
-from unittest.mock import Mock
+from contextlib import nullcontext
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
+import torch
+import torch.nn as nn
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -83,6 +83,7 @@
+    SupportsEagle3,
@@ -1067,7 +1068,7 @@ def forward(
-    ) -> torch.Tensor | IntermediateTensors:
+    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
@@ -1078,6 +1079,9 @@ def forward(
+        aux_hidden_states = self._maybe_add_hidden_state(
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_omni.py` modified +171/-1
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +11/-1
- 验证与风险: diff 自带测试面 `tests/model_executor/test_qwen3_omni.py`, `tests/models/registry.py`, `tests/test_config.py`, `tests/transformers_utils/test_speculators_dspark_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52786 - [LoRA] Add Qwen3-Omni multimodal LoRA support

- 链接: https://github.com/vllm-project/vllm/pull/52786
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `460c08bc8a52`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+40/-7，可读 patch 125 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +40/-7 (47 lines); hunks: -66,7 +66,11; -84,6 +88,7; symbols: __init__, forward, Qwen3OmniMoeAudioEncoder, _process_audio_input，涉及 `__init__, forward, Qwen3OmniMoeAudioEncoder`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +40/-7 (47 lines); hunks: -66,7 +66,11; -84,6 +88,7; symbols: __init__, forward, Qwen3OmniMoeAudioEncoder, _process_audio_input
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -66,7 +66,11 @@
-from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItems
+from vllm.multimodal.inputs import (
+    MultiModalFeatureSpec,
+    MultiModalKwargsItem,
+    MultiModalKwargsItems,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +40/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53557 - [Bugfix][LoRA] Enable tower/connector LoRA for Qwen3-Omni

- 链接: https://github.com/vllm-project/vllm/pull/53557
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `f6130145c827`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-0 (1 lines); hunks: -1597,6 +1597,7 @@ class Qwen3OmniMoeThinkerForConditionalGeneration(; symbols: Qwen3OmniMoeThinkerForConditionalGeneration，涉及 `Qwen3OmniMoeThinkerForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-0 (1 lines); hunks: -1597,6 +1597,7 @@ class Qwen3OmniMoeThinkerForConditionalGeneration(; symbols: Qwen3OmniMoeThinkerForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1597,6 +1597,7 @@ class Qwen3OmniMoeThinkerForConditionalGeneration(
+    supports_tower_connector_lora: bool = True
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50858 - [BugFix] Disable TP for Qwen3-Omni audio encoder when heads % TP != 0

- 链接: https://github.com/vllm-project/vllm/pull/50858
- 状态/时间: merged / 2026-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `738bc8811ae3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-1，可读 patch 31 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-1 (9 lines); hunks: -196,8 +196,13 @@ def __init__(; -214,13 +219,15 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-1 (9 lines); hunks: -196,8 +196,13 @@ def __init__(; -214,13 +219,15 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -196,8 +196,13 @@ def __init__(
+        # Audio encoder uses 20 heads. Shard across TP when divisible
+        # (e.g. TP=2/4); otherwise keep unreplicated (e.g. TP=8).
-        self.num_local_heads = self.num_heads // tp_size
+        self.disable_tp = self.num_heads % tp_size != 0
+        self.num_local_heads = (
+            self.num_heads if self.disable_tp else self.num_heads // tp_size
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +8/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54346 - [Bugfix][Multimodal] Release Qwen2.5-VL and Qwen3-VL RoPE caches with the model

- 链接: https://github.com/vllm-project/vllm/pull/54346
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `b016ed8ea3dd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+20/-7，可读 patch 97 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +10/-4 (14 lines); hunks: -110,6 +110,7; -581,6 +582,7 @@ def __init__(; symbols: __init__, dtype, device, rot_pos_ids，涉及 `__init__, dtype, device`；`vllm/model_executor/models/qwen2_5_vl.py` modified +10/-3 (13 lines); hunks: -27,7 +27,7; -82,6 +82,7; symbols: __init__, get_window_index_thw, get_rope_by_thw, compute_attn_mask_seqlen，涉及 `__init__, get_window_index_thw, get_rope_by_thw`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +10/-4 (14 lines); hunks: -110,6 +110,7; -581,6 +582,7 @@ def __init__(; symbols: __init__, dtype, device, rot_pos_ids
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +10/-3 (13 lines); hunks: -27,7 +27,7; -82,6 +82,7; symbols: __init__, get_window_index_thw, get_rope_by_thw, compute_attn_mask_seqlen
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -110,6 +110,7 @@
+from vllm.utils.cache import LRUCache
@@ -581,6 +582,7 @@ def __init__(
+        self._rot_pos_ids_cache = LRUCache(capacity=1024)
@@ -672,9 +674,11 @@ def dtype(self) -> torch.dtype:
-    @staticmethod
-    @lru_cache(maxsize=1024)
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -27,7 +27,7 @@
-from functools import lru_cache, partial
+from functools import partial
@@ -82,6 +82,7 @@
+from vllm.utils.cache import LRUCache
@@ -647,6 +648,7 @@ def __init__(
+        self._rope_by_thw_cache = LRUCache(capacity=1024)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +10/-4; `vllm/model_executor/models/qwen2_5_vl.py` modified +10/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54380 - [Model] Honor cap_pixels_per_frame in Qwen3-VL memory profiling

- 链接: https://github.com/vllm-project/vllm/pull/54380
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `4f78a8fdd0b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+66/-1，可读 patch 85 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +43/-0 (43 lines); hunks: -184,3 +184,46 @@ def test_processor_multi_video_list_kwargs(; symbols: test_processor_multi_video_list_kwargs, test_dummy_video_spreads_budget_when_frame_cap_enabled，涉及 `test_processor_multi_video_list_kwargs, test_dummy_video_spreads_budget_when_frame_cap_enabled`；`vllm/model_executor/models/qwen3_vl.py` modified +23/-1 (24 lines); hunks: -111,7 +111,7; -1140,6 +1140,28 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen3_vl.py` modified +43/-0 (43 lines); hunks: -184,3 +184,46 @@ def test_processor_multi_video_list_kwargs(; symbols: test_processor_multi_video_list_kwargs, test_dummy_video_spreads_budget_when_frame_cap_enabled
  - `vllm/model_executor/models/qwen3_vl.py` modified +23/-1 (24 lines); hunks: -111,7 +111,7; -1140,6 +1140,28 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen3_vl.py
@@ -184,3 +184,46 @@ def test_processor_multi_video_list_kwargs(
+@pytest.mark.parametrize("model_id", [MODEL_ID])
+def test_dummy_video_spreads_budget_when_frame_cap_enabled(model_id: str) -> None:
+    """Regression test for memory profiling with ``cap_pixels_per_frame``.
+    With the HF per-frame pixel cap enabled (transformers#48071) and a
+    raised video budget, a 2-frame profiling dummy would be processed at
+    only 2 * cap pixels, underestimating the largest possible video (a
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -111,7 +111,7 @@
-from vllm.utils.math_utils import round_up
+from vllm.utils.math_utils import cdiv, round_up
@@ -1140,6 +1140,28 @@ def get_dummy_mm_data(
+        # With the HF processor's per-frame pixel cap enabled
+        # (cap_pixels_per_frame, huggingface/transformers#48071), a 2-frame
+        # dummy is processed at only 2 * cap pixels, so memory profiling
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +43/-0
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +23/-1
- 验证与风险: diff 自带测试面 `tests/models/multimodal/processing/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54886 - [Bugfix] Reject tokenizer-less Qwen VL processor init

- 链接: https://github.com/vllm-project/vllm/pull/54886
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`；关联提交 `8a728663c1c3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+14/-0，可读 patch 49 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_omni.py` modified +1/-0 (1 lines); hunks: -144,6 +144,7 @@ def test_qwen3_omni_get_updates_use_audio_in_video(; symbols: test_qwen3_omni_get_updates_use_audio_in_video，涉及 `test_qwen3_omni_get_updates_use_audio_in_video`；`vllm/multimodal/processing/processor.py` modified +10/-0 (10 lines); hunks: -8,6 +8,7; -1033,6 +1034,8 @@ class BaseMultiModalProcessor(ABC, Generic[_I]):; symbols: BaseMultiModalProcessor, __init__，涉及 `BaseMultiModalProcessor, __init__`；`vllm/model_executor/models/terratorch.py` modified +3/-0 (3 lines); hunks: -169,6 +169,9 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, TerratorchMultiModalProcessor, _get_mm_fields_config，涉及 `get_dummy_mm_data, TerratorchMultiModalProcessor, _get_mm_fields_config`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni.py` modified +1/-0 (1 lines); hunks: -144,6 +144,7 @@ def test_qwen3_omni_get_updates_use_audio_in_video(; symbols: test_qwen3_omni_get_updates_use_audio_in_video
  - `vllm/multimodal/processing/processor.py` modified +10/-0 (10 lines); hunks: -8,6 +8,7; -1033,6 +1034,8 @@ class BaseMultiModalProcessor(ABC, Generic[_I]):; symbols: BaseMultiModalProcessor, __init__
  - `vllm/model_executor/models/terratorch.py` modified +3/-0 (3 lines); hunks: -169,6 +169,9 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, TerratorchMultiModalProcessor, _get_mm_fields_config
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni.py
@@ -144,6 +144,7 @@ def test_qwen3_omni_get_updates_use_audio_in_video(
+    mock_ctx.tokenizer = mock_tokenizer
diff -- vllm/multimodal/processing/processor.py
@@ -8,6 +8,7 @@
+    ClassVar,
@@ -1033,6 +1034,8 @@ class BaseMultiModalProcessor(ABC, Generic[_I]):
+    requires_tokenizer: ClassVar[bool] = True
@@ -1042,6 +1045,13 @@ def __init__(
+        if self.requires_tokenizer and info.ctx.tokenizer is None:
+            raise ValueError(
diff -- vllm/model_executor/models/terratorch.py
@@ -169,6 +169,9 @@ def get_dummy_mm_data(
+    # Terratorch models, including Prithvi, consume tokenizer-free inputs.
+    requires_tokenizer = False
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_omni.py` modified +1/-0
  - runtime: `vllm/multimodal/processing/processor.py` modified +10/-0; `vllm/model_executor/models/terratorch.py` modified +3/-0
- 验证与风险: diff 自带测试面 `tests/model_executor/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55415 - [Perf][Multimodal] Avoid duplicate text embedding in Qwen2.5-Omni

- 链接: https://github.com/vllm-project/vllm/pull/55415
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `32601ef7a1ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-7，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-7 (12 lines); hunks: -1472,14 +1472,12 @@ def embed_input_ids(; symbols: embed_input_ids，涉及 `embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-7 (12 lines); hunks: -1472,14 +1472,12 @@ def embed_input_ids(; symbols: embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -1472,14 +1472,12 @@ def embed_input_ids(
-        inputs_embeds = self._embed_text_input_ids(
-            input_ids,
-            self.get_language_model().embed_input_ids,
-            is_multimodal=is_multimodal,
-        )
-            return inputs_embeds
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +5/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45900 - [ROCm][Perf] Fix Qwen3-vLLM audio encoder TP when heads are not divisible by TP size

- 链接: https://github.com/vllm-project/vllm/pull/45900
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `08b3e67b669d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+9/-6，可读 patch 54 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-6 (15 lines); hunks: -199,10 +199,9 @@ def __init__(; -218,16 +217,16 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-6 (15 lines); hunks: -199,10 +199,9 @@ def __init__(; -218,16 +217,16 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -199,10 +199,9 @@ def __init__(
-        self.disable_tp = self.num_heads % tp_size != 0
-        self.num_local_heads = (
-            self.num_heads if self.disable_tp else self.num_heads // tp_size
-        )
+        disable_tp = self.num_heads % tp_size != 0
+        effective_tp = 1 if disable_tp else tp_size
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56011 - [CI][Test][Spec Decode] Fix CI failure of Qwen3 Omni DSpark loader mock

- 链接: https://github.com/vllm-project/vllm/pull/56011
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`；关联提交 `95cf420ac171`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-1，可读 patch 13 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_omni.py` modified +2/-1 (3 lines); hunks: -347,10 +347,11 @@ def test_dspark_shares_target_embedding_with_smaller_draft...; symbols: test_dspark_shares_target_embedding_with_smaller_draft_vocabulary，涉及 `test_dspark_shares_target_embedding_with_smaller_draft_vocabulary`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni.py` modified +2/-1 (3 lines); hunks: -347,10 +347,11 @@ def test_dspark_shares_target_embedding_with_smaller_draft...; symbols: test_dspark_shares_target_embedding_with_smaller_draft_vocabulary
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni.py
@@ -347,10 +347,11 @@ def test_dspark_shares_target_embedding_with_smaller_draft_vocabulary():
-            draft_parallel_config=SimpleNamespace(),
+            draft_parallel_config=SimpleNamespace(tensor_parallel_size=1),
+        parallel_config=SimpleNamespace(tensor_parallel_size=1),
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_omni.py` modified +2/-1
- 验证与风险: diff 自带测试面 `tests/model_executor/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43272 - [Bugfix] Qwen3-VL(-MoE): pass architectures to with_hf_config for pipeline parallelism

- 链接: https://github.com/vllm-project/vllm/pull/43272
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `7d8d71e9897e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+8/-2，可读 patch 24 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +4/-1 (5 lines); hunks: -1892,7 +1892,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/qwen3_vl_moe.py` modified +4/-1 (5 lines); hunks: -275,7 +275,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +4/-1 (5 lines); hunks: -1892,7 +1892,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +4/-1 (5 lines); hunks: -275,7 +275,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1892,7 +1892,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
-                vllm_config=vllm_config.with_hf_config(config.text_config),
+                vllm_config=vllm_config.with_hf_config(
+                    config.text_config,
+                    architectures=["Qwen3ForCausalLM"],
+                ),
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -275,7 +275,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-                vllm_config=vllm_config.with_hf_config(config.text_config),
+                vllm_config=vllm_config.with_hf_config(
+                    config.text_config,
+                    architectures=["Qwen3MoeForCausalLM"],
+                ),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +4/-1; `vllm/model_executor/models/qwen3_vl_moe.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56600 - [CI] Fix Qwen3 Omni DSpark load test config

- 链接: https://github.com/vllm-project/vllm/pull/56600
- 状态/时间: merged / 2026-09-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`；关联提交 `fd7cd4b883e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-0，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_omni.py` modified +5/-0 (5 lines); hunks: -354,6 +354,7 @@ def test_dspark_shares_target_embedding_with_smaller_draft_v...; -368,6 +369,10 @@ def fake_replace(config, **changes):; symbols: test_dspark_shares_target_embedding_with_smaller_draft_vocabulary, fake_replace，涉及 `test_dspark_shares_target_embedding_with_smaller_draft_vocabulary, fake_replace`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni.py` modified +5/-0 (5 lines); hunks: -354,6 +354,7 @@ def test_dspark_shares_target_embedding_with_smaller_draft_v...; -368,6 +369,10 @@ def fake_replace(config, **changes):; symbols: test_dspark_shares_target_embedding_with_smaller_draft_vocabulary, fake_replace
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni.py
@@ -354,6 +354,7 @@ def test_dspark_shares_target_embedding_with_smaller_draft_vocabulary():
+        load_config=SimpleNamespace(),
@@ -368,6 +369,10 @@ def fake_replace(config, **changes):
+        patch(
+            "vllm.v1.worker.gpu.spec_decode.utils.get_pp_group",
+            return_value=SimpleNamespace(world_size=1),
+        ),
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_omni.py` modified +5/-0
- 验证与风险: diff 自带测试面 `tests/model_executor/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57044 - [CI] Keep Qwen3 Omni DSpark config fixture complete

- 链接: https://github.com/vllm-project/vllm/pull/57044
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`；关联提交 `2f46a1d9c6ab`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-1，可读 patch 17 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_omni.py` modified +2/-1 (3 lines); hunks: -10,6 +10,7; -371,7 +372,7 @@ def test_dspark_shares_target_embedding_with_smaller_draft_v...; symbols: test_dspark_shares_target_embedding_with_smaller_draft_vocabulary，涉及 `test_dspark_shares_target_embedding_with_smaller_draft_vocabulary`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni.py` modified +2/-1 (3 lines); hunks: -10,6 +10,7; -371,7 +372,7 @@ def test_dspark_shares_target_embedding_with_smaller_draft_v...; symbols: test_dspark_shares_target_embedding_with_smaller_draft_vocabulary
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni.py
@@ -10,6 +10,7 @@
+from vllm.config import ParallelConfig
@@ -371,7 +372,7 @@ def test_dspark_shares_target_embedding_with_smaller_draft_vocabulary():
-        parallel_config=SimpleNamespace(tensor_parallel_size=1),
+        parallel_config=ParallelConfig(),
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_omni.py` modified +2/-1
- 验证与风险: diff 自带测试面 `tests/model_executor/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47736 - [Bugfix][Qwen2.5-VL] Honor video fps for temporal M-RoPE

- 链接: https://github.com/vllm-project/vllm/pull/47736
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_qwen2_5_vl.py`, `tests/models/multimodal/processing/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`；关联提交 `a33b3bac5dad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+117/-8，可读 patch 261 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen2_5_vl.py` modified +67/-1 (68 lines); hunks: -41,12 +41,14; -72,9 +74,11; symbols: load_weights, Qwen2_5_VLDummyInputsBuilder, _get_dummy_videos, Qwen2_5_VLProcessingInfo，涉及 `load_weights, Qwen2_5_VLDummyInputsBuilder, _get_dummy_videos`；`tests/models/multimodal/processing/test_qwen2_vl.py` modified +32/-0 (32 lines); hunks: -1,6 +1,9; -208,6 +211,35 @@ def test_get_image_size_with_most_features(; symbols: test_get_image_size_with_most_features, _build_qwen2_5_vl_video_mm_data, test_qwen2_5_vl_video_fps_to_second_per_grid_ts，涉及 `test_get_image_size_with_most_features, _build_qwen2_5_vl_video_mm_data, test_qwen2_5_vl_video_fps_to_second_per_grid_ts`；`tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +7/-3 (10 lines); hunks: -4,10 +4,10; -81,7 +81,9 @@ def test_qwen2_5_vl_evs_functionality(; symbols: test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos，涉及 `test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +67/-1 (68 lines); hunks: -41,12 +41,14; -72,9 +74,11; symbols: load_weights, Qwen2_5_VLDummyInputsBuilder, _get_dummy_videos, Qwen2_5_VLProcessingInfo
  - `tests/models/multimodal/processing/test_qwen2_vl.py` modified +32/-0 (32 lines); hunks: -1,6 +1,9; -208,6 +211,35 @@ def test_get_image_size_with_most_features(; symbols: test_get_image_size_with_most_features, _build_qwen2_5_vl_video_mm_data, test_qwen2_5_vl_video_fps_to_second_per_grid_ts
  - `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +7/-3 (10 lines); hunks: -4,10 +4,10; -81,7 +81,9 @@ def test_qwen2_5_vl_evs_functionality(; symbols: test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -41,12 +41,14 @@
+from transformers.video_utils import VideoMetadata
+from vllm.config.multimodal import VideoDummyOptions
@@ -72,9 +74,11 @@
+    VideoItem,
+from vllm.multimodal.processing.processor import HFMultiModalInputs
@@ -102,8 +106,9 @@
diff -- tests/models/multimodal/processing/test_qwen2_vl.py
@@ -1,6 +1,9 @@
+from typing import Any
+import numpy as np
@@ -208,6 +211,35 @@ def test_get_image_size_with_most_features(
+def _build_qwen2_5_vl_video_mm_data(num_frames: int, fps: float) -> dict[str, Any]:
+    video = np.zeros((num_frames, 56, 56, 3), dtype=np.uint8)
+    metadata = {
diff -- tests/models/multimodal/generation/test_qwen2_5_vl.py
@@ -4,10 +4,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen2_5_vl.py` modified +67/-1
  - tests: `tests/models/multimodal/processing/test_qwen2_vl.py` modified +32/-0; `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +7/-3
- 验证与风险: diff 自带测试面 `tests/models/multimodal/generation/test_common.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py`, `tests/models/multimodal/generation/test_vit_cudagraph.py`, `tests/models/multimodal/processing/test_qwen2_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #58890 - [Bugfix][Model] Fix M-RoPE offset double-count in Qwen3-Omni

- 链接: https://github.com/vllm-project/vllm/pull/58890
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni_mrope.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `44198f577fe5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+202/-8，可读 patch 246 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_omni_mrope.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig, make_model，涉及 `_force_cpu_default_device, DummyVisionConfig, DummyConfig`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +4/-8 (12 lines); hunks: -2260,10 +2260,6 @@ def get_mrope_input_positions(; -2276,7 +2272,7 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions，涉及 `get_mrope_input_positions`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni_mrope.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig, make_model
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +4/-8 (12 lines); hunks: -2260,10 +2260,6 @@ def get_mrope_input_positions(; -2276,7 +2272,7 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni_mrope.py
@@ -0,0 +1,198 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import dataclasses
+from dataclasses import dataclass
+import pytest
+import torch
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -2260,10 +2260,6 @@ def get_mrope_input_positions(
-            bos_pos = np.broadcast_to(np.array([st_idx]), (3, 1))
-            llm_pos_ids_list.append(bos_pos)
-            st_idx += 1
@@ -2276,7 +2272,7 @@ def get_mrope_input_positions(
-                st = offset + 1 + audio_tokens + 1
+                st = offset + audio_tokens + 1
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_omni_mrope.py` added +198/-0
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +4/-8
- 验证与风险: diff 自带测试面 `tests/model_executor/test_qwen3_omni_mrope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52824 - [Model] Declare SupportsEagle3 on Qwen3ASRForConditionalGeneration

- 链接: https://github.com/vllm-project/vllm/pull/52824
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`；关联提交 `b1f229fb75dd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_asr.py` modified +2/-0 (2 lines); hunks: -39,6 +39,7; -345,6 +346,7 @@ class Qwen3ASRForConditionalGeneration(; symbols: Qwen3ASRForConditionalGeneration，涉及 `Qwen3ASRForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_asr.py` modified +2/-0 (2 lines); hunks: -39,6 +39,7; -345,6 +346,7 @@ class Qwen3ASRForConditionalGeneration(; symbols: Qwen3ASRForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -39,6 +39,7 @@
+    SupportsEagle3,
@@ -345,6 +346,7 @@ class Qwen3ASRForConditionalGeneration(
+    SupportsEagle3,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_asr.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_asr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #59842 - [Bugfix][Model] Fix Qwen3-Omni interleaved M-RoPE boundary positions

- 链接: https://github.com/vllm-project/vllm/pull/59842
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni_mrope.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `8c417a2dae64`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+36/-17，可读 patch 81 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_omni_mrope.py` modified +33/-15 (48 lines); hunks: -145,27 +145,45 @@ def test_mrope_positions_video_at_prompt_end():; symbols: test_mrope_positions_video_at_prompt_end, test_mrope_positions_audio_in_video_at_prompt_end, test_mrope_positions_audio_in_video_boundaries, test_mrope_positions_image_then_text，涉及 `test_mrope_positions_video_at_prompt_end, test_mrope_positions_audio_in_video_at_prompt_end, test_mrope_positions_audio_in_video_boundaries`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +3/-2 (5 lines); hunks: -2311,16 +2311,17 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions，涉及 `get_mrope_input_positions`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_omni_mrope.py` modified +33/-15 (48 lines); hunks: -145,27 +145,45 @@ def test_mrope_positions_video_at_prompt_end():; symbols: test_mrope_positions_video_at_prompt_end, test_mrope_positions_audio_in_video_at_prompt_end, test_mrope_positions_audio_in_video_boundaries, test_mrope_positions_image_then_text
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +3/-2 (5 lines); hunks: -2311,16 +2311,17 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_omni_mrope.py
@@ -145,27 +145,45 @@ def test_mrope_positions_video_at_prompt_end():
-def test_mrope_positions_audio_in_video_at_prompt_end():
+@pytest.mark.parametrize("num_videos", [1, 2])
+@pytest.mark.parametrize("trailing_tokens", [0, 3])
+def test_mrope_positions_audio_in_video_boundaries(num_videos, trailing_tokens):
+    """Interleaved BOS/EOS positions and decode delta match Qwen3-Omni HF."""
-    # video grid (1, 2, 2) -> 4 video tokens; audio_feature_length=16 -> 2
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -2311,16 +2311,17 @@ def get_mrope_input_positions(
-                    audio_bos_pos = np.broadcast_to(np.array([st_idx - 1]), (3, 1))
+                    audio_bos_pos = np.broadcast_to(np.array([st_idx]), (3, 1))
+                    st_idx += 1
-                    llm_pos_ids_list.append(eos_pos)
+                    llm_pos_ids_list.append(eos_pos + 1)
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_omni_mrope.py` modified +33/-15
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_qwen3_omni_mrope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #59853 - [Model] Drop the 4x M-RoPE cache headroom for Qwen3-VL, Qwen3.5 and Qwen3.8

- 链接: https://github.com/vllm-project/vllm/pull/59853
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `a98247ab4db6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+56/-6，可读 patch 275 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +20/-2 (22 lines); hunks: -52,7 +52,7; -148,7 +148,7; symbols: get_video_repl, mrope_positions_factor, Qwen3VLDecoderLayer, __init__，涉及 `get_video_repl, mrope_positions_factor, Qwen3VLDecoderLayer`；`vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-0 (2 lines); hunks: -56,6 +56,7; -73,6 +74,7 @@ def __init__(self, vllm_config: VllmConfig, prefix: str = "")...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +20/-2 (22 lines); hunks: -52,7 +52,7; -148,7 +148,7; symbols: get_video_repl, mrope_positions_factor, Qwen3VLDecoderLayer, __init__
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-0 (2 lines); hunks: -56,6 +56,7; -73,6 +74,7 @@ def __init__(self, vllm_config: VllmConfig, prefix: str = "")...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -52,7 +52,7 @@
-from vllm.config import VllmConfig
+from vllm.config import VllmConfig, get_current_vllm_config
@@ -148,7 +148,7 @@
-from .qwen3 import Qwen3ForCausalLM, Qwen3Model
+from .qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3Model
@@ -1748,6 +1748,22 @@ def get_video_repl(
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -56,6 +56,7 @@
+    mrope_positions_factor,
@@ -73,6 +74,7 @@ def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
+            mrope_positions_factor=mrope_positions_factor(vllm_config),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +20/-2; `vllm/model_executor/models/qwen3_vl_moe.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57146 - [Bugfix][Multimodal] Fix Qwen3-ASR audio preprocessing parity

- 链接: https://github.com/vllm-project/vllm/pull/57146
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_asr.py`, `vllm/model_executor/models/qwen3_asr.py`；关联提交 `f7a3a7265f51`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+243/-242，可读 patch 550 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/transformers_utils/processors/qwen3_asr.py` removed +0/-229 (229 lines); hunks: -1,229 +0,0; symbols: Qwen3ASRProcessorKwargs, _get_feat_extract_output_lengths, Qwen3ASRProcessor, __init__，涉及 `Qwen3ASRProcessorKwargs, _get_feat_extract_output_lengths, Qwen3ASRProcessor`；`tests/models/multimodal/processing/test_qwen3_asr.py` added +181/-0 (181 lines); hunks: -0,0 +1,181; symbols: asr_processor, test_audio_processing_matches_hf, test_audio_processing_cache_is_batch_independent, test_text_only_processing，涉及 `asr_processor, test_audio_processing_matches_hf, test_audio_processing_cache_is_batch_independent`；`vllm/model_executor/models/qwen3_asr.py` modified +62/-11 (73 lines); hunks: -29,6 +29,7; -54,7 +55,6; symbols: get_hf_config, get_hf_processor, get_feature_extractor, get_supported_mm_limits，涉及 `get_hf_config, get_hf_processor, get_feature_extractor`。
- 代码 diff 细节:
  - `vllm/transformers_utils/processors/qwen3_asr.py` removed +0/-229 (229 lines); hunks: -1,229 +0,0; symbols: Qwen3ASRProcessorKwargs, _get_feat_extract_output_lengths, Qwen3ASRProcessor, __init__
  - `tests/models/multimodal/processing/test_qwen3_asr.py` added +181/-0 (181 lines); hunks: -0,0 +1,181; symbols: asr_processor, test_audio_processing_matches_hf, test_audio_processing_cache_is_batch_independent, test_text_only_processing
  - `vllm/model_executor/models/qwen3_asr.py` modified +62/-11 (73 lines); hunks: -29,6 +29,7; -54,7 +55,6; symbols: get_hf_config, get_hf_processor, get_feature_extractor, get_supported_mm_limits
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/processors/qwen3_asr.py
@@ -1,229 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-# ruff: noqa
-# mypy: ignore-errors
-# coding=utf-8
-# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
diff -- tests/models/multimodal/processing/test_qwen3_asr.py
@@ -0,0 +1,181 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Qwen3-ASR preprocessing must preserve its HF processor's audio inputs."""
+import numpy as np
+import pytest
+import torch
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -29,6 +29,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/transformers_utils/processors/qwen3_asr.py` removed +0/-229; `vllm/model_executor/models/qwen3_asr.py` modified +62/-11
  - tests: `tests/models/multimodal/processing/test_qwen3_asr.py` added +181/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen3_asr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #61064 - [Model] Support Cloudflare/clef-omni on /v1/systemone

- 链接: https://github.com/vllm-project/vllm/pull/61064
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/pooling/test_clef_omni.py`, `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/clef_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `092c35dd155d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+1592/-69，可读 patch 2027 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/clef_omni.py` added +437/-0 (437 lines); hunks: -0,0 +1,437; symbols: segment_mean, SchemaIndices, EvidenceRoutingLayer, __init__，涉及 `segment_mean, SchemaIndices, EvidenceRoutingLayer`；`tests/models/multimodal/pooling/test_clef_omni.py` added +168/-0 (168 lines); hunks: -0,0 +1,168; symbols: reference_logits, pooler, schema, test_pooler_matches_reference，涉及 `reference_logits, pooler, schema`；`tests/models/multimodal/processing/test_qwen3_omni.py` modified +30/-0 (30 lines); hunks: -108,3 +108,33 @@ def get_token_count(duration: float) -> int:; symbols: get_token_count, test_audio_in_video_follows_requested_fps，涉及 `get_token_count, test_audio_in_video_follows_requested_fps`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-2 (11 lines); hunks: -83,6 +83,7; -1498,8 +1499,12 @@ def get_replacement_qwen2_use_audio_in_video(item_idx: int):; symbols: get_replacement_qwen2_use_audio_in_video, embed_input_ids，涉及 `get_replacement_qwen2_use_audio_in_video, embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/clef_omni.py` added +437/-0 (437 lines); hunks: -0,0 +1,437; symbols: segment_mean, SchemaIndices, EvidenceRoutingLayer, __init__
  - `tests/models/multimodal/pooling/test_clef_omni.py` added +168/-0 (168 lines); hunks: -0,0 +1,168; symbols: reference_logits, pooler, schema, test_pooler_matches_reference
  - `tests/models/multimodal/processing/test_qwen3_omni.py` modified +30/-0 (30 lines); hunks: -108,3 +108,33 @@ def get_token_count(duration: float) -> int:; symbols: get_token_count, test_audio_in_video_follows_requested_fps
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-2 (11 lines); hunks: -83,6 +83,7; -1498,8 +1499,12 @@ def get_replacement_qwen2_use_audio_in_video(item_idx: int):; symbols: get_replacement_qwen2_use_audio_in_video, embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/clef_omni.py
@@ -0,0 +1,437 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Clef-Omni (https://huggingface.co/Cloudflare/clef-omni).
+The Qwen3-Omni thinker with a joint schema head that scores every option of
+every question in one forward pass. The head reads the final hidden states of
+the whole prompt, so it runs as a ``token_classify`` pooler.
diff -- tests/models/multimodal/pooling/test_clef_omni.py
@@ -0,0 +1,168 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The Clef-Omni pooler against a port of the checkpoint's joint schema head,
+which loops over questions where the pooler batches them."""
+import math
+from types import SimpleNamespace
diff -- tests/models/multimodal/processing/test_qwen3_omni.py
@@ -108,3 +108,33 @@ def get_token_count(duration: float) -> int:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/clef_omni.py` added +437/-0; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-2
  - tests: `tests/models/multimodal/pooling/test_clef_omni.py` added +168/-0; `tests/models/multimodal/processing/test_qwen3_omni.py` modified +30/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/pooling/test_clef_omni.py`, `tests/models/multimodal/processing/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #60979 - [Bugfix][Model][Rust Frontend] Qwen3_ASR: Handle ragged Qwen audio batches from Rust frontend

- 链接: https://github.com/vllm-project/vllm/pull/60979
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_asr.py`；关联提交 `426f3bd36b94`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+11/-7，可读 patch 41 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +7/-5 (12 lines); hunks: -132,11 +132,11 @@ def _get_feature_tensor(feature: MultiModalFeatureSpec, ke...; -920,8 +920,10 @@ def _parse_and_validate_audio_input(; symbols: _get_feature_tensor, unpad_and_flat_audio_features, _parse_and_validate_audio_input，涉及 `_get_feature_tensor, unpad_and_flat_audio_features, _parse_and_validate_audio_input`；`vllm/model_executor/models/qwen3_asr.py` modified +4/-2 (6 lines); hunks: -478,8 +478,10 @@ def _parse_and_validate_audio_input(; symbols: _parse_and_validate_audio_input，涉及 `_parse_and_validate_audio_input`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +7/-5 (12 lines); hunks: -132,11 +132,11 @@ def _get_feature_tensor(feature: MultiModalFeatureSpec, ke...; -920,8 +920,10 @@ def _parse_and_validate_audio_input(; symbols: _get_feature_tensor, unpad_and_flat_audio_features, _parse_and_validate_audio_input
  - `vllm/model_executor/models/qwen3_asr.py` modified +4/-2 (6 lines); hunks: -478,8 +478,10 @@ def _parse_and_validate_audio_input(; symbols: _parse_and_validate_audio_input
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -132,11 +132,11 @@ def _get_feature_tensor(feature: MultiModalFeatureSpec, key: str) -> torch.Tenso
-    input_audio_features: torch.Tensor,
+    input_audio_features: torch.Tensor | Sequence[torch.Tensor],
-    """Unpad and flatten batched audio features."""
-    if len(audio_feature_lengths) != input_audio_features.size(0):
+    """Unpad and flatten stacked or ragged per-audio features."""
+    if len(audio_feature_lengths) != len(input_audio_features):
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -478,8 +478,10 @@ def _parse_and_validate_audio_input(
-        # from python's shape [n_mels, batch_size * seq_len]
-        if (
+        # from python's shape [n_mels, batch_size * seq_len].
+        # Requests with different padded lengths are batched as a
+        # list of [n_mels, padded_seq_len] tensors.
+        if isinstance(input_audio_features, (list, tuple)) or (
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +7/-5; `vllm/model_executor/models/qwen3_asr.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_asr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63274 - [UX] Remove `--hf-overrides` necessity for Qwen3-ASR-ForceAligner

- 链接: https://github.com/vllm-project/vllm/pull/63274
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py`, `vllm/model_executor/models/qwen3_asr_forced_aligner.py`；关联提交 `a9b727a6122a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+15/-14，可读 patch 71 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py` modified +0/-5 (5 lines); hunks: -35,11 +35,6 @@ def test_qwen3_forced_aligner(; symbols: test_qwen3_forced_aligner，涉及 `test_qwen3_forced_aligner`；`vllm/model_executor/models/qwen3_asr_forced_aligner.py` modified +0/-3 (3 lines); hunks: -41,9 +41,6 @@ class Qwen3ASRForcedAlignerForTokenClassification(; symbols: Qwen3ASRForcedAlignerForTokenClassification，涉及 `Qwen3ASRForcedAlignerForTokenClassification`。
- 代码 diff 细节:
  - `tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py` modified +0/-5 (5 lines); hunks: -35,11 +35,6 @@ def test_qwen3_forced_aligner(; symbols: test_qwen3_forced_aligner
  - `vllm/model_executor/models/qwen3_asr_forced_aligner.py` modified +0/-3 (3 lines); hunks: -41,9 +41,6 @@ class Qwen3ASRForcedAlignerForTokenClassification(; symbols: Qwen3ASRForcedAlignerForTokenClassification
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py
@@ -35,11 +35,6 @@ def test_qwen3_forced_aligner(
-        hf_overrides={
-            "architectures": [
-                "Qwen3ASRForcedAlignerForTokenClassification",
-            ],
-        },
diff -- vllm/model_executor/models/qwen3_asr_forced_aligner.py
@@ -41,9 +41,6 @@ class Qwen3ASRForcedAlignerForTokenClassification(
-            hf_overrides={
-                "architectures": ["Qwen3ASRForcedAlignerForTokenClassification"]
-            },
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py` modified +0/-5
  - runtime: `vllm/model_executor/models/qwen3_asr_forced_aligner.py` modified +0/-3
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64984 - [Bugfix][MM] Keep FlashInfer cu_seqlens halves aligned in Qwen3-VL encoder CUDA graph replay

- 链接: https://github.com/vllm-project/vllm/pull/64984
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `45fc9fd0485d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+108/-0，可读 patch 133 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +16/-0 (16 lines); hunks: -120,6 +120,7; -144,6 +145,8; symbols: get_encoder_cudagraph_config，涉及 `get_encoder_cudagraph_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +16/-0 (16 lines); hunks: -120,6 +120,7; -144,6 +145,8; symbols: get_encoder_cudagraph_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -120,6 +120,7 @@
+from vllm.v1.attention.backends.registry import AttentionBackendEnum
@@ -144,6 +145,8 @@
+    _pad_cumulative_seqlens_buffer,
+    _pad_flashinfer_cu_seqlens_buffer,
@@ -2146,6 +2149,19 @@ def get_encoder_cudagraph_config(self):
+            # FlashInfer packs the q/k/o and v offsets into one cu_seqlens
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +16/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #66017 - [Bugfix][Qwen3-Omni] Size the video encoder budget from the processor's video limits

- 链接: https://github.com/vllm-project/vllm/pull/66017
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/clef_omni.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `9465d04afc87`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+182/-6，可读 patch 249 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_qwen3_omni.py` modified +98/-0 (98 lines); hunks: -138,3 +138,101 @@ def test_audio_in_video_follows_requested_fps(model_id: st...; symbols: test_audio_in_video_follows_requested_fps, _create_video_processor, _num_video_embeds, test_video_budget_reaches_max_model_len，涉及 `test_audio_in_video_follows_requested_fps, _create_video_processor, _num_video_embeds`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +74/-5 (79 lines); hunks: -39,15 +39,17; -72,7 +74,7; symbols: get_data_parser, get_supported_mm_limits, get_video_size_with_most_features, get_num_frames_with_most_features，涉及 `get_data_parser, get_supported_mm_limits, get_video_size_with_most_features`；`vllm/model_executor/models/clef_omni.py` modified +10/-1 (11 lines); hunks: -15,6 +15,7; -58,6 +59,14 @@ def _cap_video(item: Any) -> Any:; symbols: _cap_video, ClefOmniProcessingInfo, get_video_size_with_most_features, ClefOmniMultiModalProcessor，涉及 `_cap_video, ClefOmniProcessingInfo, get_video_size_with_most_features`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen3_omni.py` modified +98/-0 (98 lines); hunks: -138,3 +138,101 @@ def test_audio_in_video_follows_requested_fps(model_id: st...; symbols: test_audio_in_video_follows_requested_fps, _create_video_processor, _num_video_embeds, test_video_budget_reaches_max_model_len
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +74/-5 (79 lines); hunks: -39,15 +39,17; -72,7 +74,7; symbols: get_data_parser, get_supported_mm_limits, get_video_size_with_most_features, get_num_frames_with_most_features
  - `vllm/model_executor/models/clef_omni.py` modified +10/-1 (11 lines); hunks: -15,6 +15,7; -58,6 +59,14 @@ def _cap_video(item: Any) -> Any:; symbols: _cap_video, ClefOmniProcessingInfo, get_video_size_with_most_features, ClefOmniMultiModalProcessor
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen3_omni.py
@@ -138,3 +138,101 @@ def test_audio_in_video_follows_requested_fps(model_id: str) -> None:
+def _create_video_processor(
+    max_model_len: int,
+    mm_processor_kwargs: dict[str, Any] | None = None,
+    model_id: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct",
+):
+    ctx = build_model_context(
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -39,15 +39,17 @@
+    Qwen3OmniMoeProcessorKwargs,
+from vllm.config.multimodal import MultiModalDummyOptions
-from vllm.inputs import PromptType, TextPrompt
+from vllm.inputs import MultiModalDataDict, PromptType, TextPrompt
@@ -72,7 +74,7 @@
-from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
diff -- vllm/model_executor/models/clef_omni.py
@@ -15,6 +15,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_qwen3_omni.py` modified +98/-0
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +74/-5; `vllm/model_executor/models/clef_omni.py` modified +10/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66097 - [Model] Use the upstream config for Qwen3-ASR

- 链接: https://github.com/vllm-project/vllm/pull/66097
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_asr_forced_aligner.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `fae0ac86ad16`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+25/-487，可读 patch 622 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/transformers_utils/configs/qwen3_asr.py` removed +0/-455 (455 lines); hunks: -1,455 +0,0; symbols: Qwen3ASRAudioEncoderConfig, to, __init__, Qwen3ASRTextConfig，涉及 `Qwen3ASRAudioEncoderConfig, to, __init__`；`vllm/model_executor/models/qwen3_asr.py` modified +6/-11 (17 lines); hunks: -28,6 +28,7; -88,10 +89,6; symbols: _get_feat_extract_output_lengths, Qwen3ASRProcessingInfo, get_hf_config, get_hf_processor，涉及 `_get_feat_extract_output_lengths, Qwen3ASRProcessingInfo, get_hf_config`；`vllm/model_executor/models/qwen3_asr_forced_aligner.py` modified +2/-3 (5 lines); hunks: -65,21 +65,20 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +2/-1 (3 lines); hunks: -364,7 +364,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/transformers_utils/configs/qwen3_asr.py` removed +0/-455 (455 lines); hunks: -1,455 +0,0; symbols: Qwen3ASRAudioEncoderConfig, to, __init__, Qwen3ASRTextConfig
  - `vllm/model_executor/models/qwen3_asr.py` modified +6/-11 (17 lines); hunks: -28,6 +28,7; -88,10 +89,6; symbols: _get_feat_extract_output_lengths, Qwen3ASRProcessingInfo, get_hf_config, get_hf_processor
  - `vllm/model_executor/models/qwen3_asr_forced_aligner.py` modified +2/-3 (5 lines); hunks: -65,21 +65,20 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +2/-1 (3 lines); hunks: -364,7 +364,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/configs/qwen3_asr.py
@@ -1,455 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-# ruff: noqa
-# mypy: ignore-errors
-# coding=utf-8
-# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -28,6 +28,7 @@
+from transformers import Qwen3ASRConfig
@@ -88,10 +89,6 @@
-from vllm.transformers_utils.configs.qwen3_asr import (
-    Qwen3ASRConfig,
-    Qwen3ASRThinkerConfig,
-)
diff -- vllm/model_executor/models/qwen3_asr_forced_aligner.py
@@ -65,21 +65,20 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/transformers_utils/configs/qwen3_asr.py` removed +0/-455; `vllm/model_executor/models/qwen3_asr.py` modified +6/-11; `vllm/model_executor/models/qwen3_asr_forced_aligner.py` modified +2/-3; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/transformers_utils/configs/qwen3_asr.py`, `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_asr_forced_aligner.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #66190 - [Bugfix][Qwen2.5-Omni] Size the video encoder budget from the processor's video limits

- 链接: https://github.com/vllm-project/vllm/pull/66190
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen2_5_omni.py`, `tests/models/multimodal/processing/test_qwen3_omni.py`, `vllm/model_executor/models/clef_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `73d0083d2820`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+325/-87，可读 patch 540 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_qwen2_5_omni.py` added +148/-0 (148 lines); hunks: -0,0 +1,148; symbols: _create_video_processor, _num_video_embeds, test_video_budget_reaches_max_model_len, test_fps_sampled_video_fits_video_budget，涉及 `_create_video_processor, _num_video_embeds, test_video_budget_reaches_max_model_len`；`vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +92/-9 (101 lines); hunks: -40,12 +40,14; -79,6 +81,7; symbols: _parse_video_data, Qwen2_5OmniThinkerProcessingInfo, get_hf_config, get_target_channels，涉及 `_parse_video_data, Qwen2_5OmniThinkerProcessingInfo, get_hf_config`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-75 (84 lines); hunks: -46,10 +46,9; -74,7 +73,7; symbols: __init__, Qwen3OmniMoeThinkerProcessingInfo, get_hf_config, get_data_parser，涉及 `__init__, Qwen3OmniMoeThinkerProcessingInfo, get_hf_config`；`tests/models/multimodal/processing/test_qwen3_omni.py` modified +62/-0 (62 lines); hunks: -227,6 +227,68 @@ def test_video_canvas_matches_processed_frame_budget(; symbols: test_video_canvas_matches_processed_frame_budget, test_dummy_video_follows_size_hint, test_image_budget_is_unchanged，涉及 `test_video_canvas_matches_processed_frame_budget, test_dummy_video_follows_size_hint, test_image_budget_is_unchanged`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen2_5_omni.py` added +148/-0 (148 lines); hunks: -0,0 +1,148; symbols: _create_video_processor, _num_video_embeds, test_video_budget_reaches_max_model_len, test_fps_sampled_video_fits_video_budget
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +92/-9 (101 lines); hunks: -40,12 +40,14; -79,6 +81,7; symbols: _parse_video_data, Qwen2_5OmniThinkerProcessingInfo, get_hf_config, get_target_channels
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-75 (84 lines); hunks: -46,10 +46,9; -74,7 +73,7; symbols: __init__, Qwen3OmniMoeThinkerProcessingInfo, get_hf_config, get_data_parser
  - `tests/models/multimodal/processing/test_qwen3_omni.py` modified +62/-0 (62 lines); hunks: -227,6 +227,68 @@ def test_video_canvas_matches_processed_frame_budget(; symbols: test_video_canvas_matches_processed_frame_budget, test_dummy_video_follows_size_hint, test_image_budget_is_unchanged
  - `vllm/model_executor/models/clef_omni.py` modified +14/-3 (17 lines); hunks: -29,16 +29,24; -66,6 +74,9 @@ def get_video_size_with_most_features(self) -> ImageSize:; symbols: capped_frame_size, cap_frame_pixels, get_video_size_with_most_features, get_video_frame_size
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen2_5_omni.py
@@ -0,0 +1,148 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import Any
+import numpy as np
+import pytest
+from vllm.multimodal import MULTIMODAL_REGISTRY
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -40,12 +40,14 @@
+    Qwen2_5OmniProcessorKwargs,
+from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
-from vllm.config.multimodal import MultiModalDummyOptions
+from vllm.config.multimodal import MultiModalDummyOptions, VideoDummyOptions
@@ -79,6 +81,7 @@
+    ImageSize,
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -46,10 +46,9 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_qwen2_5_omni.py` added +148/-0; `tests/models/multimodal/processing/test_qwen3_omni.py` modified +62/-0
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +92/-9; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-75; `vllm/model_executor/models/clef_omni.py` modified +14/-3
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen2_5_omni.py`, `tests/models/multimodal/processing/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66432 - [Bugfix][Multimodal] Fill the Qwen2-VL video budget up to the context length

- 链接: https://github.com/vllm-project/vllm/pull/66432
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_qwen2_5_vl.py`, `tests/models/multimodal/processing/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `821851eab038`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+251/-11，可读 patch 324 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_qwen2_vl.py` modified +150/-0 (150 lines); hunks: -402,6 +402,156 @@ def test_get_image_size_with_most_features(; symbols: test_get_image_size_with_most_features, test_max_video_tokens_fills_context, _count_video_tokens, test_dummy_video_follows_size_hint，涉及 `test_get_image_size_with_most_features, test_max_video_tokens_fills_context, _count_video_tokens`；`vllm/model_executor/models/qwen2_vl.py` modified +65/-11 (76 lines); hunks: -89,6 +89,7; -1176,19 +1177,72 @@ def get_num_frames_with_most_features(; symbols: get_num_frames_with_most_features, get_max_video_tokens, get_video_size_and_frames_with_most_features, num_tokens，涉及 `get_num_frames_with_most_features, get_max_video_tokens, get_video_size_and_frames_with_most_features`；`tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +35/-0 (35 lines); hunks: -1,6 +1,7; -183,6 +184,40 @@ def test_qwen2_5_vl_evs_batched_videos(; symbols: test_qwen2_5_vl_evs_batched_videos, test_qwen2_5_vl_video_fits_max_model_len，涉及 `test_qwen2_5_vl_evs_batched_videos, test_qwen2_5_vl_video_fits_max_model_len`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen2_vl.py` modified +150/-0 (150 lines); hunks: -402,6 +402,156 @@ def test_get_image_size_with_most_features(; symbols: test_get_image_size_with_most_features, test_max_video_tokens_fills_context, _count_video_tokens, test_dummy_video_follows_size_hint
  - `vllm/model_executor/models/qwen2_vl.py` modified +65/-11 (76 lines); hunks: -89,6 +89,7; -1176,19 +1177,72 @@ def get_num_frames_with_most_features(; symbols: get_num_frames_with_most_features, get_max_video_tokens, get_video_size_and_frames_with_most_features, num_tokens
  - `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +35/-0 (35 lines); hunks: -1,6 +1,7; -183,6 +184,40 @@ def test_qwen2_5_vl_evs_batched_videos(; symbols: test_qwen2_5_vl_evs_batched_videos, test_qwen2_5_vl_video_fits_max_model_len
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen2_vl.py
@@ -402,6 +402,156 @@ def test_get_image_size_with_most_features(
+@pytest.mark.parametrize(
+    ("model_id", "max_model_len", "mm_processor_kwargs"),
+    [
+        ("Qwen/Qwen2-VL-2B-Instruct", 20000, None),
+        ("Qwen/Qwen2.5-VL-3B-Instruct", 20000, None),
+        ("Qwen/Qwen2.5-VL-3B-Instruct", 20000, {"max_pixels": 4096 * 28 * 28}),
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -89,6 +89,7 @@
+from vllm.utils.math_utils import cdiv
@@ -1176,19 +1177,72 @@ def get_num_frames_with_most_features(
-    def get_max_video_tokens(
+    def get_video_size_and_frames_with_most_features(
-    ) -> int:
+    ) -> tuple[ImageSize, int]:
diff -- tests/models/multimodal/generation/test_qwen2_5_vl.py
@@ -1,6 +1,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_qwen2_vl.py` modified +150/-0; `tests/models/multimodal/generation/test_qwen2_5_vl.py` modified +35/-0
  - runtime: `vllm/model_executor/models/qwen2_vl.py` modified +65/-11
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen2_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66690 - [MM] Support mm_device_do_normalize for Qwen2.5-Omni

- 链接: https://github.com/vllm-project/vllm/pull/66690
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen2_5_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`；关联提交 `7abe7247209d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+64/-4，可读 patch 130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_qwen2_5_omni.py` modified +50/-0 (50 lines); hunks: -4,8 +4,12; -146,3 +150,49 @@ def test_image_budget_is_unchanged() -> None:; symbols: test_image_budget_is_unchanged, test_mm_device_do_normalize, run，涉及 `test_image_budget_is_unchanged, test_mm_device_do_normalize, run`；`vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +6/-4 (10 lines); hunks: -51,6 +51,7; -1142,7 +1143,7 @@ def _process_image_input(; symbols: _process_image_input, _process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, __init__，涉及 `_process_image_input, _process_video_input, Qwen2_5OmniThinkerForConditionalGeneration`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen2_5_omni.py` modified +50/-0 (50 lines); hunks: -4,8 +4,12; -146,3 +150,49 @@ def test_image_budget_is_unchanged() -> None:; symbols: test_image_budget_is_unchanged, test_mm_device_do_normalize, run
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +6/-4 (10 lines); hunks: -51,6 +51,7; -1142,7 +1143,7 @@ def _process_image_input(; symbols: _process_image_input, _process_video_input, Qwen2_5OmniThinkerForConditionalGeneration, __init__
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen2_5_omni.py
@@ -4,8 +4,12 @@
+import torch
+from PIL import Image
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
+from vllm.platforms import current_platform
@@ -146,3 +150,49 @@ def test_image_budget_is_unchanged() -> None:
+@pytest.mark.usefixtures("default_vllm_config")
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -51,6 +51,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -1142,7 +1143,7 @@ def _process_image_input(
-            pixel_values = image_input["pixel_values"].type(self.visual.dtype)
+            pixel_values = image_input["pixel_values"]
@@ -1161,9 +1162,7 @@ def _process_video_input(
-            pixel_values_videos = video_input["pixel_values_videos"].type(
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_qwen2_5_omni.py` modified +50/-0
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +6/-4
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen2_5_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66201 - [Bugfix][Model] MiMo-V2 omni: label video grids with the sampled frames' media time

- 链接: https://github.com/vllm-project/vllm/pull/66201
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_mimo_v2_omni.py`, `vllm/model_executor/models/mimo_v2_omni.py`；关联提交 `9f3644bbdc94`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+148/-5，可读 patch 203 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_mimo_v2_omni.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: processor, _metadata, _process, test_labels_use_frame_media_time，涉及 `processor, _metadata, _process`；`vllm/model_executor/models/mimo_v2_omni.py` modified +36/-5 (41 lines); hunks: -32,7 +32,11; -678,13 +682,37 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, _video_timestamps, MiMoV2OmniMultiModalDataParser, _get_video_with_metadata，涉及 `load_weights, _video_timestamps, MiMoV2OmniMultiModalDataParser`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_mimo_v2_omni.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: processor, _metadata, _process, test_labels_use_frame_media_time
  - `vllm/model_executor/models/mimo_v2_omni.py` modified +36/-5 (41 lines); hunks: -32,7 +32,11; -678,13 +682,37 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, _video_timestamps, MiMoV2OmniMultiModalDataParser, _get_video_with_metadata
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_mimo_v2_omni.py
@@ -0,0 +1,112 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MiMo-V2 omni video timestamps must follow the sampled frames' media time.
+Uses the public `XiaomiMiMo/MiMo-V2.5` config and tokenizer (no weights).
+"""
+import numpy as np
diff -- vllm/model_executor/models/mimo_v2_omni.py
@@ -32,7 +32,11 @@
-from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
+from vllm.multimodal.inputs import (
+    MultiModalFieldConfig,
+    MultiModalKwargsItems,
+    VideoItem,
+)
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_mimo_v2_omni.py` added +112/-0
  - runtime: `vllm/model_executor/models/mimo_v2_omni.py` modified +36/-5
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_mimo_v2_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67426 - [MM] Support mm_device_do_normalize for Qwen3-Omni

- 链接: https://github.com/vllm-project/vllm/pull/67426
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `0e73a584534e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+22/-1，可读 patch 86 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-1 (10 lines); hunks: -55,6 +55,10; -767,6 +771,7 @@ def __init__(; symbols: __init__, forward, Qwen3OmniMoeThinkerForConditionalGeneration，涉及 `__init__, forward, Qwen3OmniMoeThinkerForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-1 (10 lines); hunks: -55,6 +55,10; -767,6 +771,7 @@ def __init__(; symbols: __init__, forward, Qwen3OmniMoeThinkerForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -55,6 +55,10 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import (
+    IdentityInputNorm,
+    build_mm_input_norm,
+)
@@ -767,6 +771,7 @@ def __init__(
+        input_norm: nn.Module | None = None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +9/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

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
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`, `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/lfm3_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_asr.py` 等 6 个文件；关联提交 `7a1d2818b63e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+166/-95，可读 patch 449 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +58/-73 (131 lines); hunks: -113,6 +113,7; -157,6 +158,14; symbols: _get_feat_extract_output_lengths, __init__, compute_attn_mask_seqlen, dtype，涉及 `_get_feat_extract_output_lengths, __init__, compute_attn_mask_seqlen`；`tests/model_executor/test_qwen3_omni.py` modified +45/-0 (45 lines); hunks: -10,9 +10,14; -412,5 +417,45 @@ def fake_replace(config, **changes):; symbols: fake_replace, test_qwen3_omni_audio_encoder_has_no_gpu_sync，涉及 `fake_replace, test_qwen3_omni_audio_encoder_has_no_gpu_sync`；`vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +29/-9 (38 lines); hunks: -155,6 +155,17 @@ def unpad_and_flat_audio_features(; -1129,24 +1140,26 @@ def _process_audio_input(; symbols: unpad_and_flat_audio_features, may_interleave_audio_video, check_interleaved_audio_video, _process_audio_input，涉及 `unpad_and_flat_audio_features, may_interleave_audio_video, check_interleaved_audio_video`；`tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +22/-0 (22 lines); hunks: -16,6 +16,7; -63,6 +64,27 @@ def _mm_embed(shape: tuple[int, ...], value: float, modality:...; symbols: _mm_embed, test_may_interleave_audio_video，涉及 `_mm_embed, test_may_interleave_audio_video`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +58/-73 (131 lines); hunks: -113,6 +113,7; -157,6 +158,14; symbols: _get_feat_extract_output_lengths, __init__, compute_attn_mask_seqlen, dtype
  - `tests/model_executor/test_qwen3_omni.py` modified +45/-0 (45 lines); hunks: -10,9 +10,14; -412,5 +417,45 @@ def fake_replace(config, **changes):; symbols: fake_replace, test_qwen3_omni_audio_encoder_has_no_gpu_sync
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +29/-9 (38 lines); hunks: -155,6 +155,17 @@ def unpad_and_flat_audio_features(; -1129,24 +1140,26 @@ def _process_audio_input(; symbols: unpad_and_flat_audio_features, may_interleave_audio_video, check_interleaved_audio_video, _process_audio_input
  - `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +22/-0 (22 lines); hunks: -16,6 +16,7; -63,6 +64,27 @@ def _mm_embed(shape: tuple[int, ...], value: float, modality:...; symbols: _mm_embed, test_may_interleave_audio_video
  - `vllm/model_executor/models/qwen3_asr.py` modified +3/-11 (14 lines); hunks: -90,8 +90,6; -511,22 +509,16 @@ def _process_audio_input(; symbols: _process_audio_input, embed_multimodal
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -113,6 +113,7 @@
+    may_interleave_audio_video,
@@ -157,6 +158,14 @@
+# Encoder attention backends that take `max_seqlen` as a kernel launch bound.
+_MAX_SEQLEN_BACKENDS = {
+    AttentionBackendEnum.FLASH_ATTN,
+    AttentionBackendEnum.ROCM_AITER_FA,
diff -- tests/model_executor/test_qwen3_omni.py
@@ -10,9 +10,14 @@
+from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
+    Qwen3OmniMoeAudioEncoderConfig,
+)
+from vllm.platforms import current_platform
+from vllm.utils.torch_utils import set_default_torch_dtype
@@ -412,5 +417,45 @@ def fake_replace(config, **changes):
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -155,6 +155,17 @@ def unpad_and_flat_audio_features(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +58/-73; `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +29/-9; `vllm/model_executor/models/qwen3_asr.py` modified +3/-11; `vllm/model_executor/models/lfm3_omni.py` modified +9/-2
  - tests: `tests/model_executor/test_qwen3_omni.py` modified +45/-0; `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +22/-0
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_qwen3_omni.py`, `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66067 - [Refactor][Multimodal] Share encoder CUDA graph code: Qwen2-VL-style mixin + default budget range

- 链接: https://github.com/vllm-project/vllm/pull/66067
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `bd3e00f0600c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+326/-1039，可读 patch 1662 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +3/-242 (245 lines); hunks: -24,7 +24,7; -120,15 +120,14; symbols: __init__, Qwen3VLForConditionalGeneration, get_encoder_cudagraph_config, get_input_modality，涉及 `__init__, Qwen3VLForConditionalGeneration, get_encoder_cudagraph_config`；`vllm/model_executor/models/qwen2_vl.py` modified +3/-206 (209 lines); hunks: -26,7 +26,7; -93,11 +93,10; symbols: Qwen2VLForConditionalGeneration, get_max_frames_per_video, get_encoder_cudagraph_budget_range, _get_pixel_values_by_modality，涉及 `Qwen2VLForConditionalGeneration, get_max_frames_per_video, get_encoder_cudagraph_budget_range`；`vllm/model_executor/models/qwen2_5_vl.py` modified +2/-162 (164 lines); hunks: -95,14 +95,13; -1262,7 +1261,7 @@ def get_replacement_qwen2vl(item_idx: int, modality: str):; symbols: get_replacement_qwen2vl, Qwen2_5_VLForConditionalGeneration, get_encoder_cudagraph_config, get_input_modality，涉及 `get_replacement_qwen2vl, Qwen2_5_VLForConditionalGeneration, get_encoder_cudagraph_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +3/-242 (245 lines); hunks: -24,7 +24,7; -120,15 +120,14; symbols: __init__, Qwen3VLForConditionalGeneration, get_encoder_cudagraph_config, get_input_modality
  - `vllm/model_executor/models/qwen2_vl.py` modified +3/-206 (209 lines); hunks: -26,7 +26,7; -93,11 +93,10; symbols: Qwen2VLForConditionalGeneration, get_max_frames_per_video, get_encoder_cudagraph_budget_range, _get_pixel_values_by_modality
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-162 (164 lines); hunks: -95,14 +95,13; -1262,7 +1261,7 @@ def get_replacement_qwen2vl(item_idx: int, modality: str):; symbols: get_replacement_qwen2vl, Qwen2_5_VLForConditionalGeneration, get_encoder_cudagraph_config, get_input_modality
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -24,7 +24,7 @@
-from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
+from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
@@ -120,15 +120,14 @@
-from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphReplayBuffers
+from .encoder_cudagraph_utils import Qwen2VLEncoderCudaGraphMixin
-    SupportsEncoderCudaGraph,
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -26,7 +26,7 @@
-from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
+from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
@@ -93,11 +93,10 @@
-from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphReplayBuffers
+from .encoder_cudagraph_utils import Qwen2VLEncoderCudaGraphMixin
-    SupportsEncoderCudaGraph,
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -95,14 +95,13 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +3/-242; `vllm/model_executor/models/qwen2_vl.py` modified +3/-206; `vllm/model_executor/models/qwen2_5_vl.py` modified +2/-162
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68200 - [Multimodal] Pass placement with Omni embeddings to drop the audio-in-video host read

- 链接: https://github.com/vllm-project/vllm/pull/68200
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_omni.py`, `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `vllm/model_executor/models/lfm3_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `6dd7ce86b613`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+248/-39，可读 patch 460 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +58/-1 (59 lines); hunks: -16,10 +16,14; -85,6 +89,59 @@ def test_may_interleave_audio_video(modalities, expected):; symbols: test_may_interleave_audio_video, _placed_omni_embeds, test_modality_masks_from_placement_skip_input_ids, test_modality_masks_without_placement_read_input_ids，涉及 `test_may_interleave_audio_video, _placed_omni_embeds, test_modality_masks_from_placement_skip_input_ids`；`vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +38/-7 (45 lines); hunks: -102,6 +102,7; -166,6 +167,34 @@ def may_interleave_audio_video(multimodal_embeddings: Seque...; symbols: may_interleave_audio_video, get_omni_modality_masks, check_interleaved_audio_video, embed_input_ids，涉及 `may_interleave_audio_video, get_omni_modality_masks, check_interleaved_audio_video`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +23/-13 (36 lines); hunks: -91,7 +91,6; -113,6 +112,7; symbols: forward, embed_input_ids，涉及 `forward, embed_input_ids`；`vllm/model_executor/models/lfm3_omni.py` modified +12/-7 (19 lines); hunks: -33,7 +33,6; -50,6 +49,7; symbols: embed_input_ids，涉及 `embed_input_ids`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +58/-1 (59 lines); hunks: -16,10 +16,14; -85,6 +89,59 @@ def test_may_interleave_audio_video(modalities, expected):; symbols: test_may_interleave_audio_video, _placed_omni_embeds, test_modality_masks_from_placement_skip_input_ids, test_modality_masks_without_placement_read_input_ids
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +38/-7 (45 lines); hunks: -102,6 +102,7; -166,6 +167,34 @@ def may_interleave_audio_video(multimodal_embeddings: Seque...; symbols: may_interleave_audio_video, get_omni_modality_masks, check_interleaved_audio_video, embed_input_ids
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +23/-13 (36 lines); hunks: -91,7 +91,6; -113,6 +112,7; symbols: forward, embed_input_ids
  - `vllm/model_executor/models/lfm3_omni.py` modified +12/-7 (19 lines); hunks: -33,7 +33,6; -50,6 +49,7; symbols: embed_input_ids
  - `tests/model_executor/test_qwen3_omni.py` modified +1/-1 (2 lines); hunks: -440,7 +440,7 @@ def test_qwen3_omni_audio_encoder_has_no_gpu_sync(; symbols: test_qwen3_omni_audio_encoder_has_no_gpu_sync
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen2_5_omni_embed.py
@@ -16,10 +16,14 @@
+    get_omni_modality_masks,
-from vllm.multimodal.utils import set_mm_embedding_modality
+from vllm.multimodal.utils import (
+    copy_mm_embedding_modality,
+    set_mm_embedding_modality,
+)
diff -- vllm/model_executor/models/qwen2_5_omni_thinker.py
@@ -102,6 +102,7 @@
+from vllm.multimodal.utils import get_mm_embedding_modality_masks
@@ -166,6 +167,34 @@ def may_interleave_audio_video(multimodal_embeddings: Sequence[torch.Tensor]) ->
+def get_omni_modality_masks(
+    input_ids: torch.Tensor,
+    multimodal_embeddings: Sequence[torch.Tensor],
+    is_multimodal: torch.Tensor,
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -91,7 +91,6 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py` modified +58/-1; `tests/model_executor/test_qwen3_omni.py` modified +1/-1
  - runtime: `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +38/-7; `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +23/-13; `vllm/model_executor/models/lfm3_omni.py` modified +12/-7
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen2_5_omni_embed.py`, `tests/model_executor/test_qwen3_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68270 - [Bugfix][Multimodal] Fix Qwen3-VL M-RoPE input positions after a pruned video

- 链接: https://github.com/vllm-project/vllm/pull/68270
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_vl_mrope.py`, `tests/models/multimodal/generation/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `56adf393d564`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+378/-57，可读 patch 483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/model_executor/test_qwen3_vl_mrope.py` modified +211/-0 (211 lines); hunks: -14,6 +14,7; -235,3 +236,213 @@ def test_match_qwen3vl_mrope_evs_on(; symbols: test_match_qwen3vl_mrope_evs_on, _build_prompt, add_text, add_grid，涉及 `test_match_qwen3vl_mrope_evs_on, _build_prompt, add_text`；`tests/models/multimodal/generation/test_qwen3_vl.py` added +124/-0 (124 lines); hunks: -0,0 +1,124; symbols: qwen3_vl_chat_template, max_logprob_gap, test_qwen3_vl_pruned_video_prefix_cache_hit，涉及 `qwen3_vl_chat_template, max_logprob_gap, test_qwen3_vl_pruned_video_prefix_cache_hit`；`vllm/model_executor/models/qwen3_vl.py` modified +43/-57 (100 lines); hunks: -2242,14 +2242,17 @@ def _postprocess_video_embeds_evs(; -2264,13 +2267,16 @@ def _postprocess_video_embeds_evs(; symbols: _postprocess_video_embeds_evs, _get_mrope_input_positions，涉及 `_postprocess_video_embeds_evs, _get_mrope_input_positions`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_vl_mrope.py` modified +211/-0 (211 lines); hunks: -14,6 +14,7; -235,3 +236,213 @@ def test_match_qwen3vl_mrope_evs_on(; symbols: test_match_qwen3vl_mrope_evs_on, _build_prompt, add_text, add_grid
  - `tests/models/multimodal/generation/test_qwen3_vl.py` added +124/-0 (124 lines); hunks: -0,0 +1,124; symbols: qwen3_vl_chat_template, max_logprob_gap, test_qwen3_vl_pruned_video_prefix_cache_hit
  - `vllm/model_executor/models/qwen3_vl.py` modified +43/-57 (100 lines); hunks: -2242,14 +2242,17 @@ def _postprocess_video_embeds_evs(; -2264,13 +2267,16 @@ def _postprocess_video_embeds_evs(; symbols: _postprocess_video_embeds_evs, _get_mrope_input_positions
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_vl_mrope.py
@@ -14,6 +14,7 @@
+from vllm.multimodal.video_prune import evs, vidcom2
@@ -235,3 +236,213 @@ def test_match_qwen3vl_mrope_evs_on(
+TEXT_TOKEN_ID = 1
+def _build_prompt(
+    layout: list[str],
+    video_grid_thw: tuple[int, int, int],
diff -- tests/models/multimodal/generation/test_qwen3_vl.py
@@ -0,0 +1,124 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import math
+import pytest
+from vllm import SamplingParams
+from vllm.outputs import CompletionOutput
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -2242,14 +2242,17 @@ def _postprocess_video_embeds_evs(
```

- 提取文件（未人工审阅）:
  - tests: `tests/model_executor/test_qwen3_vl_mrope.py` modified +211/-0; `tests/models/multimodal/generation/test_qwen3_vl.py` added +124/-0
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +43/-57
- 验证与风险: 选中的变更文件包含测试 `tests/model_executor/test_qwen3_vl_mrope.py`, `tests/models/multimodal/generation/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68832 - [Bugfix][Multimodal] Qwen3-VL: accept integer per-video fps lists

- 链接: https://github.com/vllm-project/vllm/pull/68832
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `6fe28b1edc66`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+5/-6，可读 patch 39 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +1/-5 (6 lines); hunks: -1452,7 +1452,7 @@ def _apply_hf_processor_main(; -1576,10 +1576,6 @@ def get_video_replacement_qwen3vl(item_idx: int):; symbols: _apply_hf_processor_main, get_video_replacement_qwen3vl，涉及 `_apply_hf_processor_main, get_video_replacement_qwen3vl`；`tests/models/multimodal/processing/test_qwen3_vl.py` modified +4/-1 (5 lines); hunks: -345,6 +345,7 @@ def test_processor_kwargs_videos_kwargs_does_not_leak_into_i...; -460,7 +461,9 @@ def process(values: list[float | int]) -> None:; symbols: test_processor_kwargs_videos_kwargs_does_not_leak_into_image_budget, process, test_processor_profiles_fewer_videos_than_configured_options，涉及 `test_processor_kwargs_videos_kwargs_does_not_leak_into_image_budget, process, test_processor_profiles_fewer_videos_than_configured_options`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +1/-5 (6 lines); hunks: -1452,7 +1452,7 @@ def _apply_hf_processor_main(; -1576,10 +1576,6 @@ def get_video_replacement_qwen3vl(item_idx: int):; symbols: _apply_hf_processor_main, get_video_replacement_qwen3vl
  - `tests/models/multimodal/processing/test_qwen3_vl.py` modified +4/-1 (5 lines); hunks: -345,6 +345,7 @@ def test_processor_kwargs_videos_kwargs_does_not_leak_into_i...; -460,7 +461,9 @@ def process(values: list[float | int]) -> None:; symbols: test_processor_kwargs_videos_kwargs_does_not_leak_into_image_budget, process, test_processor_profiles_fewer_videos_than_configured_options
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1452,7 +1452,7 @@ def _apply_hf_processor_main(
-                if is_list_of(sampled_fps, float):
+                if is_list_of(sampled_fps, (int, float)):
@@ -1576,10 +1576,6 @@ def get_video_replacement_qwen3vl(item_idx: int):
-            sampled_fps = hf_processor_mm_kwargs.get("fps")
-            if is_list_of(sampled_fps, float):
-                sampled_fps = sampled_fps[item_idx]
diff -- tests/models/multimodal/processing/test_qwen3_vl.py
@@ -345,6 +345,7 @@ def test_processor_kwargs_videos_kwargs_does_not_leak_into_image_budget(
+        ({"fps": [2, 4]}, [{"fps": 2}, {"fps": 4}]),
@@ -460,7 +461,9 @@ def process(values: list[float | int]) -> None:
-@pytest.mark.parametrize("kwargs", [{"fps": [2.0, 4.0]}, {"num_frames": [8, 16]}])
+@pytest.mark.parametrize(
+    "kwargs", [{"fps": [2.0, 4.0]}, {"fps": [2, 4]}, {"num_frames": [8, 16]}]
+)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +1/-5
  - tests: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +4/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #60648 - [feat] Add Omni support to the Transformers backend

- 链接: https://github.com/vllm-project/vllm/pull/60648
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_transformers_omni.py`, `tests/models/multimodal/processing/test_transformers_omni.py`, `vllm/model_executor/models/qwen2_5_omni_thinker.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `8f8f6c8fc85d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+861/-207，可读 patch 1612 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_transformers_omni.py` added +191/-0 (191 lines); hunks: -0,0 +1,191; symbols: _audio, _image, _video, _mm_data，涉及 `_audio, _image, _video`；`tests/models/multimodal/generation/test_transformers_omni.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: use_spawn_for_omni_models, test_transformers_omni_generation，涉及 `use_spawn_for_omni_models, test_transformers_omni_generation`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +2/-7 (9 lines); hunks: -34,7 +34,6; -1164,7 +1163,7 @@ class Qwen3OmniMoeThinkerProcessingInfo(Qwen2_5OmniThinker...; symbols: Qwen3OmniMoeThinkerProcessingInfo, get_hf_config, get_hf_processor, get_placeholder_str，涉及 `Qwen3OmniMoeThinkerProcessingInfo, get_hf_config, get_hf_processor`；`vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +2/-5 (7 lines); hunks: -34,7 +34,6; -461,7 +460,7 @@ class Qwen2_5OmniThinkerProcessingInfo(; symbols: Qwen2_5OmniThinkerProcessingInfo, get_hf_config, get_hf_processor, get_placeholder_str，涉及 `Qwen2_5OmniThinkerProcessingInfo, get_hf_config, get_hf_processor`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_transformers_omni.py` added +191/-0 (191 lines); hunks: -0,0 +1,191; symbols: _audio, _image, _video, _mm_data
  - `tests/models/multimodal/generation/test_transformers_omni.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: use_spawn_for_omni_models, test_transformers_omni_generation
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +2/-7 (9 lines); hunks: -34,7 +34,6; -1164,7 +1163,7 @@ class Qwen3OmniMoeThinkerProcessingInfo(Qwen2_5OmniThinker...; symbols: Qwen3OmniMoeThinkerProcessingInfo, get_hf_config, get_hf_processor, get_placeholder_str
  - `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +2/-5 (7 lines); hunks: -34,7 +34,6; -461,7 +460,7 @@ class Qwen2_5OmniThinkerProcessingInfo(; symbols: Qwen2_5OmniThinkerProcessingInfo, get_hf_config, get_hf_processor, get_placeholder_str
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_transformers_omni.py
@@ -0,0 +1,191 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import numpy as np
+import pytest
+import torch
+import transformers
diff -- tests/models/multimodal/generation/test_transformers_omni.py
@@ -0,0 +1,132 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import Any
+import pytest
+import transformers
+from packaging.version import Version
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -34,7 +34,6 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_transformers_omni.py` added +191/-0; `tests/models/multimodal/generation/test_transformers_omni.py` added +132/-0
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +2/-7; `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +2/-5
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_transformers_omni.py`, `tests/models/multimodal/generation/test_transformers_omni.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68831 - [Perf][Multimodal] Encoder CUDA graphs for the Qwen3-Omni / Qwen3-ASR audio tower

- 链接: https://github.com/vllm-project/vllm/pull/68831
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `f8b29fab4148`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+518/-10，可读 patch 627 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +272/-10 (282 lines); hunks: -22,7 +22,8; -90,12 +91,20; symbols: _get_feat_extract_output_lengths, __init__, forward, embed_audio_features，涉及 `_get_feat_extract_output_lengths, __init__, forward`；`vllm/model_executor/models/qwen3_asr.py` modified +2/-0 (2 lines); hunks: -56,6 +56,7; -393,6 +394,7 @@ class Qwen3ASRForConditionalGeneration(; symbols: Qwen3ASRForConditionalGeneration，涉及 `Qwen3ASRForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +272/-10 (282 lines); hunks: -22,7 +22,8; -90,12 +91,20; symbols: _get_feat_extract_output_lengths, __init__, forward, embed_audio_features
  - `vllm/model_executor/models/qwen3_asr.py` modified +2/-0 (2 lines); hunks: -56,6 +56,7; -393,6 +394,7 @@ class Qwen3ASRForConditionalGeneration(; symbols: Qwen3ASRForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -22,7 +22,8 @@
-from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
+import itertools
+from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
@@ -90,12 +91,20 @@
+from vllm.utils.math_utils import cdiv
+from vllm.v1.worker.encoder_cudagraph_defs import (
diff -- vllm/model_executor/models/qwen3_asr.py
@@ -56,6 +56,7 @@
+    Qwen3OmniMoeAudioEncoderCudaGraphMixin,
@@ -393,6 +394,7 @@ class Qwen3ASRForConditionalGeneration(
+    Qwen3OmniMoeAudioEncoderCudaGraphMixin,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +272/-10; `vllm/model_executor/models/qwen3_asr.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/models/qwen3_asr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68314 - [Bugfix][EC Connector] Keep marker token embeddings for pruned Qwen3-VL video on encoder-only instances

- 链接: https://github.com/vllm-project/vllm/pull/68314
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；关联提交 `dd8c157895f0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+146/-2，可读 patch 215 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +47/-2 (49 lines); hunks: -25,6 +25,7; -78,7 +79,10; symbols: _init_video_pruning, _init_marker_embed_tokens, _get_marker_embed_weights_mapper, _embed_marker_tokens，涉及 `_init_video_pruning, _init_marker_embed_tokens, _get_marker_embed_weights_mapper`；`tests/models/multimodal/generation/test_qwen3_vl.py` modified +40/-0 (40 lines); hunks: -4,6 +4,7; -122,3 +123,42 @@ def test_qwen3_vl_pruned_video_prefix_cache_hit(; symbols: test_qwen3_vl_pruned_video_prefix_cache_hit, _embed_dummy_video, test_encoder_only_matches_full_model_for_pruned_video，涉及 `test_qwen3_vl_pruned_video_prefix_cache_hit, _embed_dummy_video, test_encoder_only_matches_full_model_for_pruned_video`；`vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-0 (1 lines); hunks: -295,6 +295,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +47/-2 (49 lines); hunks: -25,6 +25,7; -78,7 +79,10; symbols: _init_video_pruning, _init_marker_embed_tokens, _get_marker_embed_weights_mapper, _embed_marker_tokens
  - `tests/models/multimodal/generation/test_qwen3_vl.py` modified +40/-0 (40 lines); hunks: -4,6 +4,7; -122,3 +123,42 @@ def test_qwen3_vl_pruned_video_prefix_cache_hit(; symbols: test_qwen3_vl_pruned_video_prefix_cache_hit, _embed_dummy_video, test_encoder_only_matches_full_model_for_pruned_video
  - `vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-0 (1 lines); hunks: -295,6 +295,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -25,6 +25,7 @@
+from dataclasses import replace
@@ -78,7 +79,10 @@
-from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
+from vllm.model_executor.layers.vocab_parallel_embedding import (
+    ParallelLMHead,
+    VocabParallelEmbedding,
diff -- tests/models/multimodal/generation/test_qwen3_vl.py
@@ -4,6 +4,7 @@
+import torch
@@ -122,3 +123,42 @@ def test_qwen3_vl_pruned_video_prefix_cache_hit(
+@torch.inference_mode()
+def _embed_dummy_video(worker) -> torch.Tensor:
+    from vllm.multimodal import MULTIMODAL_REGISTRY
+    from vllm.multimodal.encoder_budget import MultiModalBudget
diff -- vllm/model_executor/models/qwen3_vl_moe.py
@@ -295,6 +295,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +47/-2; `vllm/model_executor/models/qwen3_vl_moe.py` modified +1/-0
  - tests: `tests/models/multimodal/generation/test_qwen3_vl.py` modified +40/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68583 - [Bugfix][Multimodal] Size video placeholders from the processor's sampled output in LLaVA, Qwen3-VL, Molmo2 and GLM-4.1V

- 链接: https://github.com/vllm-project/vllm/pull/68583
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `d83003b72257`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+543/-333，可读 patch 1184 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +148/-0 (148 lines); hunks: -14,8 +14,10; -788,3 +790,149 @@ def test_processor_image_hash_survives_video_partitioning(; symbols: test_processor_image_hash_survives_video_partitioning, test_video_sampling_matches_hf_timestamps, test_video_scoped_frame_limits, test_video_budget_rejects_num_frames_before_sampling，涉及 `test_processor_image_hash_survives_video_partitioning, test_video_sampling_matches_hf_timestamps, test_video_scoped_frame_limits`；`vllm/model_executor/models/qwen3_vl.py` modified +65/-41 (106 lines); hunks: -25,6 +25,7; -937,10 +938,22 @@ def get_hf_config(self):; symbols: get_hf_config, get_hf_processor, get_image_processor, _get_video_second_idx，涉及 `get_hf_config, get_hf_processor, get_image_processor`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_qwen3_vl.py` modified +148/-0 (148 lines); hunks: -14,8 +14,10; -788,3 +790,149 @@ def test_processor_image_hash_survives_video_partitioning(; symbols: test_processor_image_hash_survives_video_partitioning, test_video_sampling_matches_hf_timestamps, test_video_scoped_frame_limits, test_video_budget_rejects_num_frames_before_sampling
  - `vllm/model_executor/models/qwen3_vl.py` modified +65/-41 (106 lines); hunks: -25,6 +25,7; -937,10 +938,22 @@ def get_hf_config(self):; symbols: get_hf_config, get_hf_processor, get_image_processor, _get_video_second_idx
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/processing/test_qwen3_vl.py
@@ -14,8 +14,10 @@
+from vllm import envs
+from vllm.exceptions import VLLMValidationError
@@ -788,3 +790,149 @@ def test_processor_image_hash_survives_video_partitioning(
+@pytest.mark.parametrize(
+    "kwargs",
+    [
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -25,6 +25,7 @@
+from copy import copy
@@ -937,10 +938,22 @@ def get_hf_config(self):
-        return self.ctx.get_hf_processor(
-            Qwen3VLProcessor,
-            **kwargs,
-        )
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_qwen3_vl.py` modified +148/-0
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +65/-41
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_qwen3_vl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #70521 - [Bugfix] Qwen3-VL video: replace the placeholder transformers replaces (huggingface/transformers#51229)

- 链接: https://github.com/vllm-project/vllm/pull/70521
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/lfm3_omni.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `1f9a1e4cbcac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+134/-50，可读 patch 313 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +19/-23 (42 lines); hunks: -35,7 +35,9; -1359,14 +1361,10 @@ def _get_per_video_lists(; symbols: _get_per_video_lists, _expands_only_video_token, _get_hf_mm_text, get_video_replacement_qwen3vl，涉及 `_get_per_video_lists, _expands_only_video_token, _get_hf_mm_text`；`vllm/model_executor/models/lfm3_omni.py` modified +3/-2 (5 lines); hunks: -46,14 +46,15; -120,7 +121,7 @@ class _VideoGroups(PromptUpdateDetails):; symbols: _VideoGroups, Lfm3OmniMultiModalProcessor, _get_mm_fields_config，涉及 `_VideoGroups, Lfm3OmniMultiModalProcessor, _get_mm_fields_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +19/-23 (42 lines); hunks: -35,7 +35,9; -1359,14 +1361,10 @@ def _get_per_video_lists(; symbols: _get_per_video_lists, _expands_only_video_token, _get_hf_mm_text, get_video_replacement_qwen3vl
  - `vllm/model_executor/models/lfm3_omni.py` modified +3/-2 (5 lines); hunks: -46,14 +46,15; -120,7 +121,7 @@ class _VideoGroups(PromptUpdateDetails):; symbols: _VideoGroups, Lfm3OmniMultiModalProcessor, _get_mm_fields_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -35,7 +35,9 @@
-from transformers import BatchFeature, ProcessorMixin
+import transformers
+from packaging.version import Version
+from transformers import BatchFeature
@@ -1359,14 +1361,10 @@ def _get_per_video_lists(
-    @staticmethod
diff -- vllm/model_executor/models/lfm3_omni.py
@@ -46,14 +46,15 @@
+    Lfm3VlMultiModalProcessor,
-from .qwen3_vl import Qwen3VLMultiModalDataParser, Qwen3VLMultiModalProcessor
+from .qwen3_vl import Qwen3VLMultiModalDataParser
@@ -120,7 +121,7 @@ class _VideoGroups(PromptUpdateDetails):
-class Lfm3OmniMultiModalProcessor(Qwen3VLMultiModalProcessor):
+class Lfm3OmniMultiModalProcessor(Lfm3VlMultiModalProcessor):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +19/-23; `vllm/model_executor/models/lfm3_omni.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`, `vllm/model_executor/models/lfm3_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68083 - [Bugfix][Multimodal] Pass FlashInfer metadata in the Qwen3-Omni audio encoder

- 链接: https://github.com/vllm-project/vllm/pull/68083
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_qwen3_asr.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `5bfbdca9f85b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+104/-2，可读 patch 129 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/generation/test_qwen3_asr.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: test_qwen3_asr_encoder_backends，涉及 `test_qwen3_asr_encoder_backends`；`vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +33/-2 (35 lines); hunks: -396,6 +396,10 @@ def __init__(; -633,6 +637,31 @@ def prepare_encoder_metadata(; symbols: __init__, prepare_encoder_metadata, forward_transformer，涉及 `__init__, prepare_encoder_metadata, forward_transformer`。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_qwen3_asr.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: test_qwen3_asr_encoder_backends
  - `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +33/-2 (35 lines); hunks: -396,6 +396,10 @@ def __init__(; -633,6 +637,31 @@ def prepare_encoder_metadata(; symbols: __init__, prepare_encoder_metadata, forward_transformer
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/generation/test_qwen3_asr.py
@@ -0,0 +1,71 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Qwen3-ASR's packed audio attention must preserve clip boundaries."""
+import math
+import pytest
+from vllm.assets.audio import AudioAsset
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -396,6 +396,10 @@ def __init__(
+        self.embed_dim = embed_dim
+        self.tp_size = get_tensor_model_parallel_world_size()
+        if config.encoder_attention_heads % self.tp_size != 0:
+            self.tp_size = 1
@@ -633,6 +637,31 @@ def prepare_encoder_metadata(
+        if self.attn_backend == AttentionBackendEnum.FLASHINFER:
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/generation/test_qwen3_asr.py` added +71/-0
  - runtime: `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +33/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_qwen3_asr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71298 - [Perf] Packed varlen audio encoder for fixed-window transformer encoder (GLM-ASR)

- 链接: https://github.com/vllm-project/vllm/pull/71298
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`；关联提交 `7a967d47bdc9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+140/-169，可读 patch 433 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/glmasr.py` modified +140/-100 (240 lines); hunks: -49,14 +49,12; -206,17 +204,21 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/model_executor/models/glmasr_utils.py` modified +0/-69 (69 lines); hunks: -1,11 +1,9; -63,70 +61,3 @@ def _get_audio_output_lengths_from_mask(; symbols: _get_audio_output_lengths_from_mask, _get_audio_output_lengths_for_tower, _flatten_audio_features_by_length, _group_audio_embeddings，涉及 `_get_audio_output_lengths_from_mask, _get_audio_output_lengths_for_tower, _flatten_audio_features_by_length`。
- 代码 diff 细节:
  - `vllm/model_executor/models/glmasr.py` modified +140/-100 (240 lines); hunks: -49,14 +49,12; -206,17 +204,21 @@ def forward(; symbols: forward
  - `vllm/model_executor/models/glmasr_utils.py` modified +0/-69 (69 lines); hunks: -1,11 +1,9; -63,70 +61,3 @@ def _get_audio_output_lengths_from_mask(; symbols: _get_audio_output_lengths_from_mask, _get_audio_output_lengths_for_tower, _flatten_audio_features_by_length, _group_audio_embeddings
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/glmasr.py
@@ -49,14 +49,12 @@
+from vllm.utils.torch_utils import async_tensor_h2d
-    _flatten_audio_features_by_length,
-    _get_audio_output_lengths_for_tower,
-    _group_audio_embeddings,
@@ -206,17 +204,21 @@ def forward(
+        cu_seqlens: torch.Tensor,
diff -- vllm/model_executor/models/glmasr_utils.py
@@ -1,11 +1,9 @@
-from collections.abc import Sequence
-import torch.nn as nn
@@ -63,70 +61,3 @@ def _get_audio_output_lengths_from_mask(
-def _get_audio_output_lengths_for_tower(
-    audio_tower: nn.Module,
-    audio_lengths: torch.Tensor,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/glmasr.py` modified +140/-100; `vllm/model_executor/models/glmasr_utils.py` modified +0/-69
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/glmasr.py`, `vllm/model_executor/models/glmasr_utils.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #61031 - [Bugfix] Apply session.update language and prompt to Qwen3-ASR realtime

- 状态/时间: merged / 2026-12-07T20:08:18Z

Qwen3-ASR 实时会话以前忽略客户端更新的语言及提示。连接现在保存这些字段，由模型使用与 REST 相同的转写配置构建生成提示。应比较默认与更新会话的提示 token 数及转写行为，并回归其他实时后端。

`stt_config = cls.get_speech_to_text_config(model_config, "transcribe")` · [改动源码: `vllm/model_executor/models/qwen3_asr_realtime.py`](https://github.com/vllm-project/vllm/blob/54d590dfea08569e5b366ac52fa78aea37015697/vllm/model_executor/models/qwen3_asr_realtime.py) · [完整补丁 381 行，8 个文件，+146/−28](https://github.com/vllm-project/vllm/pull/61031/files)

### PR #71853 - [Model] Count Qwen3-VL video patches with the HF video processor

- 链接: https://github.com/vllm-project/vllm/pull/71853
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `b09bc47aab57`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+87/-52，可读 patch 196 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +57/-51 (108 lines); hunks: -979,6 +979,51 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, se...; -1081,7 +1126,8 @@ def get_max_video_tokens(; symbols: get_supported_mm_processor_kwargs, _get_hf_video_kwargs, _get_num_video_patches, get_num_video_tokens，涉及 `get_supported_mm_processor_kwargs, _get_hf_video_kwargs, _get_num_video_patches`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +57/-51 (108 lines); hunks: -979,6 +979,51 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, se...; -1081,7 +1126,8 @@ def get_max_video_tokens(; symbols: get_supported_mm_processor_kwargs, _get_hf_video_kwargs, _get_num_video_patches, get_num_video_tokens
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -979,6 +979,51 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
+    def _get_hf_video_kwargs(
+        self, videos_kwargs: Mapping[str, object]
+    ) -> dict[str, object]:
+        """Fold vLLM's `min_pixels`/`max_pixels` into the full `size` HF needs."""
+        videos_kwargs = dict(videos_kwargs)
+        if videos_kwargs.keys() & {"size", "min_pixels", "max_pixels"}:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +57/-51
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71561 - [Bugfix][Multimodal] Qwen3-VL dummy video and GLM4.1V test: count padded frames in the transformers video budget

- 链接: https://github.com/vllm-project/vllm/pull/71561
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_vl.py`；关联提交 `869ecfde9242`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+59/-12，可读 patch 121 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_vl.py` modified +44/-7 (51 lines); hunks: -1225,6 +1225,20 @@ def _get_max_video_tokens_per_frame(; -1289,6 +1303,7 @@ def get_dummy_mm_data(; symbols: _get_max_video_tokens_per_frame, _get_capped_video_max_pixels, Qwen3VLDummyInputsBuilder, get_dummy_text，涉及 `_get_max_video_tokens_per_frame, _get_capped_video_max_pixels, Qwen3VLDummyInputsBuilder`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_vl.py` modified +44/-7 (51 lines); hunks: -1225,6 +1225,20 @@ def _get_max_video_tokens_per_frame(; -1289,6 +1303,7 @@ def get_dummy_mm_data(; symbols: _get_max_video_tokens_per_frame, _get_capped_video_max_pixels, Qwen3VLDummyInputsBuilder, get_dummy_text
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -1225,6 +1225,20 @@ def _get_max_video_tokens_per_frame(
+def _get_capped_video_max_pixels(
+    max_video_tokens: int,
+    factor: int,
+    size: Mapping[str, int],
+    num_frames: int,
+) -> int:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_vl.py` modified +44/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71616 - [Model] Add OmniEVIE-4B support

- 链接: https://github.com/vllm-project/vllm/pull/71616
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/omnievie.py`；关联提交 `12ce62536289`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+544/-0，可读 patch 600 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/omnievie.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: OmniEVIEApplyRotaryEmb, forward, OmniEVIEVisionEncoder, __init__，涉及 `OmniEVIEApplyRotaryEmb, forward, OmniEVIEVisionEncoder`。
- 代码 diff 细节:
  - `vllm/model_executor/models/omnievie.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: OmniEVIEApplyRotaryEmb, forward, OmniEVIEVisionEncoder, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/omnievie.py
@@ -0,0 +1,249 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Copyright 2025 The Qwen Team and HuggingFace Inc.
+from collections.abc import Sequence
+from itertools import accumulate
+import torch
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/omnievie.py` added +249/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/omnievie.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #73071 - [CI] Move the OmniEVIE tests into their own module so the ColQwen3.5 …

- 链接: https://github.com/vllm-project/vllm/pull/73071
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/pooling/test_omnievie.py`；关联提交 `b088dbb151bf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+177/-171，可读 patch 362 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/pooling/test_omnievie.py` added +177/-0 (177 lines); hunks: -0,0 +1,177; symbols: omnievie_model, test_omnievie_token_embeddings_use_normalized_prefix, test_omnievie_token_embedding_attends_to_suffix, test_omnievie_vision_matches_reference_in_mixed_batches，涉及 `omnievie_model, test_omnievie_token_embeddings_use_normalized_prefix, test_omnievie_token_embedding_attends_to_suffix`。
- 代码 diff 细节:
  - `tests/models/multimodal/pooling/test_omnievie.py` added +177/-0 (177 lines); hunks: -0,0 +1,177; symbols: omnievie_model, test_omnievie_token_embeddings_use_normalized_prefix, test_omnievie_token_embedding_attends_to_suffix, test_omnievie_vision_matches_reference_in_mixed_batches
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/pooling/test_omnievie.py
@@ -0,0 +1,177 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for the OmniEVIE-4B multimodal embedding model."""
+import numpy as np
+import pytest
+import torch
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/pooling/test_omnievie.py` added +177/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/pooling/test_omnievie.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #73364 - [CI] Encode the OmniEVIE prefix test requests separately so they run with the same batch shape

- 链接: https://github.com/vllm-project/vllm/pull/73364
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/pooling/test_omnievie.py`；关联提交 `35f3f3a02bc4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-5，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/pooling/test_omnievie.py` modified +7/-5 (12 lines); hunks: -48,12 +48,14 @@ def test_omnievie_token_embeddings_use_normalized_prefix(omn...; symbols: test_omnievie_token_embeddings_use_normalized_prefix，涉及 `test_omnievie_token_embeddings_use_normalized_prefix`。
- 代码 diff 细节:
  - `tests/models/multimodal/pooling/test_omnievie.py` modified +7/-5 (12 lines); hunks: -48,12 +48,14 @@ def test_omnievie_token_embeddings_use_normalized_prefix(omn...; symbols: test_omnievie_token_embeddings_use_normalized_prefix
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/pooling/test_omnievie.py
@@ -48,12 +48,14 @@ def test_omnievie_token_embeddings_use_normalized_prefix(omnievie_model) -> None
-        # Encode both requests together so the comparison isolates pooling
-        # from numerical differences due to different model batch shapes.
-        full, prefix = omnievie_model.encode(
-            [prompt, prompt],
+        # Encode the requests separately so both run with the same batch shape.
+        # Rows of one batch are not guaranteed to round identically, and the
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/pooling/test_omnievie.py` modified +7/-5
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/pooling/test_omnievie.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #62043 - [Bugfix][Qwen3-Omni] Pass prefix to thinker lm_head so quant configs match it

- 链接: https://github.com/vllm-project/vllm/pull/62043
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_omni_moe_thinker.py`；关联提交 `d61fe4ec6515`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+4/-1，可读补丁 12 行。

- `vllm/model_executor/models/qwen3_omni_moe_thinker.py` modified +4/-1 (5 lines); hunks: -1289,7 +1289,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__

```diff
diff -- vllm/model_executor/models/qwen3_omni_moe_thinker.py
@@ -1289,7 +1289,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-                config.vocab_size, config.hidden_size, quant_config=quant_config
+                config.vocab_size,
+                config.hidden_size,
+                quant_config=quant_config,
+                prefix=maybe_prefix(prefix, "lm_head"),
```

### PR #75729 - [Bugfix][Model] Fix mixed images and prompt embeddings in Qwen3-VL and Cohere Compass

- 链接: https://github.com/vllm-project/vllm/pull/75729
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_qwen3_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `0de17f47d85b`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+96/-83，可读补丁 267 行。

- `vllm/model_executor/models/qwen3_vl.py` modified +6/-41 (47 lines); hunks: -163,6 +163,7; -1744,6 +1745,7 @@ class Qwen3VLForConditionalGeneration(; symbols: Qwen3VLForConditionalGeneration, _recompute_mrope_positions, embed_multimodal, _compute_deepstack_embeds
- `tests/models/multimodal/generation/test_qwen3_vl.py` modified +36/-0 (36 lines); hunks: -5,10 +5,13; -42,6 +45,39 @@ def qwen3_vl_chat_template(*query: str) -> str:; symbols: qwen3_vl_chat_template, test_deepstack_image_with_prompt_embeds, embed, generate

```diff
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -163,6 +163,7 @@
+    DeepStackEmbeddingMixin,
@@ -1744,6 +1745,7 @@ class Qwen3VLForConditionalGeneration(
+    DeepStackEmbeddingMixin,
@@ -2629,6 +2631,10 @@ def _recompute_mrope_positions(
+            if getattr(mm, "modality", None) == "prompt_embeds":
+                # Passthrough text has no appended visual position channels.
diff -- tests/models/multimodal/generation/test_qwen3_vl.py
@@ -5,10 +5,13 @@
+from PIL import Image
+from vllm.multimodal.utils import encode_image_url
+from vllm.utils.serial_utils import tensor2base64
@@ -42,6 +45,39 @@ def qwen3_vl_chat_template(*query: str) -> str:
+@pytest.mark.core_model
+@pytest.mark.parametrize("model_id", [MODEL, "CohereLabs/North-Micro-Vision-Instruct"])
```

### PR #76150 - [Model] Honor max_video_tokens in Qwen2-VL memory profiling

- 链接: https://github.com/vllm-project/vllm/pull/76150
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_qwen2_vl.py`, `vllm/model_executor/models/qwen2_vl.py`；关联提交 `7412eac81237`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+48/-0，可读补丁 62 行。

- `tests/models/multimodal/processing/test_qwen2_vl.py` modified +34/-0 (34 lines); hunks: -463,6 +463,40 @@ def test_max_video_tokens_fills_context(; symbols: test_max_video_tokens_fills_context, test_max_video_tokens_honors_video_token_cap
- `vllm/model_executor/models/qwen2_vl.py` modified +14/-0 (14 lines); hunks: -1322,6 +1322,20 @@ def frames_on_smaller_canvas() -> tuple[ImageSize, int]:; symbols: frames_on_smaller_canvas

```diff
diff -- tests/models/multimodal/processing/test_qwen2_vl.py
@@ -463,6 +463,40 @@ def test_max_video_tokens_fills_context(
+@pytest.mark.parametrize(
+    ("mm_processor_kwargs", "expected"),
+    [
+        ({"cap_pixels_per_frame": True, "max_video_tokens": 4096}, 3686),
+        ({"cap_pixels_per_frame": True, "max_video_tokens": 8192}, 7372),
+        ({"cap_pixels_per_frame": True, "max_video_tokens": 32768}, 20000),
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -1322,6 +1322,20 @@ def frames_on_smaller_canvas() -> tuple[ImageSize, int]:
+        video_processor = getattr(self.get_hf_processor(), "video_processor", None)
+        videos_kwargs = self._merge_and_resolve_mm_processor_kwargs({}).get(
+            "videos_kwargs", {}
+        )
+        cap_enabled = videos_kwargs.get(
+            "cap_pixels_per_frame",
```

### PR #75854 - [Bugfix][Multimodal] Preserve Qwen3-VL M-RoPE positions across pruned video chunks

- 链接: https://github.com/vllm-project/vllm/pull/75854
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/model_executor/test_qwen3_vl_mrope.py`, `tests/models/multimodal/generation/test_qwen3_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/qwen3_vl.py`；关联提交 `fbad252b9dd2`
- 自动提取（不是人工审计）: GitHub files API，11 个文件，+239/-78，可读补丁 585 行。

- `tests/model_executor/test_qwen3_vl_mrope.py` modified +121/-0 (121 lines); hunks: -14,6 +14,7; -446,3 +447,123 @@ def test_pruned_video_prefix_cache_hit_matches_recompute(; symbols: test_pruned_video_prefix_cache_hit_matches_recompute, _video_embedding, test_pruned_video_chunked_prefill, test_two_pruned_videos_single_prefill
- `tests/models/multimodal/generation/test_qwen3_vl.py` modified +18/-4 (22 lines); hunks: -111,12 +111,21 @@ def max_logprob_gap(miss: CompletionOutput, hit: Completio...; -141,6 +150,8 @@ def test_qwen3_vl_pruned_video_prefix_cache_hit(; symbols: max_logprob_gap, test_qwen3_vl_pruned_video_prefix_cache_hit
- `vllm/model_executor/models/qwen3_vl.py` modified +12/-1 (13 lines); hunks: -2560,6 +2560,8 @@ def recompute_mrope_positions(; -2575,6 +2577,8 @@ def recompute_mrope_positions(; symbols: recompute_mrope_positions, _recompute_mrope_positions
- `vllm/model_executor/models/qwen2_5_vl.py` modified +4/-0 (4 lines); hunks: -73,6 +73,7; -1581,6 +1582,8 @@ def recompute_mrope_positions(; symbols: recompute_mrope_positions

```diff
diff -- tests/model_executor/test_qwen3_vl_mrope.py
@@ -14,6 +14,7 @@
+from vllm.multimodal.utils import get_mm_embedding_ranges
@@ -446,3 +447,123 @@ def test_pruned_video_prefix_cache_hit_matches_recompute(
+def _video_embedding(
+    ids: torch.Tensor, positions: torch.Tensor, span: PlaceholderRange
+) -> torch.Tensor:
+    start, end = span.offset, span.offset + span.length
diff -- tests/models/multimodal/generation/test_qwen3_vl.py
@@ -111,12 +111,21 @@ def max_logprob_gap(miss: CompletionOutput, hit: CompletionOutput) -> float:
-    "video_pruning_method,video_pruning_rate",
-    [("evs", 0.0), ("evs", 0.5), ("vidcom2", 0.5)],
-    ids=["unpruned", "evs-0.5", "vidcom2-0.5"],
+    "video_pruning_method,video_pruning_rate,chunk_size",
+    [
+        ("evs", 0.0, None),
diff -- vllm/model_executor/models/qwen3_vl.py
@@ -2560,6 +2560,8 @@ def recompute_mrope_positions(
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
