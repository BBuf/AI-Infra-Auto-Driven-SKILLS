# vLLM Qwen3.5 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `examples/pooling/score/colqwen3_5_rerank_online.py` | [#36887](https://github.com/vllm-project/vllm/pull/36887), [#46108](https://github.com/vllm-project/vllm/pull/46108) |
| `recipes/models/Qwen/Qwen3.5-0.8B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070) |
| `recipes/models/Qwen/Qwen3.5-122B-A10B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070) |
| `recipes/models/Qwen/Qwen3.5-27B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070), [#70598](https://github.com/vllm-project/vllm/pull/70598) |
| `recipes/models/Qwen/Qwen3.5-2B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070) |
| `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070), [#70598](https://github.com/vllm-project/vllm/pull/70598) |
| `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070), [#64607](https://github.com/vllm-project/vllm/pull/64607) |
| `recipes/models/Qwen/Qwen3.5-4B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070) |
| `recipes/models/Qwen/Qwen3.5-9B.yaml` | [#64070](https://github.com/vllm-project/vllm/pull/64070) |
| `rust/src/chat/tests/grammar_replay/Qwen3.5-4B.txt` | 未匹配到收录的 PR |
| `rust/src/chat/tests/templates/qwen35.jinja` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` | [#38083](https://github.com/vllm-project/vllm/pull/38083), [#45002](https://github.com/vllm-project/vllm/pull/45002), [#51293](https://github.com/vllm-project/vllm/pull/51293) |
| `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml` | [#38083](https://github.com/vllm-project/vllm/pull/38083) |
| `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` | [#46520](https://github.com/vllm-project/vllm/pull/46520) |
| `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-EMU-TP2.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` | [#44700](https://github.com/vllm-project/vllm/pull/44700), [#49881](https://github.com/vllm-project/vllm/pull/49881), [#52007](https://github.com/vllm-project/vllm/pull/52007) |
| `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` | [#38083](https://github.com/vllm-project/vllm/pull/38083), [#38632](https://github.com/vllm-project/vllm/pull/38632), [#52007](https://github.com/vllm-project/vllm/pull/52007) |
| `tests/evals/gsm8k/configs/Qwen3.5-4B-Octave-k3v3-compact.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/Qwen3.5-4B-Octave-k3v3.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/Qwen3.5-4B-Octave-k3v4.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/Qwen3.5-4B-watermark.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-35B-A3B-FP8-humming-act-fp8.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-35B-A3B-FP8-humming.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-35B-A3B-experts-int8-humming-act-int8.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-35B-A3B-experts-int8-humming.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-35B-A3B-int6wc-hadamard-humming-act-int8.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-35B-A3B-int6wc-hadamard-humming.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-4B-quantized.w4a16-ROCm.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-4B-quantized.w4a16-humming-act-fp8.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-4B-quantized.w4a16-humming-act-int8.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-4B-quantized.w4a16-humming.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-9B-int6wc-hadamard-humming-act-int8.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/humming/Qwen3.5-9B-int6wc-hadamard-humming.yaml` | 未匹配到收录的 PR |
| `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt` | [#38083](https://github.com/vllm-project/vllm/pull/38083), [#44700](https://github.com/vllm-project/vllm/pull/44700) |
| `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` | [#38155](https://github.com/vllm-project/vllm/pull/38155), [#38664](https://github.com/vllm-project/vllm/pull/38664) |
| `tests/evals/mrcr/configs/Qwen3.5-4B.yaml` | 未匹配到收录的 PR |
| `tests/lora/test_qwen35_densemodel_lora.py` | [#37816](https://github.com/vllm-project/vllm/pull/37816) |
| `tests/model_executor/test_qwen3_5_quantization.py` | 未匹配到收录的 PR |
| `tests/models/multimodal/pooling/test_colqwen3_5.py` | [#36887](https://github.com/vllm-project/vllm/pull/36887), [#46108](https://github.com/vllm-project/vllm/pull/46108), [#49372](https://github.com/vllm-project/vllm/pull/49372), [#73071](https://github.com/vllm-project/vllm/pull/73071) |
| `tests/models/qwen3_5/__init__.py` | [#64509](https://github.com/vllm-project/vllm/pull/64509) |
| `tests/models/qwen3_5/test_amd_model.py` | [#66320](https://github.com/vllm-project/vllm/pull/66320) |
| `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` | [#64723](https://github.com/vllm-project/vllm/pull/64723), [#67393](https://github.com/vllm-project/vllm/pull/67393), [#76110](https://github.com/vllm-project/vllm/pull/76110), [#76590](https://github.com/vllm-project/vllm/pull/76590) |
| `tests/models/qwen3_5/test_gdn_ba_overlap.py` | 未匹配到收录的 PR |
| `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` | [#64509](https://github.com/vllm-project/vllm/pull/64509), [#66289](https://github.com/vllm-project/vllm/pull/66289), [#67393](https://github.com/vllm-project/vllm/pull/67393), [#70028](https://github.com/vllm-project/vllm/pull/70028), [#72990](https://github.com/vllm-project/vllm/pull/72990), [#76110](https://github.com/vllm-project/vllm/pull/76110) |
| `tests/models/qwen3_5/test_sequence_parallel.py` | [#61644](https://github.com/vllm-project/vllm/pull/61644) |
| `tests/models/qwen3_5/xpu_specialized_decode/__init__.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `tests/models/qwen3_5/xpu_specialized_decode/test_integration.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `tests/models/test_qwen3_5.py` | [#51012](https://github.com/vllm-project/vllm/pull/51012), [#64687](https://github.com/vllm-project/vllm/pull/64687), [#66320](https://github.com/vllm-project/vllm/pull/66320), [#75182](https://github.com/vllm-project/vllm/pull/75182) |
| `tests/models/test_qwen3_5_mtp_config.py` | [#50734](https://github.com/vllm-project/vllm/pull/50734), [#55369](https://github.com/vllm-project/vllm/pull/55369), [#62111](https://github.com/vllm-project/vllm/pull/62111) |
| `tests/models/test_qwen3_5_slot.py` | 未匹配到收录的 PR |
| `tests/v1/e2e/spec_decode/mtp/qwen3_5/__init__.py` | 未匹配到收录的 PR |
| `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py` | [#62111](https://github.com/vllm-project/vllm/pull/62111), [#68286](https://github.com/vllm-project/vllm/pull/68286) |
| `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_rejected_placeholders.py` | 未匹配到收录的 PR |
| `vllm/model_executor/models/colqwen3_5.py` | [#36887](https://github.com/vllm-project/vllm/pull/36887), [#46108](https://github.com/vllm-project/vllm/pull/46108), [#54847](https://github.com/vllm-project/vllm/pull/54847) |
| `vllm/model_executor/models/qwen3_5.py` | [#34110](https://github.com/vllm-project/vllm/pull/34110), [#34198](https://github.com/vllm-project/vllm/pull/34198), [#34200](https://github.com/vllm-project/vllm/pull/34200), [#34313](https://github.com/vllm-project/vllm/pull/34313), [#34489](https://github.com/vllm-project/vllm/pull/34489), [#34492](https://github.com/vllm-project/vllm/pull/34492), [#34512](https://github.com/vllm-project/vllm/pull/34512), [#34683](https://github.com/vllm-project/vllm/pull/34683), [#34697](https://github.com/vllm-project/vllm/pull/34697), [#34719](https://github.com/vllm-project/vllm/pull/34719), [#34723](https://github.com/vllm-project/vllm/pull/34723), [#35617](https://github.com/vllm-project/vllm/pull/35617), ... (34 total) |
| `vllm/model_executor/models/qwen3_5_mtp.py` | [#34110](https://github.com/vllm-project/vllm/pull/34110), [#34512](https://github.com/vllm-project/vllm/pull/34512), [#35581](https://github.com/vllm-project/vllm/pull/35581), [#37114](https://github.com/vllm-project/vllm/pull/37114), [#38832](https://github.com/vllm-project/vllm/pull/38832), [#42716](https://github.com/vllm-project/vllm/pull/42716), [#45002](https://github.com/vllm-project/vllm/pull/45002), [#48816](https://github.com/vllm-project/vllm/pull/48816), [#62111](https://github.com/vllm-project/vllm/pull/62111), [#67414](https://github.com/vllm-project/vllm/pull/67414), [#68286](https://github.com/vllm-project/vllm/pull/68286) |
| `vllm/model_executor/models/qwen3_5_slot.py` | 未匹配到收录的 PR |
| `vllm/models/qwen3_5/__init__.py` | [#51012](https://github.com/vllm-project/vllm/pull/51012), [#64687](https://github.com/vllm-project/vllm/pull/64687), [#66320](https://github.com/vllm-project/vllm/pull/66320) |
| `vllm/models/qwen3_5/amd/__init__.py` | [#66320](https://github.com/vllm-project/vllm/pull/66320) |
| `vllm/models/qwen3_5/amd/model.py` | [#66320](https://github.com/vllm-project/vllm/pull/66320), [#70784](https://github.com/vllm-project/vllm/pull/70784), [#73785](https://github.com/vllm-project/vllm/pull/73785), [#75182](https://github.com/vllm-project/vllm/pull/75182) |
| `vllm/models/qwen3_5/amd/mtp.py` | [#66320](https://github.com/vllm-project/vllm/pull/66320), [#68286](https://github.com/vllm-project/vllm/pull/68286) |
| `vllm/models/qwen3_5/common/__init__.py` | [#66320](https://github.com/vllm-project/vllm/pull/66320) |
| `vllm/models/qwen3_5/common/fused_gdn_gated_norm.py` | [#66320](https://github.com/vllm-project/vllm/pull/66320) |
| `vllm/models/qwen3_5/nvidia/__init__.py` | [#51012](https://github.com/vllm-project/vllm/pull/51012) |
| `vllm/models/qwen3_5/nvidia/model.py` | [#51012](https://github.com/vllm-project/vllm/pull/51012), [#64425](https://github.com/vllm-project/vllm/pull/64425), [#64509](https://github.com/vllm-project/vllm/pull/64509), [#64723](https://github.com/vllm-project/vllm/pull/64723), [#66289](https://github.com/vllm-project/vllm/pull/66289), [#66320](https://github.com/vllm-project/vllm/pull/66320), [#66866](https://github.com/vllm-project/vllm/pull/66866), [#67393](https://github.com/vllm-project/vllm/pull/67393), [#70028](https://github.com/vllm-project/vllm/pull/70028), [#70784](https://github.com/vllm-project/vllm/pull/70784), [#72990](https://github.com/vllm-project/vllm/pull/72990), [#73785](https://github.com/vllm-project/vllm/pull/73785), ... (15 total) |
| `vllm/models/qwen3_5/nvidia/mtp.py` | [#51012](https://github.com/vllm-project/vllm/pull/51012), [#62111](https://github.com/vllm-project/vllm/pull/62111), [#67414](https://github.com/vllm-project/vllm/pull/67414), [#68286](https://github.com/vllm-project/vllm/pull/68286), [#74099](https://github.com/vllm-project/vllm/pull/74099) |
| `vllm/models/qwen3_5/nvidia/ops/__init__.py` | [#51012](https://github.com/vllm-project/vllm/pull/51012) |
| `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` | [#64723](https://github.com/vllm-project/vllm/pull/64723), [#67393](https://github.com/vllm-project/vllm/pull/67393), [#70028](https://github.com/vllm-project/vllm/pull/70028), [#72990](https://github.com/vllm-project/vllm/pull/72990), [#76110](https://github.com/vllm-project/vllm/pull/76110), [#76590](https://github.com/vllm-project/vllm/pull/76590) |
| `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` | [#64509](https://github.com/vllm-project/vllm/pull/64509), [#66289](https://github.com/vllm-project/vllm/pull/66289), [#67393](https://github.com/vllm-project/vllm/pull/67393), [#70028](https://github.com/vllm-project/vllm/pull/70028), [#72990](https://github.com/vllm-project/vllm/pull/72990), [#76110](https://github.com/vllm-project/vllm/pull/76110) |
| `vllm/models/qwen3_5/xpu/__init__.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/model.py` | [#61644](https://github.com/vllm-project/vllm/pull/61644), [#64687](https://github.com/vllm-project/vllm/pull/64687), [#69314](https://github.com/vllm-project/vllm/pull/69314), [#70784](https://github.com/vllm-project/vllm/pull/70784), [#73785](https://github.com/vllm-project/vllm/pull/73785), [#75182](https://github.com/vllm-project/vllm/pull/75182) |
| `vllm/models/qwen3_5/xpu/mtp.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687), [#68286](https://github.com/vllm-project/vllm/pull/68286), [#72624](https://github.com/vllm-project/vllm/pull/72624) |
| `vllm/models/qwen3_5/xpu/specialized_decode/README.md` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/specialized_decode/__init__.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/specialized_decode/config.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/specialized_decode/hooks.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/specialized_decode/model_state.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/specialized_decode/moe.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/specialized_decode/planning.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |
| `vllm/models/qwen3_5/xpu/specialized_decode/weights.py` | [#64687](https://github.com/vllm-project/vllm/pull/64687) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 77
- 原文档显式引用补充 PR 数: 10
- 当前文档总 PR 数: 87
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-01-07 | [#31104](https://github.com/vllm-project/vllm/pull/31104) | merged | [BugFix] LoRA: Support loading base_layer of experts | `vllm/model_executor/layers/fused_moe/layer.py`, `vllm/model_executor/models/deepseek_v2.py`, `vllm/model_executor/models/llama4.py` |
| 2026-02-09 | [#34110](https://github.com/vllm-project/vllm/pull/34110) | merged | [MODEL] Adding Support for Qwen3.5 Models | `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py` |
| 2026-02-10 | [#34198](https://github.com/vllm-project/vllm/pull/34198) | merged | [Bugfix] Adopt `ChunkGatedDeltaRule` for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-10 | [#34200](https://github.com/vllm-project/vllm/pull/34200) | merged | [Bugfix] Fix mamba cache dtype for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-11 | [#34313](https://github.com/vllm-project/vllm/pull/34313) | merged | [Bugfix] Fix weight naming in Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-13 | [#34489](https://github.com/vllm-project/vllm/pull/34489) | merged | [Bugfix] Fix mamba state dtype setting for Qwen3-Next and Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-13 | [#34512](https://github.com/vllm-project/vllm/pull/34512) | merged | [Misc] Port Qwen3.5 Configs | `vllm/transformers_utils/configs/qwen3_5_moe.py`, `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-14 | [#34554](https://github.com/vllm-project/vllm/pull/34554) | merged | [Bugfix] Fix Qwen3.5 config loading | `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py` |
| 2026-02-16 | [#34492](https://github.com/vllm-project/vllm/pull/34492) | merged | [Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-16 | [#34604](https://github.com/vllm-project/vllm/pull/34604) | merged | [Misc] fix qwen3.5 config | `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py` |
| 2026-02-16 | [#34610](https://github.com/vllm-project/vllm/pull/34610) | merged | Revert "[Misc] fix qwen3.5 config" | `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py` |
| 2026-02-17 | [#34683](https://github.com/vllm-project/vllm/pull/34683) | merged | Revert "[Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj" | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-18 | [#34697](https://github.com/vllm-project/vllm/pull/34697) | merged | [Bugfix] Redo Qwen3.5/Qwen3-Next GDN projector fusion | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-18 | [#34723](https://github.com/vllm-project/vllm/pull/34723) | merged | [Bugfix] Fix prefix creation for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-19 | [#34719](https://github.com/vllm-project/vllm/pull/34719) | merged | [Bugfix] Qwen3.5 kv-scale weight remapping | `vllm/model_executor/models/qwen3_5.py` |
| 2026-02-28 | [#35581](https://github.com/vllm-project/vllm/pull/35581) | merged | Fix Qwen3_5MTP packed_modules_mapping for gate_up_proj | `vllm/model_executor/models/qwen3_5_mtp.py` |
| 2026-03-01 | [#35617](https://github.com/vllm-project/vllm/pull/35617) | merged | [Bugfix][Model] Fix Qwen3.5/Qwen3Next ignoring --dtype flag on older GPUs | `vllm/model_executor/models/qwen3_5.py` |
| 2026-03-11 | [#36658](https://github.com/vllm-project/vllm/pull/36658) | merged | Add: Eagle3 support for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-03-17 | [#36887](https://github.com/vllm-project/vllm/pull/36887) | merged | [Model] Add ColQwen3.5 4.5B support | `vllm/model_executor/models/colqwen3_5.py`, `tests/models/multimodal/pooling/test_colqwen3_5.py`, `examples/pooling/score/colqwen3_5_rerank_online.py` |
| 2026-03-19 | [#37448](https://github.com/vllm-project/vllm/pull/37448) | merged | Fix AttributeError in Qwen3.5 GDN layers with quantized models | `vllm/model_executor/models/qwen3_5.py` |
| 2026-03-20 | [#36976](https://github.com/vllm-project/vllm/pull/36976) | merged | [Bugfix][LoRA] Fix Qwen35 LoRA | `vllm/model_executor/models/qwen3_5.py` |
| 2026-03-23 | [#37816](https://github.com/vllm-project/vllm/pull/37816) | merged | [CI/Build][LoRA] Update Qwen35 LoRA testing | `tests/lora/test_qwen35_densemodel_lora.py` |
| 2026-03-26 | [#38083](https://github.com/vllm-project/vllm/pull/38083) | merged | [Bugfix] Fix DeepGemm E8M0 accuracy degradation for Qwen3.5 FP8 on Blackwell | `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml` |
| 2026-03-26 | [#38155](https://github.com/vllm-project/vllm/pull/38155) | merged | [ROCm][CI] Add LM Eval Qwen3.5 Models test for MI355 | `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` |
| 2026-03-27 | [#37975](https://github.com/vllm-project/vllm/pull/37975) | merged | [Model] Extract GatedDeltaNetAttention into shared layer for Qwen3Next and Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-03-31 | [#38632](https://github.com/vllm-project/vllm/pull/38632) | merged | [CI] fix LM Eval Qwen3.5 Models (B200) | `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` |
| 2026-04-02 | [#38650](https://github.com/vllm-project/vllm/pull/38650) | closed | [Bugfix] Enable MTP for the official Qwen3.5 NVFP4 checkpoint | `vllm/model_executor/models/qwen3_5_mtp.py` |
| 2026-04-03 | [#38664](https://github.com/vllm-project/vllm/pull/38664) | merged | [CI][ROCm] Add Qwen3.5-35B-A3B-MXFP4 model eval into CI | `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` |
| 2026-04-03 | [#38832](https://github.com/vllm-project/vllm/pull/38832) | merged | [Bugfix] Fix NVFP4+MTP crash: force unquantized mtp.fc for Qwen3.5 | `vllm/model_executor/models/qwen3_5_mtp.py` |
| 2026-04-03 | [#38927](https://github.com/vllm-project/vllm/pull/38927) | merged | [Bugfix][LoRA] Fix missing in_proj_z in Qwen3_5ForConditionalGenerati… | `vllm/model_executor/models/qwen3_5.py` |
| 2026-04-21 | [#37114](https://github.com/vllm-project/vllm/pull/37114) | merged | [Bugfix] LoRA: extend expert base_layer loading to Qwen3.5 and Step3.x | `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py` |
| 2026-05-10 | [#37912](https://github.com/vllm-project/vllm/pull/37912) | merged | [Bugfix] Fuse Qwen3.5 in_qkvz_proj forwarding with LoRA enabled | `vllm/model_executor/models/qwen3_5.py` |
| 2026-05-13 | [#42151](https://github.com/vllm-project/vllm/pull/42151) | merged | [MM][Perf][CG] Support ViT full CUDA graph for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-05-14 | [#42521](https://github.com/vllm-project/vllm/pull/42521) | merged | [Fix] Weight loading for qwen3_5 using runai_streamer | `vllm/model_executor/models/qwen3_5.py` |
| 2026-05-17 | [#42716](https://github.com/vllm-project/vllm/pull/42716) | merged | Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer | `vllm/model_executor/models/qwen3_5_mtp.py` |
| 2026-05-18 | [#41436](https://github.com/vllm-project/vllm/pull/41436) | merged | [ROCm][Quantization][3/N] Refactor quark_moe w4a4 w/ oracle | `vllm/model_executor/layers/quantization/quark/quark_moe.py`, `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`, `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` |
| 2026-05-22 | [#41126](https://github.com/vllm-project/vllm/pull/41126) | merged | [Attention] Mamba attention module refactor | `vllm/model_executor/models/olmo_hybrid.py`, `vllm/model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py`, `vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` |
| 2026-05-26 | [#42124](https://github.com/vllm-project/vllm/pull/42124) | merged | Add LM head quantization support for ModelOpt | `tests/model_executor/test_qwen3_5_quantization.py`, `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/model_executor/layers/quantization/modelopt.py` |
| 2026-06-06 | [#44700](https://github.com/vllm-project/vllm/pull/44700) | merged | [PERF] [Qwen3.5] Split mixed prefill+decode batches: route decodes to the recurrent kernel | `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt`, `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` |
| 2026-06-09 | [#45002](https://github.com/vllm-project/vllm/pull/45002) | merged | [Bugfix] fix qwen3.5 ep weight loading | `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` |
| 2026-06-10 | [#39419](https://github.com/vllm-project/vllm/pull/39419) | merged | [SpecDecode] Reduce TP communication for large-vocab draft models speculative decoding | `vllm/model_executor/models/interfaces.py`, `vllm/model_executor/models/llama4_eagle.py`, `vllm/model_executor/models/qwen3.py` |
| 2026-06-11 | [#45161](https://github.com/vllm-project/vllm/pull/45161) | merged | Deprecate Transformers v4 support | `vllm/model_executor/models/transformers/base.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/model_loader/weight_utils.py` |
| 2026-06-22 | [#46108](https://github.com/vllm-project/vllm/pull/46108) | merged | [Model] ColQwen3.5: fix retrieval correctness (bias + bidirectional) | `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/colqwen3_5.py`, `examples/pooling/score/colqwen3_5_rerank_online.py` |
| 2026-06-23 | [#44434](https://github.com/vllm-project/vllm/pull/44434) | merged | [ROCm][Bugfix][Perf] enable shared expert fusion for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-06-23 | [#46520](https://github.com/vllm-project/vllm/pull/46520) | merged | [ROCm][CI] Shard LM Eval Qwen3-5 Models (B200-MI355) in AMD CI | `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` |
| 2026-07-23 | [#48816](https://github.com/vllm-project/vllm/pull/48816) | merged | Fix GPTQ quantized Qwen3.5 MTP weight loading with spec decode | `vllm/model_executor/models/qwen3_5_mtp.py` |
| 2026-07-26 | [#49372](https://github.com/vllm-project/vllm/pull/49372) | merged | [Bugfix] Respect declared attention contract for ColQwen3.5 retrievers | `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/config.py` |
| 2026-07-27 | [#48912](https://github.com/vllm-project/vllm/pull/48912) | merged | [Model] Enable EVS for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-07-28 | [#49881](https://github.com/vllm-project/vllm/pull/49881) | merged | [CI] Increase Qwen3.5 MTP GSM8K generation length | `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` |
| 2026-07-29 | [#50210](https://github.com/vllm-project/vllm/pull/50210) | merged | [Model] Support Qwen3.5 text-only dense and MoE models | `vllm/model_executor/models/qwen3_5.py` |
| 2026-08-02 | [#50704](https://github.com/vllm-project/vllm/pull/50704) | merged | [Bugfix][Models] Accept Qwen3_5MoeTextConfig in Qwen3_5MoeProcessingInfo for transformers 5.x compatibility | `vllm/model_executor/models/qwen3_5.py` |
| 2026-08-06 | [#50355](https://github.com/vllm-project/vllm/pull/50355) | merged | [Model] Fix weight prefix mapping for native Qwen3.5 text-only checkp… | `vllm/model_executor/models/qwen3_5.py` |
| 2026-08-07 | [#51293](https://github.com/vllm-project/vllm/pull/51293) | merged | [CI] Re-enable FI autotune in GSM8K config for Qwen3.5-35B-A3B | `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` |
| 2026-08-10 | [#50734](https://github.com/vllm-project/vllm/pull/50734) | merged | [Bugfix][Model] Fix Qwen3.5 MTP for text-only checkpoints | `tests/models/test_qwen3_5_mtp_config.py`, `vllm/multimodal/registry.py`, `vllm/config/speculative.py` |
| 2026-08-12 | [#52007](https://github.com/vllm-project/vllm/pull/52007) | merged | [CI Bug] Fix ci qwen3.5 | `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` |
| 2026-08-19 | [#48850](https://github.com/vllm-project/vllm/pull/48850) | merged | [Bugfix][LoRA] Add embedding_modules for Qwen3.5 CausalLM | `vllm/model_executor/models/qwen3_5.py` |
| 2026-09-02 | [#54847](https://github.com/vllm-project/vllm/pull/54847) | merged | [Bugfix] Fix ColQwen3.5 pooler projector initialization | `vllm/model_executor/models/colqwen3_5.py` |
| 2026-09-07 | [#55369](https://github.com/vllm-project/vllm/pull/55369) | merged | [Bugfix][Spec Decode] Resolve n_predict from text_config for Qwen3.5 multimodal MTP | `tests/models/test_qwen3_5_mtp_config.py`, `vllm/config/speculative.py` |
| 2026-09-29 | [#51289](https://github.com/vllm-project/vllm/pull/51289) | merged | [Model] Extend device-side mm normalization to Qwen3VL/Qwen3.5/Qwen4Next | `vllm/model_executor/models/qwen3_5.py` |
| 2026-10-10 | [#59853](https://github.com/vllm-project/vllm/pull/59853) | merged | [Model] Drop the 4x M-RoPE cache headroom for Qwen3-VL, Qwen3.5 and Qwen3.8 | `vllm/model_executor/models/qwen3_5.py` |
| 2026-10-29 | [#51012](https://github.com/vllm-project/vllm/pull/51012) | merged | [Models] Deprecate `torch.compile` for Qwen3.5 models | `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/mtp.py`, `vllm/models/qwen3_5/__init__.py` |
| 2026-10-29 | [#64425](https://github.com/vllm-project/vllm/pull/64425) | merged | [Perf] Qwen3.5 GDN: overlap in_proj_ba with in_proj_qkvz on the aux stream | `vllm/models/qwen3_5/nvidia/model.py` |
| 2026-10-30 | [#64509](https://github.com/vllm-project/vllm/pull/64509) | merged | [Perf][Qwen3.5] (NVIDIA-only) Fused norm+quant and gate+quant | `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` |
| 2026-10-30 | [#62111](https://github.com/vllm-project/vllm/pull/62111) | merged | [Bugfix] Fix multi-layer MTP module selection for Qwen3.5 and Qwen3-Next | `tests/models/test_qwen3_5_mtp_config.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/model_executor/models/qwen3_next_mtp.py` |
| 2026-11-01 | [#64607](https://github.com/vllm-project/vllm/pull/64607) | merged | [Recipe] Qwen3.5-397B-A17B: add the B200 NVFP4 TP2 agentic preset | `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` |
| 2026-11-03 | [#64723](https://github.com/vllm-project/vllm/pull/64723) | merged | [Perf][Qwen3.5] (NVIDIA path) Fused AR+norm+quant | `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py` |
| 2026-11-09 | [#66289](https://github.com/vllm-project/vllm/pull/66289) | merged | [Bugfix][Qwen3.5] Replace FlashInfer GemmaRMSNorm JIT with Triton for arch<sm80 | `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py` |
| 2026-11-11 | [#64070](https://github.com/vllm-project/vllm/pull/64070) | merged | [Recipe] Qwen3.5: keep configuration-specific content out of the guides | `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml`, `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml`, `recipes/models/Qwen/Qwen3.5-122B-A10B.yaml` |
| 2026-11-16 | [#67393](https://github.com/vllm-project/vllm/pull/67393) | merged | [Perf][Qwen3.5] Fuse dynamic per-token FP8 input quant into the Gemma add-RMSNorm | `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`, `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` |
| 2026-11-16 | [#66866](https://github.com/vllm-project/vllm/pull/66866) | merged | [Model] Support sequence parallelism with pipeline parallelism for Qwen3-Next, Qwen3.5 and DeepSeek-V2/V3 | `vllm/models/qwen3_5/nvidia/model.py`, `vllm/model_executor/models/qwen3_5.py` |
| 2026-11-16 | [#66320](https://github.com/vllm-project/vllm/pull/66320) | merged | [ROCm][Model] Run Qwen3.5 on the eager breakable-graph model on MI355X | `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/amd/mtp.py`, `tests/models/qwen3_5/test_amd_model.py` |
| 2026-11-19 | [#64687](https://github.com/vllm-project/vllm/pull/64687) | merged | [Models][XPU] Port eager Qwen3.5 models and fuse MoE decode | `vllm/models/qwen3_5/xpu/model.py`, `tests/models/qwen3_5/xpu_specialized_decode/test_integration.py`, `vllm/models/qwen3_5/xpu/mtp.py` |
| 2026-11-19 | [#67414](https://github.com/vllm-project/vllm/pull/67414) | merged | [Bugfix][Quantization] Remove the Qwen3.5 MTP draft quantization workaround | `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/models/qwen3_5/nvidia/mtp.py` |
| 2026-11-24 | [#69314](https://github.com/vllm-project/vllm/pull/69314) | merged | [XPU][Qwen3.5] Support sequence parallelism with pipeline parallelism | `vllm/models/qwen3_5/xpu/model.py` |
| 2026-11-30 | [#70598](https://github.com/vllm-project/vllm/pull/70598) | merged | [Recipes][XPU] Fix Qwen3.5 GPTQ-Int4 serving configurations on Intel Arc Pro B70 | `recipes/models/Qwen/Qwen3.5-27B.yaml`, `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` |
| 2026-12-01 | [#70784](https://github.com/vllm-project/vllm/pull/70784) | merged | [Bugfix][Model] Initialize video pruning state for Qwen3.5 | `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py` |
| 2026-12-05 | [#70028](https://github.com/vllm-project/vllm/pull/70028) | merged | [Perf] Qwen3.5: fuse block-FP8 (group-128) input quant into the input RMSNorm | `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` |
| 2026-12-07 | [#61644](https://github.com/vllm-project/vllm/pull/61644) | merged | [Qwen3.5][XPU] Support sequence parallelism with fused all-gather/reduce-scatter GEMMs | `vllm/models/qwen3_5/xpu/model.py`, `vllm/models/qwen3_5/xpu/ops/ag_gemm.py`, `tests/models/qwen3_5/test_sequence_parallel.py` |
| 2026-12-09 | [#73071](https://github.com/vllm-project/vllm/pull/73071) | merged | [CI] Move the OmniEVIE tests into their own module so the ColQwen3.5 … | `tests/models/multimodal/pooling/test_colqwen3_5.py` |
| 2026-12-10 | [#72990](https://github.com/vllm-project/vllm/pull/72990) | merged | [Perf][Qwen3.5] Fuse dynamic per-token INT8 input quant into Gemma add-RMSNorm | `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` |
| 2026-12-11 | [#72624](https://github.com/vllm-project/vllm/pull/72624) | merged | [Bugfix][XPU] Fix draft step routing and local argmax for Qwen3.5 MTP | `vllm/models/qwen3_5/xpu/mtp.py` |
| 2026-12-17 | [#74099](https://github.com/vllm-project/vllm/pull/74099) | merged | [Bugfix] Do not initialize CUDA when importing Qwen3.5 models | `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/mtp.py` |
| 2026-12-17 | [#73785](https://github.com/vllm-project/vllm/pull/73785) | merged | [Bugfix][Model] Initialize marker embeddings for Qwen3.5 encoder-only pruning | `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py` |
| 2026-12-21 | [#76110](https://github.com/vllm-project/vllm/pull/76110) | merged | [Quantization][Humming] Support QuantizedActivation fusion for Humming linears and Qwen3.5 norms | `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` |
| 2026-12-22 | [#75182](https://github.com/vllm-project/vllm/pull/75182) | merged | [Bugfix][Model] Load Qwen3.5 pooling checkpoints saved by Transformers | `tests/models/test_qwen3_5.py`, `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/amd/model.py` |
| 2026-12-22 | [#76590](https://github.com/vllm-project/vllm/pull/76590) | merged | [Perf][Qwen3.5] Quantize MXFP8 inside FlashInfer's fused all-reduce norm | `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`, `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` |
| 2026-12-23 | [#68286](https://github.com/vllm-project/vllm/pull/68286) | merged | [Bugfix][Spec Decode] Fail when a Qwen3.5 MTP checkpoint has no mtp.* weights | `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/models/qwen3_5/amd/mtp.py`, `vllm/models/qwen3_5/nvidia/mtp.py` |

## 逐 PR diff 审计卡

### PR #31104 - [BugFix] LoRA: Support loading base_layer of experts

- 链接: https://github.com/vllm-project/vllm/pull/31104
- 状态/时间: merged / 2026-01-07
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 35 个文件，+46/-3，可读 patch 319 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BugFix] LoRA: Support loading base_layer of experts」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/layers/fused_moe/layer.py`, `vllm/model_executor/models/deepseek_v2.py`, `vllm/model_executor/models/llama4.py`；技术摘要: 覆盖「[BugFix] LoRA: Support loading base_layer of experts」；主要实现面是 `vllm/model_executor/layers/fused_moe/layer.py`, `vllm/model_executor/models/deepseek_v2.py`, `vllm/model_executor/models/llama4.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/layers/fused_moe/layer.py` modified +10/-3 (13 lines); hunks: -2007,6 +2007,7 @@ def combine_output(states: torch.Tensor) -> torch.Tensor:; -2025,13 +2026,19 @@ def make_expert_params_mapping(; symbols: combine_output, make_expert_params_mapping，涉及 `combine_output, make_expert_params_mapping`；`vllm/model_executor/models/deepseek_v2.py` modified +2/-0 (2 lines); hunks: -1486,6 +1486,7 @@ def get_expert_mapping(self) -> list[tuple[str, str, int,...; -1519,6 +1520,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: get_expert_mapping, load_weights，涉及 `get_expert_mapping, load_weights`；`vllm/model_executor/models/llama4.py` modified +2/-0 (2 lines); hunks: -539,6 +539,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; -548,6 +549,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights，涉及 `load_weights`；`vllm/model_executor/models/afmoe.py` modified +1/-0 (1 lines); hunks: -475,6 +475,7 @@ def get_expert_mapping(self) -> list[tuple[str, str, int, st...; symbols: get_expert_mapping，涉及 `get_expert_mapping`。
- 代码 diff 细节:
  - `vllm/model_executor/layers/fused_moe/layer.py` modified +10/-3 (13 lines); hunks: -2007,6 +2007,7 @@ def combine_output(states: torch.Tensor) -> torch.Tensor:; -2025,13 +2026,19 @@ def make_expert_params_mapping(; symbols: combine_output, make_expert_params_mapping
  - `vllm/model_executor/models/deepseek_v2.py` modified +2/-0 (2 lines); hunks: -1486,6 +1486,7 @@ def get_expert_mapping(self) -> list[tuple[str, str, int,...; -1519,6 +1520,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: get_expert_mapping, load_weights
  - `vllm/model_executor/models/llama4.py` modified +2/-0 (2 lines); hunks: -539,6 +539,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; -548,6 +549,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
  - `vllm/model_executor/models/afmoe.py` modified +1/-0 (1 lines); hunks: -475,6 +475,7 @@ def get_expert_mapping(self) -> list[tuple[str, str, int, st...; symbols: get_expert_mapping
  - `vllm/model_executor/models/bailing_moe.py` modified +1/-0 (1 lines); hunks: -476,6 +476,7 @@ def forward(; symbols: forward, get_expert_mapping
- 关键代码摘录:

```diff
diff -- vllm/model_executor/layers/fused_moe/layer.py
@@ -2007,6 +2007,7 @@ def combine_output(states: torch.Tensor) -> torch.Tensor:
+        model: torch.nn.Module,
@@ -2025,13 +2026,19 @@ def make_expert_params_mapping(
+        base_layer = (
+            "base_layer."
+            if any(".base_layer." in name for name, _ in model.named_parameters())
+            else ""
diff -- vllm/model_executor/models/deepseek_v2.py
@@ -1486,6 +1486,7 @@ def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
+            self,
@@ -1519,6 +1520,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+            self,
diff -- vllm/model_executor/models/llama4.py
@@ -539,6 +539,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+            self,
@@ -548,6 +549,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+            self,
```

- 已读文件:
  - runtime: `vllm/model_executor/layers/fused_moe/layer.py` modified +10/-3; `vllm/model_executor/models/deepseek_v2.py` modified +2/-0; `vllm/model_executor/models/llama4.py` modified +2/-0; `vllm/model_executor/models/afmoe.py` modified +1/-0; `vllm/model_executor/models/bailing_moe.py` modified +1/-0; `vllm/model_executor/models/deepseek_eagle.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/fused_moe/layer.py`, `vllm/model_executor/models/afmoe.py`, `vllm/model_executor/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34110 - [MODEL] Adding Support for Qwen3.5 Models

- 链接: https://github.com/vllm-project/vllm/pull/34110
- 状态/时间: merged / 2026-02-09
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34110 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`；关联提交 `9562912cead1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 11 个文件，+1501/-9，可读 patch 1631 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MODEL] Adding Support for Qwen3.5 Models」；模型线: Qwen3.5；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`；技术摘要: 覆盖「[MODEL] Adding Support for Qwen3.5 Models」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` added +993/-0 (993 lines); hunks: -0,0 +1,993; symbols: Qwen3_5ProcessingInfo, get_hf_config, Qwen3_5MoeProcessingInfo, Qwen3_5GatedDeltaNet，涉及 `Qwen3_5ProcessingInfo, get_hf_config, Qwen3_5MoeProcessingInfo`；`vllm/model_executor/models/qwen3_5_mtp.py` added +447/-0 (447 lines); hunks: -0,0 +1,447; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward，涉及 `Qwen3_5MultiTokenPredictor, __init__, embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` added +993/-0 (993 lines); hunks: -0,0 +1,993; symbols: Qwen3_5ProcessingInfo, get_hf_config, Qwen3_5MoeProcessingInfo, Qwen3_5GatedDeltaNet
  - `vllm/model_executor/models/qwen3_5_mtp.py` added +447/-0 (447 lines); hunks: -0,0 +1,447; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -0,0 +1,993 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The vLLM team.
+# Copyright 2025 The Qwen Team.
+# Copyright 2025 The HuggingFace Inc. team.
+# All rights reserved.
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -0,0 +1,447 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Qwen3_5 MTP model."""
+import typing
+from collections.abc import Callable, Iterable
+import torch
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` added +993/-0; `vllm/model_executor/models/qwen3_5_mtp.py` added +447/-0
- 验证与风险: diff 自带测试面 `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #34198 - [Bugfix] Adopt `ChunkGatedDeltaRule` for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/34198
- 状态/时间: merged / 2026-02-10
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34198 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `047a457fa4af`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-0，可读 patch 17 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Adopt `ChunkGatedDeltaRule` for Qwen3.5」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Adopt `ChunkGatedDeltaRule` for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +3/-0 (3 lines); hunks: -99,6 +99,7; -268,6 +269,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +3/-0 (3 lines); hunks: -99,6 +99,7; -268,6 +269,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -99,6 +99,7 @@
+    ChunkGatedDeltaRule,
@@ -268,6 +269,8 @@ def __init__(
+        self.chunk_gated_delta_rule = ChunkGatedDeltaRule()
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34200 - [Bugfix] Fix mamba cache dtype for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/34200
- 状态/时间: merged / 2026-02-10
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34200 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `9615575afc0d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-1，可读 patch 11 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix mamba cache dtype for Qwen3.5」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Fix mamba cache dtype for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +2/-1 (3 lines); hunks: -867,8 +867,9 @@ def get_mamba_state_dtype_from_config(; symbols: get_mamba_state_dtype_from_config，涉及 `get_mamba_state_dtype_from_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +2/-1 (3 lines); hunks: -867,8 +867,9 @@ def get_mamba_state_dtype_from_config(; symbols: get_mamba_state_dtype_from_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -867,8 +867,9 @@ def get_mamba_state_dtype_from_config(
+        mamba_ssm_dtype = vllm_config.model_config.hf_text_config.mamba_ssm_dtype
-            vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype
+            vllm_config.model_config.dtype, mamba_ssm_dtype
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34313 - [Bugfix] Fix weight naming in Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/34313
- 状态/时间: merged / 2026-02-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34313 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `0b20469c627e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix weight naming in Qwen3.5」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Fix weight naming in Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -206,7 +206,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -206,7 +206,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -206,7 +206,7 @@ def __init__(
-            prefix=f"{prefix}.in_proj_ba",
+            prefix=f"{prefix}.in_proj_b",
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34489 - [Bugfix] Fix mamba state dtype setting for Qwen3-Next and Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/34489
- 状态/时间: merged / 2026-02-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34489 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `eea3024f43e0`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+42/-6，可读 patch 91 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix mamba state dtype setting for Qwen3-Next and Qwen3.5」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Fix mamba state dtype setting for Qwen3-Next and Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +3/-2 (5 lines); hunks: -870,9 +870,10 @@ def get_mamba_state_dtype_from_config(; symbols: get_mamba_state_dtype_from_config，涉及 `get_mamba_state_dtype_from_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +3/-2 (5 lines); hunks: -870,9 +870,10 @@ def get_mamba_state_dtype_from_config(; symbols: get_mamba_state_dtype_from_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -870,9 +870,10 @@ def get_mamba_state_dtype_from_config(
-        mamba_ssm_dtype = vllm_config.model_config.hf_text_config.mamba_ssm_dtype
-            vllm_config.model_config.dtype, mamba_ssm_dtype
+            vllm_config.model_config.dtype,
+            vllm_config.cache_config.mamba_cache_dtype,
+            vllm_config.cache_config.mamba_ssm_cache_dtype,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/mamba/mamba_utils.py`, `vllm/model_executor/models/config.py`, `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34512 - [Misc] Port Qwen3.5 Configs

- 链接: https://github.com/vllm-project/vllm/pull/34512
- 状态/时间: merged / 2026-02-13
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34512 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；关联提交 `5885e330efea`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+410/-12，可读 patch 473 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] Port Qwen3.5 Configs」；模型线: Qwen3.5；类别: 模型实现调整；主要 diff: `vllm/transformers_utils/configs/qwen3_5_moe.py`, `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Misc] Port Qwen3.5 Configs」；主要实现面是 `vllm/transformers_utils/configs/qwen3_5_moe.py`, `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/transformers_utils/configs/qwen3_5_moe.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: Qwen3_5MoeTextConfig, __init__, Qwen3_5MoeVisionConfig, Qwen3_5MoeConfig，涉及 `Qwen3_5MoeTextConfig, __init__, Qwen3_5MoeVisionConfig`；`vllm/transformers_utils/configs/qwen3_5.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: Qwen3_5TextConfig, __init__, Qwen3_5VisionConfig, Qwen3_5Config，涉及 `Qwen3_5TextConfig, __init__, Qwen3_5VisionConfig`；`vllm/model_executor/models/qwen3_5.py` modified +8/-8 (16 lines); hunks: -31,14 +31,6; -87,6 +79,14；`vllm/model_executor/models/qwen3_5_mtp.py` modified +2/-4 (6 lines); hunks: -7,10 +7,6; -27,6 +23,8。
- 代码 diff 细节:
  - `vllm/transformers_utils/configs/qwen3_5_moe.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: Qwen3_5MoeTextConfig, __init__, Qwen3_5MoeVisionConfig, Qwen3_5MoeConfig
  - `vllm/transformers_utils/configs/qwen3_5.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: Qwen3_5TextConfig, __init__, Qwen3_5VisionConfig, Qwen3_5Config
  - `vllm/model_executor/models/qwen3_5.py` modified +8/-8 (16 lines); hunks: -31,14 +31,6; -87,6 +79,14
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +2/-4 (6 lines); hunks: -7,10 +7,6; -27,6 +23,8
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/configs/qwen3_5_moe.py
@@ -0,0 +1,201 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
+# All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
diff -- vllm/transformers_utils/configs/qwen3_5.py
@@ -0,0 +1,189 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
+# All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
diff -- vllm/model_executor/models/qwen3_5.py
@@ -31,14 +31,6 @@
```

- 已读文件:
  - runtime: `vllm/transformers_utils/configs/qwen3_5_moe.py` added +201/-0; `vllm/transformers_utils/configs/qwen3_5.py` added +189/-0; `vllm/model_executor/models/qwen3_5.py` modified +8/-8; `vllm/model_executor/models/qwen3_5_mtp.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/transformers_utils/config.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34554 - [Bugfix] Fix Qwen3.5 config loading

- 链接: https://github.com/vllm-project/vllm/pull/34554
- 状态/时间: merged / 2026-02-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34554 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；关联提交 `2f186635cbcb`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+18/-10，可读 patch 72 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix Qwen3.5 config loading」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；技术摘要: 覆盖「[Bugfix] Fix Qwen3.5 config loading」；主要实现面是 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/transformers_utils/configs/qwen3_5.py` modified +9/-5 (14 lines); hunks: -72,10 +72,6 @@ def __init__(; -111,6 +107,13 @@ def __init__(; symbols: __init__, Qwen3_5VisionConfig，涉及 `__init__, Qwen3_5VisionConfig`；`vllm/transformers_utils/configs/qwen3_5_moe.py` modified +9/-5 (14 lines); hunks: -79,10 +79,6 @@ def __init__(; -123,6 +119,13 @@ def __init__(; symbols: __init__, Qwen3_5MoeVisionConfig，涉及 `__init__, Qwen3_5MoeVisionConfig`。
- 代码 diff 细节:
  - `vllm/transformers_utils/configs/qwen3_5.py` modified +9/-5 (14 lines); hunks: -72,10 +72,6 @@ def __init__(; -111,6 +107,13 @@ def __init__(; symbols: __init__, Qwen3_5VisionConfig
  - `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +9/-5 (14 lines); hunks: -79,10 +79,6 @@ def __init__(; -123,6 +119,13 @@ def __init__(; symbols: __init__, Qwen3_5MoeVisionConfig
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/configs/qwen3_5.py
@@ -72,10 +72,6 @@ def __init__(
-        self.pad_token_id = pad_token_id
-        self.bos_token_id = bos_token_id
-        self.eos_token_id = eos_token_id
-        self.tie_word_embeddings = tie_word_embeddings
@@ -111,6 +107,13 @@ def __init__(
+        # Set these AFTER super().__init__() because transformers v4's
diff -- vllm/transformers_utils/configs/qwen3_5_moe.py
@@ -79,10 +79,6 @@ def __init__(
-        self.pad_token_id = pad_token_id
-        self.bos_token_id = bos_token_id
-        self.eos_token_id = eos_token_id
-        self.tie_word_embeddings = tie_word_embeddings
@@ -123,6 +119,13 @@ def __init__(
+        # Set these AFTER super().__init__() because transformers v4's
```

- 已读文件:
  - runtime: `vllm/transformers_utils/configs/qwen3_5.py` modified +9/-5; `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +9/-5
- 验证与风险: runtime 路径改动集中在 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34492 - [Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj

- 链接: https://github.com/vllm-project/vllm/pull/34492
- 状态/时间: merged / 2026-02-16
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34492 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `3bb4e4311c6d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+87/-182，可读 patch 404 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +32/-166 (198 lines); hunks: -30,36 +30,20; -73,11 +57,8; symbols: get_hf_config, Qwen3_5GatedDeltaNet, __init__, fix_query_key_value_ordering，涉及 `get_hf_config, Qwen3_5GatedDeltaNet, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +32/-166 (198 lines); hunks: -30,36 +30,20; -73,11 +57,8; symbols: get_hf_config, Qwen3_5GatedDeltaNet, __init__, fix_query_key_value_ordering
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -30,36 +30,20 @@
-from transformers.activations import ACT2FN
-    CacheConfig,
-    ModelConfig,
-    SpeculativeConfig,
-    get_current_vllm_config,
-    divide,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +32/-166
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/linear.py`, `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34604 - [Misc] fix qwen3.5 config

- 链接: https://github.com/vllm-project/vllm/pull/34604
- 状态/时间: merged / 2026-02-16
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34604 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；关联提交 `9521002f0ace`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+4/-4，可读 patch 26 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Misc] fix qwen3.5 config」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；技术摘要: 覆盖「[Misc] fix qwen3.5 config」；主要实现面是 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/transformers_utils/configs/qwen3_5.py` modified +2/-2 (4 lines); hunks: -68,10 +68,10 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/transformers_utils/configs/qwen3_5_moe.py` modified +2/-2 (4 lines); hunks: -75,10 +75,10 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/transformers_utils/configs/qwen3_5.py` modified +2/-2 (4 lines); hunks: -68,10 +68,10 @@ def __init__(; symbols: __init__
  - `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +2/-2 (4 lines); hunks: -75,10 +75,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/configs/qwen3_5.py
@@ -68,10 +68,10 @@ def __init__(
-        kwargs["ignore_keys_at_rope_validation"] = [
+        kwargs["ignore_keys_at_rope_validation"] = {
-        ]
+        }
diff -- vllm/transformers_utils/configs/qwen3_5_moe.py
@@ -75,10 +75,10 @@ def __init__(
-        kwargs["ignore_keys_at_rope_validation"] = [
+        kwargs["ignore_keys_at_rope_validation"] = {
-        ]
+        }
```

- 已读文件:
  - runtime: `vllm/transformers_utils/configs/qwen3_5.py` modified +2/-2; `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34610 - Revert "[Misc] fix qwen3.5 config"

- 链接: https://github.com/vllm-project/vllm/pull/34610
- 状态/时间: merged / 2026-02-16
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34610 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；关联提交 `b5475d053442`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+4/-4，可读 patch 26 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Revert "[Misc] fix qwen3.5 config"」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；技术摘要: 覆盖「Revert "[Misc] fix qwen3.5 config"」；主要实现面是 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/transformers_utils/configs/qwen3_5.py` modified +2/-2 (4 lines); hunks: -68,10 +68,10 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/transformers_utils/configs/qwen3_5_moe.py` modified +2/-2 (4 lines); hunks: -75,10 +75,10 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/transformers_utils/configs/qwen3_5.py` modified +2/-2 (4 lines); hunks: -68,10 +68,10 @@ def __init__(; symbols: __init__
  - `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +2/-2 (4 lines); hunks: -75,10 +75,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/transformers_utils/configs/qwen3_5.py
@@ -68,10 +68,10 @@ def __init__(
-        kwargs["ignore_keys_at_rope_validation"] = {
+        kwargs["ignore_keys_at_rope_validation"] = [
-        }
+        ]
diff -- vllm/transformers_utils/configs/qwen3_5_moe.py
@@ -75,10 +75,10 @@ def __init__(
-        kwargs["ignore_keys_at_rope_validation"] = {
+        kwargs["ignore_keys_at_rope_validation"] = [
-        }
+        ]
```

- 已读文件:
  - runtime: `vllm/transformers_utils/configs/qwen3_5.py` modified +2/-2; `vllm/transformers_utils/configs/qwen3_5_moe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/transformers_utils/configs/qwen3_5.py`, `vllm/transformers_utils/configs/qwen3_5_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34683 - Revert "[Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj"

- 链接: https://github.com/vllm-project/vllm/pull/34683
- 状态/时间: merged / 2026-02-17
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34683 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `1d65283e95f4`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+182/-87，可读 patch 402 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Revert "[Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj"」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「Revert "[Models] Fuse Qwen3.5 GDN's qkvz_proj and ba_proj"」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +166/-32 (198 lines); hunks: -30,20 +30,36; -57,8 +73,11; symbols: get_hf_config, Qwen3_5GatedDeltaNet, fix_query_key_value_ordering, __init__，涉及 `get_hf_config, Qwen3_5GatedDeltaNet, fix_query_key_value_ordering`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +166/-32 (198 lines); hunks: -30,20 +30,36; -57,8 +73,11; symbols: get_hf_config, Qwen3_5GatedDeltaNet, fix_query_key_value_ordering, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -30,20 +30,36 @@
+from transformers.activations import ACT2FN
+    CacheConfig,
+    ModelConfig,
+    SpeculativeConfig,
+    get_current_vllm_config,
+    divide,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +166/-32
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/linear.py`, `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34697 - [Bugfix] Redo Qwen3.5/Qwen3-Next GDN projector fusion

- 链接: https://github.com/vllm-project/vllm/pull/34697
- 状态/时间: merged / 2026-02-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34697 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `c0bd8b13da36`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+102/-192，可读 patch 477 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Redo Qwen3.5/Qwen3-Next GDN projector fusion」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Redo Qwen3.5/Qwen3-Next GDN projector fusion」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +43/-170 (213 lines); hunks: -30,36 +30,20; -73,11 +57,8; symbols: get_hf_config, Qwen3_5GatedDeltaNet, __init__, fix_query_key_value_ordering，涉及 `get_hf_config, Qwen3_5GatedDeltaNet, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +43/-170 (213 lines); hunks: -30,36 +30,20; -73,11 +57,8; symbols: get_hf_config, Qwen3_5GatedDeltaNet, __init__, fix_query_key_value_ordering
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -30,36 +30,20 @@
-from transformers.activations import ACT2FN
-    CacheConfig,
-    ModelConfig,
-    SpeculativeConfig,
-    get_current_vllm_config,
-    divide,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +43/-170
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/linear.py`, `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34723 - [Bugfix] Fix prefix creation for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/34723
- 状态/时间: merged / 2026-02-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34723 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `909b14719725`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+6/-5，可读 patch 32 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix prefix creation for Qwen3.5」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Fix prefix creation for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +6/-5 (11 lines); hunks: -542,9 +542,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -620,7 +621,7 @@ def get_expert_mapping(self) -> list[tuple[str, str, int, st...; symbols: __init__, get_expert_mapping, Qwen3_5ForConditionalGeneration，涉及 `__init__, get_expert_mapping, Qwen3_5ForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +6/-5 (11 lines); hunks: -542,9 +542,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -620,7 +621,7 @@ def get_expert_mapping(self) -> list[tuple[str, str, int, st...; symbols: __init__, get_expert_mapping, Qwen3_5ForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -542,9 +542,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.model = Qwen3_5Model(
-            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
-        )
+        # Deal with the case where the prefix is already "language_model" since
+        # Qwen/Qwen3.5-397B-A17B has naming like: model.language_model.layers.0
+        model_prefix = prefix if "model" in prefix else "model"
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +6/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34719 - [Bugfix] Qwen3.5 kv-scale weight remapping

- 链接: https://github.com/vllm-project/vllm/pull/34719
- 状态/时间: merged / 2026-02-19
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/34719 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `6fff24f30fe2`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+7/-0，可读 patch 21 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Qwen3.5 kv-scale weight remapping」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Qwen3.5 kv-scale weight remapping」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +7/-0 (7 lines); hunks: -57,6 +57,7; -397,6 +398,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +7/-0 (7 lines); hunks: -57,6 +57,7; -397,6 +398,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -57,6 +57,7 @@
+    maybe_remap_kv_scale_name,
@@ -397,6 +398,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+            # Remapping the name of FP8 kv-scale.
+            if name.endswith("scale"):
+                name = maybe_remap_kv_scale_name(name, params_dict)
+                if name is None:
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +7/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35581 - Fix Qwen3_5MTP packed_modules_mapping for gate_up_proj

- 链接: https://github.com/vllm-project/vllm/pull/35581
- 状态/时间: merged / 2026-02-28
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35581 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5_mtp.py`；关联提交 `63d7972f13d1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix Qwen3_5MTP packed_modules_mapping for gate_up_proj」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5_mtp.py`；技术摘要: 覆盖「Fix Qwen3_5MTP packed_modules_mapping for gate_up_proj」；主要实现面是 `vllm/model_executor/models/qwen3_5_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5_mtp.py` modified +1/-1 (2 lines); hunks: -339,7 +339,7 @@ class Qwen3_5MTP(nn.Module, SupportsMultiModal):; symbols: Qwen3_5MTP, __init__，涉及 `Qwen3_5MTP, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +1/-1 (2 lines); hunks: -339,7 +339,7 @@ class Qwen3_5MTP(nn.Module, SupportsMultiModal):; symbols: Qwen3_5MTP, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -339,7 +339,7 @@ class Qwen3_5MTP(nn.Module, SupportsMultiModal):
-        "gate_up_proj": ["up_proj", "down_proj"],
+        "gate_up_proj": ["gate_proj", "up_proj"],
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5_mtp.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35617 - [Bugfix][Model] Fix Qwen3.5/Qwen3Next ignoring --dtype flag on older GPUs

- 链接: https://github.com/vllm-project/vllm/pull/35617
- 状态/时间: merged / 2026-03-01
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/35617 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `afd089f231d7`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+0/-5，可读 patch 40 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][Model] Fix Qwen3.5/Qwen3Next ignoring --dtype flag on older GPUs」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix][Model] Fix Qwen3.5/Qwen3Next ignoring --dtype flag on older GPUs」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +0/-2 (2 lines); hunks: -274,15 +274,13 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +0/-2 (2 lines); hunks: -274,15 +274,13 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -274,15 +274,13 @@ def __init__(
-                    dtype=config.dtype,
-                    dtype=config.dtype,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36658 - Add: Eagle3 support for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/36658
- 状态/时间: merged / 2026-03-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/36658 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `9d07a3d6e472`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+25/-2，可读 patch 83 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add: Eagle3 support for Qwen3.5」；模型线: Qwen3.5；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「Add: Eagle3 support for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +11/-0 (11 lines); hunks: -75,6 +75,7; -353,6 +354,8 @@ def get_layer(prefix: str):; symbols: get_layer, load_fused_expert_weights, load_weights, Qwen3_5ForCausalLMBase，涉及 `get_layer, load_fused_expert_weights, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +11/-0 (11 lines); hunks: -75,6 +75,7; -353,6 +354,8 @@ def get_layer(prefix: str):; symbols: get_layer, load_fused_expert_weights, load_weights, Qwen3_5ForCausalLMBase
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -75,6 +75,7 @@
+    SupportsEagle3,
@@ -353,6 +354,8 @@ def get_layer(prefix: str):
+        self.aux_hidden_state_layers: tuple[int, ...] = ()
@@ -536,6 +539,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+    SupportsEagle3,
@@ -592,6 +596,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +11/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36887 - [Model] Add ColQwen3.5 4.5B support

- 链接: https://github.com/vllm-project/vllm/pull/36887
- 状态/时间: merged / 2026-03-17
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/36887 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/pooling/score/colqwen3_5_rerank_online.py`, `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/colqwen3_5.py`；关联提交 `c0745a851a4f`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+579/-0，可读 patch 619 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Add ColQwen3.5 4.5B support」；模型线: Qwen3.5；类别: 文档/测试/CI；主要 diff: `vllm/model_executor/models/colqwen3_5.py`, `tests/models/multimodal/pooling/test_colqwen3_5.py`, `examples/pooling/score/colqwen3_5_rerank_online.py`；技术摘要: 覆盖「[Model] Add ColQwen3.5 4.5B support」；主要实现面是 `vllm/model_executor/models/colqwen3_5.py`, `tests/models/multimodal/pooling/test_colqwen3_5.py`, `examples/pooling/score/colqwen3_5_rerank_online.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/colqwen3_5.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: ColQwen3_5ProcessingInfo, get_hf_config, get_hf_processor, _supports_video，涉及 `ColQwen3_5ProcessingInfo, get_hf_config, get_hf_processor`；`tests/models/multimodal/pooling/test_colqwen3_5.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _run_token_embed_test, _run_late_interaction_test, _run_relevance_test, test_colqwen3_5_token_embed，涉及 `_run_token_embed_test, _run_late_interaction_test, _run_relevance_test`；`examples/pooling/score/colqwen3_5_rerank_online.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: rerank_text, score_text, score_text_top_n, main，涉及 `rerank_text, score_text, score_text_top_n`。
- 代码 diff 细节:
  - `vllm/model_executor/models/colqwen3_5.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: ColQwen3_5ProcessingInfo, get_hf_config, get_hf_processor, _supports_video
  - `tests/models/multimodal/pooling/test_colqwen3_5.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _run_token_embed_test, _run_late_interaction_test, _run_relevance_test, test_colqwen3_5_token_embed
  - `examples/pooling/score/colqwen3_5_rerank_online.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: rerank_text, score_text, score_text_top_n, main
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/colqwen3_5.py
@@ -0,0 +1,246 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""
+ColQwen3.5 late interaction model for multi-modal retrieval and reranking.
+ColQwen3.5 extends Qwen3.5 with a ColBERT-style late interaction head,
+producing per-token embeddings for both text and image inputs. It uses
diff -- tests/models/multimodal/pooling/test_colqwen3_5.py
@@ -0,0 +1,154 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for ColQwen3.5 late interaction model for multi-modal retrieval.
+ColQwen3.5 is a multi-vector retrieval model based on Qwen3.5 backbone with
+ColBERT-style late interaction scoring (MaxSim). It produces per-token
+embeddings for both text and image inputs.
diff -- examples/pooling/score/colqwen3_5_rerank_online.py
@@ -0,0 +1,130 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/colqwen3_5.py` added +246/-0
  - tests: `tests/models/multimodal/pooling/test_colqwen3_5.py` added +154/-0
  - docs: `examples/pooling/score/colqwen3_5_rerank_online.py` added +130/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/pooling/test_colqwen3_5.py`, `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37448 - Fix AttributeError in Qwen3.5 GDN layers with quantized models

- 链接: https://github.com/vllm-project/vllm/pull/37448
- 状态/时间: merged / 2026-03-19
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37448 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `4120a05ff1d0`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+4/-4，可读 patch 22 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix AttributeError in Qwen3.5 GDN layers with quantized models」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「Fix AttributeError in Qwen3.5 GDN layers with quantized models」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -182,8 +182,8 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -182,8 +182,8 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -182,8 +182,8 @@ def forward(
-            self.in_proj_qkvz.weight.shape[0],
-            self.in_proj_ba.weight.shape[0],
+            sum(self.in_proj_qkvz.output_sizes) // self.tp_size,
+            sum(self.in_proj_ba.output_sizes) // self.tp_size,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36976 - [Bugfix][LoRA] Fix Qwen35 LoRA

- 链接: https://github.com/vllm-project/vllm/pull/36976
- 状态/时间: merged / 2026-03-20
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/36976 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `8fbe3f303fbf`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+257/-46，可读 patch 464 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][LoRA] Fix Qwen35 LoRA」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix][LoRA] Fix Qwen35 LoRA」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +100/-23 (123 lines); hunks: -32,17 +32,18; -130,6 +131,40 @@ def fix_query_key_value_ordering(; symbols: fix_query_key_value_ordering, __init__, create_qkvz_proj, forward，涉及 `fix_query_key_value_ordering, __init__, create_qkvz_proj`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +100/-23 (123 lines); hunks: -32,17 +32,18; -130,6 +131,40 @@ def fix_query_key_value_ordering(; symbols: fix_query_key_value_ordering, __init__, create_qkvz_proj, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -32,17 +32,18 @@
-from vllm.config import (
-    VllmConfig,
-)
+from vllm.config import VllmConfig
-from vllm.model_executor.layers.linear import MergedColumnParallelLinear
+from vllm.model_executor.layers.linear import (
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +100/-23
- 验证与风险: diff 自带测试面 `tests/lora/conftest.py`, `tests/lora/test_qwen35_densemoel_lora.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37816 - [CI/Build][LoRA] Update Qwen35 LoRA testing

- 链接: https://github.com/vllm-project/vllm/pull/37816
- 状态/时间: merged / 2026-03-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37816 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/lora/test_qwen35_densemodel_lora.py`；关联提交 `1f0d21064137`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+369/-135，可读 patch 529 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI/Build][LoRA] Update Qwen35 LoRA testing」；模型线: Qwen3.5；类别: 文档/测试/CI；主要 diff: `tests/lora/test_qwen35_densemodel_lora.py`；技术摘要: 覆盖「[CI/Build][LoRA] Update Qwen35 LoRA testing」；主要实现面是 `tests/lora/test_qwen35_densemodel_lora.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/lora/test_qwen35_densemodel_lora.py` added +361/-0 (361 lines); hunks: -0,0 +1,361; symbols: _assert_exact_outputs, _assert_prefix_outputs, _run_text_lora_sample, _run_vl_lora_sample，涉及 `_assert_exact_outputs, _assert_prefix_outputs, _run_text_lora_sample`。
- 代码 diff 细节:
  - `tests/lora/test_qwen35_densemodel_lora.py` added +361/-0 (361 lines); hunks: -0,0 +1,361; symbols: _assert_exact_outputs, _assert_prefix_outputs, _run_text_lora_sample, _run_vl_lora_sample
- 关键代码摘录:

```diff
diff -- tests/lora/test_qwen35_densemodel_lora.py
@@ -0,0 +1,361 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from transformers import AutoTokenizer
+import vllm
+import vllm.config
+from vllm.assets.image import ImageAsset
```

- 已读文件:
  - tests: `tests/lora/test_qwen35_densemodel_lora.py` added +361/-0
- 验证与风险: diff 自带测试面 `tests/lora/conftest.py`, `tests/lora/test_qwen35_densemodel_lora.py`, `tests/lora/test_qwen35_densemoel_lora.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38083 - [Bugfix] Fix DeepGemm E8M0 accuracy degradation for Qwen3.5 FP8 on Blackwell

- 链接: https://github.com/vllm-project/vllm/pull/38083
- 状态/时间: merged / 2026-03-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38083 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`, `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt`；关联提交 `52069012fe53`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 10 个文件，+69/-11，可读 patch 177 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix DeepGemm E8M0 accuracy degradation for Qwen3.5 FP8 on Blackwell」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml`；技术摘要: 覆盖「[Bugfix] Fix DeepGemm E8M0 accuracy degradation for Qwen3.5 FP8 on Blackwell」；主要实现面是 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` added +9/-0 (9 lines); hunks: -0,0 +1,9；`tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +2/-1 (3 lines); hunks: -1,5 +1,6；`tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml` modified +2/-1 (3 lines); hunks: -1,5 +1,6；`tests/evals/gsm8k/configs/models-qwen35-blackwell.txt` modified +2/-0 (2 lines); hunks: -1 +1,3。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` added +9/-0 (9 lines); hunks: -0,0 +1,9
  - `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +2/-1 (3 lines); hunks: -1,5 +1,6
  - `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml` modified +2/-1 (3 lines); hunks: -1,5 +1,6
  - `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt` modified +2/-0 (2 lines); hunks: -1 +1,3
  - `vllm/model_executor/layers/quantization/fp8.py` modified +7/-2 (9 lines); hunks: -129,6 +129,7 @@ def __init__(; -276,7 +277,10 @@ def __init__(self, quant_config: Fp8Config):; symbols: __init__, get_name, create_weights
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml
@@ -0,0 +1,9 @@
+model_name: "nvidia/Qwen3.5-397B-A17B-NVFP4"
+accuracy_threshold: 0.88
+tolerance: 0.03
+num_questions: 1319
+num_fewshot: 5
+server_args: >-
diff -- tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml
@@ -1,5 +1,6 @@
-accuracy_threshold: 0.86
+accuracy_threshold: 0.84
+tolerance: 0.03
diff -- tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml
@@ -1,5 +1,6 @@
-accuracy_threshold: 0.86
+accuracy_threshold: 0.79
+tolerance: 0.03
```

- 已读文件:
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` added +9/-0; `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +2/-1; `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml` modified +2/-1; `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt` modified +2/-0
  - runtime: `vllm/model_executor/layers/quantization/fp8.py` modified +7/-2; `vllm/model_executor/layers/quantization/utils/fp8_utils.py` modified +5/-1; `vllm/model_executor/layers/quantization/input_quant_fp8.py` modified +1/-0; `vllm/config/vllm.py` modified +19/-0
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-FP8-DEP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`, `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38155 - [ROCm][CI] Add LM Eval Qwen3.5 Models test for MI355

- 链接: https://github.com/vllm-project/vllm/pull/38155
- 状态/时间: merged / 2026-03-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38155 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`；关联提交 `9c3ae04bfe65`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+25/-0，可读 patch 30 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[ROCm][CI] Add LM Eval Qwen3.5 Models test for MI355」；模型线: Qwen3.5；类别: 文档/测试/CI；主要 diff: `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`；技术摘要: 覆盖「[ROCm][CI] Add LM Eval Qwen3.5 Models test for MI355」；主要实现面是 `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` added +1/-0 (1 lines); hunks: -0,0 +1。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` added +1/-0 (1 lines); hunks: -0,0 +1
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/models-qwen35-mi355.txt
@@ -0,0 +1 @@
+Qwen3.5-35B-A3B-DEP2.yaml
```

- 已读文件:
  - tests: `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` added +1/-0
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37975 - [Model] Extract GatedDeltaNetAttention into shared layer for Qwen3Next and Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/37975
- 状态/时间: merged / 2026-03-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37975 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `a8eab8f30dda`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+1053/-1126，可读 patch 2304 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Extract GatedDeltaNetAttention into shared layer for Qwen3Next and Qwen3.5」；模型线: Qwen3.5；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Model] Extract GatedDeltaNetAttention into shared layer for Qwen3Next and Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +4/-151 (155 lines); hunks: -28,7 +28,6; -40,18 +39,14; symbols: get_hf_config, Qwen3_5GatedDeltaNet, fix_query_key_value_ordering, __init__，涉及 `get_hf_config, Qwen3_5GatedDeltaNet, fix_query_key_value_ordering`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +4/-151 (155 lines); hunks: -28,7 +28,6; -40,18 +39,14; symbols: get_hf_config, Qwen3_5GatedDeltaNet, fix_query_key_value_ordering, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -28,7 +28,6 @@
-from einops import rearrange
@@ -40,18 +39,14 @@
-from vllm.model_executor.layers.linear import (
-    ColumnParallelLinear,
-    MergedColumnParallelLinear,
-)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +4/-151
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/layers/mamba/gdn_linear_attn.py`, `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38632 - [CI] fix LM Eval Qwen3.5 Models (B200)

- 链接: https://github.com/vllm-project/vllm/pull/38632
- 状态/时间: merged / 2026-03-31
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38632 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`；关联提交 `ea7bfde6e40d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 5 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] fix LM Eval Qwen3.5 Models (B200)」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`；技术摘要: 覆盖「[CI] fix LM Eval Qwen3.5 Models (B200)」；主要实现面是 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` modified +1/-0 (1 lines); hunks: -7,3 +7,4 @@ server_args: >-。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` modified +1/-0 (1 lines); hunks: -7,3 +7,4 @@ server_args: >-
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml
@@ -7,3 +7,4 @@ server_args: >-
+  --max-num-seqs 512
```

- 已读文件:
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` modified +1/-0
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38650 - [Bugfix] Enable MTP for the official Qwen3.5 NVFP4 checkpoint

- 链接: https://github.com/vllm-project/vllm/pull/38650
- 状态/时间: closed / 2026-04-02
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+25/-9，可读补丁 70 行。

- `vllm/model_executor/models/qwen3_5_mtp.py` modified +25/-9 (34 lines); hunks: -15,6 +15,7; -43,6 +44,15; symbols: _get_qwen3_5_mtp_quant_config, __init__

```diff
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -15,6 +15,7 @@
+from vllm.model_executor.layers.quantization import QuantizationConfig
@@ -43,6 +44,15 @@
+def _get_qwen3_5_mtp_quant_config(
+    quant_config: QuantizationConfig | None,
+) -> QuantizationConfig | None:
+    # Qwen3.5 NVFP4 checkpoints keep the entire MTP branch in bf16 weights.
```

### PR #38664 - [CI][ROCm] Add Qwen3.5-35B-A3B-MXFP4 model eval into CI

- 链接: https://github.com/vllm-project/vllm/pull/38664
- 状态/时间: merged / 2026-04-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38664 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`；关联提交 `201d2ea5bfb9`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+9/-0，可读 patch 12 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI][ROCm] Add Qwen3.5-35B-A3B-MXFP4 model eval into CI」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`；技术摘要: 覆盖「[CI][ROCm] Add Qwen3.5-35B-A3B-MXFP4 model eval into CI」；主要实现面是 `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` modified +1/-0 (1 lines); hunks: -1 +1,2。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` modified +1/-0 (1 lines); hunks: -1 +1,2
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/models-qwen35-mi355.txt
@@ -1 +1,2 @@
+Qwen3.5-35B-A3B-MXFP4-TP2.yaml
```

- 已读文件:
  - tests: `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` modified +1/-0
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-TP2.yaml`, `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38832 - [Bugfix] Fix NVFP4+MTP crash: force unquantized mtp.fc for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/38832
- 状态/时间: merged / 2026-04-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38832 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5_mtp.py`；关联提交 `771913e4a024`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+10/-1，可读 patch 24 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fix NVFP4+MTP crash: force unquantized mtp.fc for Qwen3.5」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5_mtp.py`；技术摘要: 覆盖「[Bugfix] Fix NVFP4+MTP crash: force unquantized mtp.fc for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5_mtp.py` modified +10/-1 (11 lines); hunks: -75,13 +75,22 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +10/-1 (11 lines); hunks: -75,13 +75,22 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -75,13 +75,22 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        # Workaround: mtp.fc is stored as BF16 in NVFP4 checkpoints but is
+        # missing from hf_quant_config.json exclude_modules. Force unquantized.
+        # Ref: https://github.com/vllm-project/vllm/pull/38650
+        # Ref: https://github.com/NVIDIA/Model-Optimizer/pull/1124
+        fc_quant = (
+            None
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5_mtp.py` modified +10/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38927 - [Bugfix][LoRA] Fix missing in_proj_z in Qwen3_5ForConditionalGenerati…

- 链接: https://github.com/vllm-project/vllm/pull/38927
- 状态/时间: merged / 2026-04-03
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/38927 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `81994e1d0ea6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix][LoRA] Fix missing in_proj_z in Qwen3_5ForConditionalGenerati…」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix][LoRA] Fix missing in_proj_z in Qwen3_5ForConditionalGenerati…」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -620,6 +620,7 @@ def update_packed_mapping(self, enable_lora: bool):; symbols: update_packed_mapping, embed_input_ids，涉及 `update_packed_mapping, embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -620,6 +620,7 @@ def update_packed_mapping(self, enable_lora: bool):; symbols: update_packed_mapping, embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -620,6 +620,7 @@ def update_packed_mapping(self, enable_lora: bool):
+            self.packed_modules_mapping["in_proj_z"] = ["in_proj_z"]
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37114 - [Bugfix] LoRA: extend expert base_layer loading to Qwen3.5 and Step3.x

- 链接: https://github.com/vllm-project/vllm/pull/37114
- 状态/时间: merged / 2026-04-21
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37114 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`；关联提交 `908a713488db`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+34/-16，可读 patch 104 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] LoRA: extend expert base_layer loading to Qwen3.5 and Step3.x」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`；技术摘要: 覆盖「[Bugfix] LoRA: extend expert base_layer loading to Qwen3.5 and Step3.x」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +5/-2 (7 lines); hunks: -306,9 +306,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights，涉及 `load_weights`；`vllm/model_executor/models/qwen3_5_mtp.py` modified +5/-2 (7 lines); hunks: -207,9 +207,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +5/-2 (7 lines); hunks: -306,9 +306,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +5/-2 (7 lines); hunks: -207,9 +207,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -306,9 +306,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+        base_layer = (
+            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
+        )
-            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
-            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
+            (f"experts.{base_layer}w13_weight", "experts.gate_up_proj", 0, "w1"),
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -207,9 +207,12 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+        base_layer = (
+            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
+        )
-            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
-            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
+            (f"experts.{base_layer}w13_weight", "experts.gate_up_proj", 0, "w1"),
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +5/-2; `vllm/model_executor/models/qwen3_5_mtp.py` modified +5/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37912 - [Bugfix] Fuse Qwen3.5 in_qkvz_proj forwarding with LoRA enabled

- 链接: https://github.com/vllm-project/vllm/pull/37912
- 状态/时间: merged / 2026-05-10
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/37912 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `48698b1b9b30`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+84/-111，可读 patch 341 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Fuse Qwen3.5 in_qkvz_proj forwarding with LoRA enabled」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Bugfix] Fuse Qwen3.5 in_qkvz_proj forwarding with LoRA enabled」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +4/-43 (47 lines); hunks: -138,7 +138,6 @@ def __init__(; -217,7 +216,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_fused_expert_weights, load_weights，涉及 `__init__, load_fused_expert_weights, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +4/-43 (47 lines); hunks: -138,7 +138,6 @@ def __init__(; -217,7 +216,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_fused_expert_weights, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -138,7 +138,6 @@ def __init__(
-                create_in_proj_qkvz=vllm_config.lora_config is None,
@@ -217,7 +216,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.enable_lora = vllm_config.lora_config is not None
@@ -276,6 +274,9 @@ def load_fused_expert_weights(
+            # GDN
+            ("in_proj_qkvz", "in_proj_qkv", (0, 1, 2)),
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +4/-43
- 验证与风险: runtime 路径改动集中在 `vllm/lora/layers/column_parallel_linear.py`, `vllm/lora/model_manager.py`, `vllm/model_executor/layers/mamba/gdn_linear_attn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42151 - [MM][Perf][CG] Support ViT full CUDA graph for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/42151
- 状态/时间: merged / 2026-05-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `92def124bcb7`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+112/-5，可读 patch 187 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MM][Perf][CG] Support ViT full CUDA graph for Qwen3.5」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[MM][Perf][CG] Support ViT full CUDA graph for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +2/-0 (2 lines); hunks: -565,6 +565,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -778,6 +779,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +2/-0 (2 lines); hunks: -565,6 +565,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -778,6 +779,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -565,6 +565,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self.model_config = vllm_config.model_config
@@ -778,6 +779,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self.model_config = vllm_config.model_config
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/generation/test_vit_cudagraph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42521 - [Fix] Weight loading for qwen3_5 using runai_streamer

- 链接: https://github.com/vllm-project/vllm/pull/42521
- 状态/时间: merged / 2026-05-14
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42521 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `ca60a4e84f9a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 11 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Fix] Weight loading for qwen3_5 using runai_streamer」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Fix] Weight loading for qwen3_5 using runai_streamer」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -262,8 +262,8 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights，涉及 `load_fused_expert_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -262,8 +262,8 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -262,8 +262,8 @@ def load_fused_expert_weights(
-                shard_id,
-                expert_id,
+                shard_id=shard_id,
+                expert_id=expert_id,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42716 - Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer

- 链接: https://github.com/vllm-project/vllm/pull/42716
- 状态/时间: merged / 2026-05-17
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42716 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5_mtp.py`；关联提交 `a94189295b8b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+4/-4，可读 patch 22 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5_mtp.py`；技术摘要: 覆盖「Fix Weight loading for Qwen3.5-MTP and Qwen3-VL using runai_streamer」；主要实现面是 `vllm/model_executor/models/qwen3_5_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5_mtp.py` modified +2/-2 (4 lines); hunks: -175,8 +175,8 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights，涉及 `load_fused_expert_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +2/-2 (4 lines); hunks: -175,8 +175,8 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -175,8 +175,8 @@ def load_fused_expert_weights(
-                shard_id,
-                expert_id,
+                shard_id=shard_id,
+                expert_id=expert_id,
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5_mtp.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/model_executor/models/qwen3_vl_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41436 - [ROCm][Quantization][3/N] Refactor quark_moe w4a4 w/ oracle

- 链接: https://github.com/vllm-project/vllm/pull/41436
- 状态/时间: merged / 2026-05-18
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/41436 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+224/-158，可读 patch 564 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[ROCm][Quantization][3/N] Refactor quark_moe w4a4 w/ oracle」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `vllm/model_executor/layers/quantization/quark/quark_moe.py`, `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`, `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py`；技术摘要: 覆盖「[ROCm][Quantization][3/N] Refactor quark_moe w4a4 w/ oracle」；主要实现面是 `vllm/model_executor/layers/quantization/quark/quark_moe.py`, `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`, `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/layers/quantization/quark/quark_moe.py` modified +26/-151 (177 lines); hunks: -55,6 +55,7; -1040,6 +1041,11 @@ def __init__(; symbols: __init__, maybe_roundup_sizes, create_weights, process_weights_after_loading，涉及 `__init__, maybe_roundup_sizes, create_weights`；`vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` modified +76/-2 (78 lines); hunks: -31,6 +31,7; -74,6 +75,7 @@ class Mxfp4MoeBackend(Enum):; symbols: Mxfp4MoeBackend, backend_to_kernel_cls, map_mxfp4_backend, _get_priority_backends_for_gpt_oss，涉及 `Mxfp4MoeBackend, backend_to_kernel_cls, map_mxfp4_backend`；`vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` modified +17/-0 (17 lines); hunks: -26,6 +26,7; -377,6 +378,21 @@ def expects_unquantized_inputs(self) -> bool:; symbols: expects_unquantized_inputs, activation_format, is_supported_config, _supports_current_device，涉及 `expects_unquantized_inputs, activation_format, is_supported_config`；`tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` added +12/-0 (12 lines); hunks: -0,0 +1,12。
- 代码 diff 细节:
  - `vllm/model_executor/layers/quantization/quark/quark_moe.py` modified +26/-151 (177 lines); hunks: -55,6 +55,7; -1040,6 +1041,11 @@ def __init__(; symbols: __init__, maybe_roundup_sizes, create_weights, process_weights_after_loading
  - `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` modified +76/-2 (78 lines); hunks: -31,6 +31,7; -74,6 +75,7 @@ class Mxfp4MoeBackend(Enum):; symbols: Mxfp4MoeBackend, backend_to_kernel_cls, map_mxfp4_backend, _get_priority_backends_for_gpt_oss
  - `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` modified +17/-0 (17 lines); hunks: -26,6 +26,7; -377,6 +378,21 @@ def expects_unquantized_inputs(self) -> bool:; symbols: expects_unquantized_inputs, activation_format, is_supported_config, _supports_current_device
  - `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` added +12/-0 (12 lines); hunks: -0,0 +1,12
  - `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-EMU-TP2.yaml` renamed +3/-1 (4 lines); hunks: -1,8 +1,10
- 关键代码摘录:

```diff
diff -- vllm/model_executor/layers/quantization/quark/quark_moe.py
@@ -55,6 +55,7 @@
+    kMxfp4Dynamic,
@@ -1040,6 +1041,11 @@ def __init__(
+        elif self.ocp_mx_scheme == "w_mxfp4_a_mxfp4":
+            # W4A4: MXFP4 weights + MXFP4 activations
+            self.mxfp4_backend, self.experts_cls = select_mxfp4_moe_backend(
+                moe, activation_key=kMxfp4Dynamic
diff -- vllm/model_executor/layers/fused_moe/oracle/mxfp4.py
@@ -31,6 +31,7 @@
+    kMxfp4Dynamic,
@@ -74,6 +75,7 @@ class Mxfp4MoeBackend(Enum):
+    AITER_MXFP4_MXFP4 = "AITER_MXFP4_MXFP4"  # W4A4: CK kernel
@@ -89,6 +91,7 @@ class Mxfp4MoeBackend(Enum):
+    Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
@@ -193,6 +196,13 @@ def backend_to_kernel_cls(
diff -- vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py
@@ -26,6 +26,7 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/layers/quantization/quark/quark_moe.py` modified +26/-151; `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` modified +76/-2; `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` modified +17/-0
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` added +12/-0; `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-EMU-TP2.yaml` renamed +3/-1; `tests/evals/gsm8k/configs/models-mi3xx.txt` modified +2/-1; `tests/evals/gsm8k/configs/models-qwen35-mi355.txt` modified +2/-1; `tests/quantization/test_gfx950_moe.py` modified +86/-2
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-EMU-TP2.yaml`, `tests/evals/gsm8k/configs/models-mi3xx.txt`, `tests/evals/gsm8k/configs/models-qwen35-mi355.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41126 - [Attention] Mamba attention module refactor

- 链接: https://github.com/vllm-project/vllm/pull/41126
- 状态/时间: merged / 2026-05-22
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/41126 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 10 个文件，+765/-774，可读 patch 1913 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Attention] Mamba attention module refactor」；模型线: Qwen3.5；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/olmo_hybrid.py`, `vllm/model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py`, `vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py`；技术摘要: 覆盖「[Attention] Mamba attention module refactor」；主要实现面是 `vllm/model_executor/models/olmo_hybrid.py`, `vllm/model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py`, `vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/olmo_hybrid.py` modified +6/-645 (651 lines); hunks: -26,73 +26,47; -107,502 +81,6; symbols: _make_fused_conv1d_weight_loader, weight_loader, OlmoHybridGatedDeltaNet, mamba_type，涉及 `_make_fused_conv1d_weight_loader, weight_loader, OlmoHybridGatedDeltaNet`；`vllm/model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py` added +634/-0 (634 lines); hunks: -0,0 +1,634; symbols: OlmoHybridGatedDeltaNetAttention, get_state_shape, __init__, rearrange_mixed_qkv，涉及 `OlmoHybridGatedDeltaNetAttention, get_state_shape, __init__`；`vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` renamed +26/-45 (71 lines); hunks: -5,39 +5,37; -83,11 +81,8 @@ def kda_attention_fake(; symbols: kda_attention_fake, KimiDeltaAttention, mamba_type, KimiGatedDeltaNetAttention，涉及 `kda_attention_fake, KimiDeltaAttention, mamba_type`；`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` renamed +19/-52 (71 lines); hunks: -5,7 +5,6; -15,8 +14,6; symbols: forward_native, GatedDeltaNetAttention, mamba_type, get_state_dtype，涉及 `forward_native, GatedDeltaNetAttention, mamba_type`。
- 代码 diff 细节:
  - `vllm/model_executor/models/olmo_hybrid.py` modified +6/-645 (651 lines); hunks: -26,73 +26,47; -107,502 +81,6; symbols: _make_fused_conv1d_weight_loader, weight_loader, OlmoHybridGatedDeltaNet, mamba_type
  - `vllm/model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py` added +634/-0 (634 lines); hunks: -0,0 +1,634; symbols: OlmoHybridGatedDeltaNetAttention, get_state_shape, __init__, rearrange_mixed_qkv
  - `vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` renamed +26/-45 (71 lines); hunks: -5,39 +5,37; -83,11 +81,8 @@ def kda_attention_fake(; symbols: kda_attention_fake, KimiDeltaAttention, mamba_type, KimiGatedDeltaNetAttention
  - `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` renamed +19/-52 (71 lines); hunks: -5,7 +5,6; -15,8 +14,6; symbols: forward_native, GatedDeltaNetAttention, mamba_type, get_state_dtype
  - `vllm/model_executor/layers/mamba/gdn/base.py` added +58/-0 (58 lines); hunks: -0,0 +1,58; symbols: GatedDeltaNetAttention, for, __init__, mamba_type
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/olmo_hybrid.py
@@ -26,73 +26,47 @@
-from einops import rearrange
-from transformers.activations import ACT2FN
-    CacheConfig,
-    ModelConfig,
-    SpeculativeConfig,
-    get_current_vllm_config,
diff -- vllm/model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py
@@ -0,0 +1,634 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import torch
+from einops import rearrange
+from torch import nn
+from vllm.config import (
diff -- vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py
@@ -5,39 +5,37 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/olmo_hybrid.py` modified +6/-645; `vllm/model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py` added +634/-0; `vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` renamed +26/-45; `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` renamed +19/-52; `vllm/model_executor/layers/mamba/gdn/base.py` added +58/-0; `vllm/model_executor/models/kimi_linear.py` modified +13/-27
- 验证与风险: runtime 路径改动集中在 `vllm/config/compilation.py`, `vllm/model_executor/layers/mamba/gdn/__init__.py`, `vllm/model_executor/layers/mamba/gdn/base.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42124 - Add LM head quantization support for ModelOpt

- 链接: https://github.com/vllm-project/vllm/pull/42124
- 状态/时间: merged / 2026-05-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/42124 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+220/-5，可读 patch 315 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add LM head quantization support for ModelOpt」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `tests/model_executor/test_qwen3_5_quantization.py`, `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/model_executor/layers/quantization/modelopt.py`；技术摘要: 覆盖「Add LM head quantization support for ModelOpt」；主要实现面是 `tests/model_executor/test_qwen3_5_quantization.py`, `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/model_executor/layers/quantization/modelopt.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/model_executor/test_qwen3_5_quantization.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: test_qwen3_5_lm_head_receives_quant_config, test_qwen3_5_mtp_lm_head_receives_quant_config，涉及 `test_qwen3_5_lm_head_receives_quant_config, test_qwen3_5_mtp_lm_head_receives_quant_config`；`tests/model_executor/test_nemotron_h_quantization.py` added +34/-0 (34 lines); hunks: -0,0 +1,34; symbols: test_nemotron_h_lm_head_receives_quant_config，涉及 `test_nemotron_h_lm_head_receives_quant_config`；`vllm/model_executor/layers/quantization/modelopt.py` modified +5/-4 (9 lines); hunks: -85,6 +85,7; -187,7 +188,7 @@ def get_quant_method(; symbols: get_quant_method，涉及 `get_quant_method`；`vllm/model_executor/layers/vocab_parallel_embedding.py` modified +7/-0 (7 lines); hunks: -290,6 +290,7 @@ def __init__(; -438,6 +439,12 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: __init__, weight_loader，涉及 `__init__, weight_loader`。
- 代码 diff 细节:
  - `tests/model_executor/test_qwen3_5_quantization.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: test_qwen3_5_lm_head_receives_quant_config, test_qwen3_5_mtp_lm_head_receives_quant_config
  - `tests/model_executor/test_nemotron_h_quantization.py` added +34/-0 (34 lines); hunks: -0,0 +1,34; symbols: test_nemotron_h_lm_head_receives_quant_config
  - `vllm/model_executor/layers/quantization/modelopt.py` modified +5/-4 (9 lines); hunks: -85,6 +85,7; -187,7 +188,7 @@ def get_quant_method(; symbols: get_quant_method
  - `vllm/model_executor/layers/vocab_parallel_embedding.py` modified +7/-0 (7 lines); hunks: -290,6 +290,7 @@ def __init__(; -438,6 +439,12 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: __init__, weight_loader
  - `vllm/model_executor/models/nemotron_h.py` modified +1/-0 (1 lines); hunks: -875,6 +875,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- tests/model_executor/test_qwen3_5_quantization.py
@@ -0,0 +1,78 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from unittest.mock import Mock, patch
+def test_qwen3_5_lm_head_receives_quant_config():
+    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase
+    mock_quant_config = Mock()
diff -- tests/model_executor/test_nemotron_h_quantization.py
@@ -0,0 +1,34 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from unittest.mock import Mock, patch
+def test_nemotron_h_lm_head_receives_quant_config():
+    from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM
+    mock_quant_config = Mock()
diff -- vllm/model_executor/layers/quantization/modelopt.py
@@ -85,6 +85,7 @@
```

- 已读文件:
  - tests: `tests/model_executor/test_qwen3_5_quantization.py` added +78/-0; `tests/model_executor/test_nemotron_h_quantization.py` added +34/-0; `tests/quantization/test_modelopt.py` modified +93/-1
  - runtime: `vllm/model_executor/layers/quantization/modelopt.py` modified +5/-4; `vllm/model_executor/layers/vocab_parallel_embedding.py` modified +7/-0; `vllm/model_executor/models/nemotron_h.py` modified +1/-0; `vllm/model_executor/models/qwen3_5.py` modified +1/-0; `vllm/model_executor/models/qwen3_5_mtp.py` modified +1/-0
- 验证与风险: diff 自带测试面 `tests/model_executor/test_nemotron_h_quantization.py`, `tests/model_executor/test_qwen3_5_quantization.py`, `tests/quantization/test_modelopt.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44700 - [PERF] [Qwen3.5] Split mixed prefill+decode batches: route decodes to the recurrent kernel

- 链接: https://github.com/vllm-project/vllm/pull/44700
- 状态/时间: merged / 2026-06-06
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/44700 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt`；关联提交 `fa27d4e9cf3c`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+426/-31，可读 patch 625 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[PERF] [Qwen3.5] Split mixed prefill+decode batches: route decodes to the recurrent kernel」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt`, `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`；技术摘要: 覆盖「[PERF] [Qwen3.5] Split mixed prefill+decode batches: route decodes to the recurrent kernel」；主要实现面是 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt`, `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` added +12/-0 (12 lines); hunks: -0,0 +1,12；`tests/evals/gsm8k/configs/models-qwen35-blackwell.txt` modified +2/-1 (3 lines); hunks: -1,3 +1,4；`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +75/-23 (98 lines); hunks: -66,7 +66,7; -897,8 +897,8 @@ def forward_hip(; symbols: forward_hip, forward_cuda, _forward_core_rocm, _forward_core，涉及 `forward_hip, forward_cuda, _forward_core_rocm`；`vllm/v1/attention/backends/gdn_attn.py` modified +41/-7 (48 lines); hunks: -67,6 +67,10 @@ class GDNAttentionMetadata:; -322,19 +326,42 @@ def build( # type: ignore[override]; symbols: GDNAttentionMetadata, build，涉及 `GDNAttentionMetadata, build`。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` added +12/-0 (12 lines); hunks: -0,0 +1,12
  - `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt` modified +2/-1 (3 lines); hunks: -1,3 +1,4
  - `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +75/-23 (98 lines); hunks: -66,7 +66,7; -897,8 +897,8 @@ def forward_hip(; symbols: forward_hip, forward_cuda, _forward_core_rocm, _forward_core
  - `vllm/v1/attention/backends/gdn_attn.py` modified +41/-7 (48 lines); hunks: -67,6 +67,10 @@ class GDNAttentionMetadata:; -322,19 +326,42 @@ def build( # type: ignore[override]; symbols: GDNAttentionMetadata, build
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml
@@ -0,0 +1,12 @@
+model_name: "nvidia/Qwen3.5-397B-A17B-NVFP4"
+accuracy_threshold: 0.88
+tolerance: 0.03
+num_questions: 1319
+num_fewshot: 5
+server_args: >-
diff -- tests/evals/gsm8k/configs/models-qwen35-blackwell.txt
@@ -1,3 +1,4 @@
-Qwen3.5-397B-A17B-NVFP4-DEP2.yaml
+Qwen3.5-397B-A17B-NVFP4-DEP2.yaml
+Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml
diff -- vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py
@@ -66,7 +66,7 @@
-# Optional ROCm AITER Triton kernels for the GDN decode fast-path.
+# Optional ROCm AITER Triton kernels for the GDN decode path.
@@ -897,8 +897,8 @@ def forward_hip(
```

- 已读文件:
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` added +12/-0; `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt` modified +2/-1
  - runtime: `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +75/-23; `vllm/v1/attention/backends/gdn_attn.py` modified +41/-7
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/models-qwen35-blackwell.txt`, `tests/kernels/mamba/test_gdn_forward_core_split.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45002 - [Bugfix] fix qwen3.5 ep weight loading

- 链接: https://github.com/vllm-project/vllm/pull/45002
- 状态/时间: merged / 2026-06-09
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/45002 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`, `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`；关联提交 `ca4cfd873163`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+32/-14，可读 patch 72 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] fix qwen3.5 ep weight loading」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`；技术摘要: 覆盖「[Bugfix] fix qwen3.5 ep weight loading」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +17/-7 (24 lines); hunks: -36,6 +36,9; -294,13 +297,20 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights，涉及 `load_weights`；`vllm/model_executor/models/qwen3_5_mtp.py` modified +14/-7 (21 lines); hunks: -209,13 +209,20 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights，涉及 `load_weights`；`tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +1/-0 (1 lines); hunks: -7,3 +7,4 @@ server_args: >-。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +17/-7 (24 lines); hunks: -36,6 +36,9; -294,13 +297,20 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +14/-7 (21 lines); hunks: -209,13 +209,20 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights
  - `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +1/-0 (1 lines); hunks: -7,3 +7,4 @@ server_args: >-
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -36,6 +36,9 @@
+from vllm.model_executor.layers.fused_moe import (
+    fused_moe_make_expert_params_mapping,
+)
@@ -294,13 +297,20 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-        base_layer = (
-            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -209,13 +209,20 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-        base_layer = (
-            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
-        )
-        fused_expert_params_mapping = [
-            (f"experts.{base_layer}w13_weight", "experts.gate_up_proj", 0, "w1"),
-            (f"experts.{base_layer}w2_weight", "experts.down_proj", 0, "w2"),
diff -- tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml
@@ -7,3 +7,4 @@ server_args: >-
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +17/-7; `vllm/model_executor/models/qwen3_5_mtp.py` modified +14/-7
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +1/-0
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39419 - [SpecDecode] Reduce TP communication for large-vocab draft models speculative decoding

- 链接: https://github.com/vllm-project/vllm/pull/39419
- 状态/时间: merged / 2026-06-10
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/39419 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+53/-39，可读 patch 169 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[SpecDecode] Reduce TP communication for large-vocab draft models speculative decoding」；模型线: Qwen3.5；类别: 模型实现调整；主要 diff: `vllm/model_executor/models/interfaces.py`, `vllm/model_executor/models/llama4_eagle.py`, `vllm/model_executor/models/qwen3.py`；技术摘要: 覆盖「[SpecDecode] Reduce TP communication for large-vocab draft models speculative decoding」；主要实现面是 `vllm/model_executor/models/interfaces.py`, `vllm/model_executor/models/llama4_eagle.py`, `vllm/model_executor/models/qwen3.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/interfaces.py` modified +35/-0 (35 lines); hunks: -1282,6 +1282,41 @@ def supports_any_eagle(; symbols: supports_any_eagle, LocalArgmaxMixin, get_top_tokens, EagleModelMixin，涉及 `supports_any_eagle, LocalArgmaxMixin, get_top_tokens`；`vllm/model_executor/models/llama4_eagle.py` modified +0/-17 (17 lines); hunks: -208,23 +208,6 @@ def forward(; symbols: forward, get_top_tokens, load_weights, transform，涉及 `forward, get_top_tokens, load_weights`；`vllm/model_executor/models/qwen3.py` modified +8/-2 (10 lines); hunks: -48,7 +48,13; -259,7 +265,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, Qwen3ForCausalLM，涉及 `__init__, Qwen3ForCausalLM`；`vllm/model_executor/models/deepseek_eagle3.py` modified +2/-1 (3 lines); hunks: -31,6 +31,7; -309,7 +310,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, Eagle3DeepseekV2ForCausalLM, __init__，涉及 `load_weights, Eagle3DeepseekV2ForCausalLM, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interfaces.py` modified +35/-0 (35 lines); hunks: -1282,6 +1282,41 @@ def supports_any_eagle(; symbols: supports_any_eagle, LocalArgmaxMixin, get_top_tokens, EagleModelMixin
  - `vllm/model_executor/models/llama4_eagle.py` modified +0/-17 (17 lines); hunks: -208,23 +208,6 @@ def forward(; symbols: forward, get_top_tokens, load_weights, transform
  - `vllm/model_executor/models/qwen3.py` modified +8/-2 (10 lines); hunks: -48,7 +48,13; -259,7 +265,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, Qwen3ForCausalLM
  - `vllm/model_executor/models/deepseek_eagle3.py` modified +2/-1 (3 lines); hunks: -31,6 +31,7; -309,7 +310,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, Eagle3DeepseekV2ForCausalLM, __init__
  - `vllm/model_executor/models/llama.py` modified +2/-1 (3 lines); hunks: -62,6 +62,7; -487,7 +488,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, LlamaForCausalLM
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interfaces.py
@@ -1282,6 +1282,41 @@ def supports_any_eagle(
+class LocalArgmaxMixin:
+    """Mixin for draft model heads in speculative decoding.
+    Provides a D2T-aware ``get_top_tokens`` that preserves the
+    local-argmax communication reduction even when the draft vocabulary
+    is smaller than the target vocabulary.
+    When ``draft_id_to_target_id`` is present (shape ``(draft_vocab_size,)``,
diff -- vllm/model_executor/models/llama4_eagle.py
@@ -208,23 +208,6 @@ def forward(
-    def get_top_tokens(
-        self,
-        hidden_states: torch.Tensor,
-    ) -> torch.Tensor:
-        """Vocab-parallel argmax without all-gathering full logits.
-        Falls back to full logits when draft_id_to_target_id remapping is
diff -- vllm/model_executor/models/qwen3.py
@@ -48,7 +48,13 @@
```

- 已读文件:
  - runtime: `vllm/model_executor/models/interfaces.py` modified +35/-0; `vllm/model_executor/models/llama4_eagle.py` modified +0/-17; `vllm/model_executor/models/qwen3.py` modified +8/-2; `vllm/model_executor/models/deepseek_eagle3.py` modified +2/-1; `vllm/model_executor/models/llama.py` modified +2/-1; `vllm/model_executor/models/qwen3_5_mtp.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/deepseek_eagle3.py`, `vllm/model_executor/models/interfaces.py`, `vllm/model_executor/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45161 - Deprecate Transformers v4 support

- 链接: https://github.com/vllm-project/vllm/pull/45161
- 状态/时间: merged / 2026-06-11
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/45161 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 19 个文件，+62/-268，可读 patch 612 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Deprecate Transformers v4 support」；模型线: Qwen3.5；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/transformers/base.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/model_loader/weight_utils.py`；技术摘要: 覆盖「Deprecate Transformers v4 support」；主要实现面是 `vllm/model_executor/models/transformers/base.py`, `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, `vllm/model_executor/model_loader/weight_utils.py`。下方保留文件级证据、代码摘录和验证风险。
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

### PR #46108 - [Model] ColQwen3.5: fix retrieval correctness (bias + bidirectional)

- 链接: https://github.com/vllm-project/vllm/pull/46108
- 状态/时间: merged / 2026-06-22
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/46108 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/pooling/score/colqwen3_5_rerank_online.py`, `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/colqwen3_5.py`；关联提交 `3c8e49596c3f`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+79/-5，可读 patch 167 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] ColQwen3.5: fix retrieval correctness (bias + bidirectional)」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/colqwen3_5.py`, `examples/pooling/score/colqwen3_5_rerank_online.py`；技术摘要: 覆盖「[Model] ColQwen3.5: fix retrieval correctness (bias + bidirectional)」；主要实现面是 `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/colqwen3_5.py`, `examples/pooling/score/colqwen3_5_rerank_online.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +18/-0 (18 lines); hunks: -152,3 +152,21 @@ def test_colqwen3_5_relevance_ordering(; symbols: test_colqwen3_5_relevance_ordering, test_colqwen3_5_config_enables_bidirectional_attention，涉及 `test_colqwen3_5_relevance_ordering, test_colqwen3_5_config_enables_bidirectional_attention`；`vllm/model_executor/models/colqwen3_5.py` modified +9/-1 (10 lines); hunks: -15,6 +15,7; -166,12 +167,19 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`examples/pooling/score/colqwen3_5_rerank_online.py` modified +17/-1 (18 lines); hunks: -7,11 +7,27。
- 代码 diff 细节:
  - `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +18/-0 (18 lines); hunks: -152,3 +152,21 @@ def test_colqwen3_5_relevance_ordering(; symbols: test_colqwen3_5_relevance_ordering, test_colqwen3_5_config_enables_bidirectional_attention
  - `vllm/model_executor/models/colqwen3_5.py` modified +9/-1 (10 lines); hunks: -15,6 +15,7; -166,12 +167,19 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `examples/pooling/score/colqwen3_5_rerank_online.py` modified +17/-1 (18 lines); hunks: -7,11 +7,27
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/pooling/test_colqwen3_5.py
@@ -152,3 +152,21 @@ def test_colqwen3_5_relevance_ordering(
+def test_colqwen3_5_config_enables_bidirectional_attention() -> None:
+    """ColQwen3.5 retrieval must be served BIDIRECTIONAL (is_causal=False) so the
+    full_attention layers build with AttentionType.ENCODER_ONLY. This guards the
+    silent-causal regression (no GPU / model load needed)."""
+    from types import SimpleNamespace
+    from vllm.model_executor.models.config import (
diff -- vllm/model_executor/models/colqwen3_5.py
@@ -15,6 +15,7 @@
+- vultr/VultronRetrieverPrime-Qwen3.5-8B
@@ -166,12 +167,19 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        # ColPali defines `custom_text_proj = nn.Linear(hidden, dim)`, i.e.
+        # bias=True by default, and the trained ColQwen3.5 checkpoints ship a
+        # `custom_text_proj.bias`. Construct with a bias and zero-initialize it:
+        # a (legacy) bias-less checkpoint then behaves identically to bias=False,
diff -- examples/pooling/score/colqwen3_5_rerank_online.py
@@ -7,11 +7,27 @@
```

- 已读文件:
  - tests: `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +18/-0
  - runtime: `vllm/model_executor/models/colqwen3_5.py` modified +9/-1
  - docs: `examples/pooling/score/colqwen3_5_rerank_online.py` modified +17/-1
- 验证与风险: diff 自带测试面 `tests/models/multimodal/pooling/test_colqwen3_5.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44434 - [ROCm][Bugfix][Perf] enable shared expert fusion for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/44434
- 状态/时间: merged / 2026-06-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/44434 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `80e511772f3e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+48/-4，可读 patch 87 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[ROCm][Bugfix][Perf] enable shared expert fusion for Qwen3.5」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[ROCm][Bugfix][Perf] enable shared expert fusion for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +19/-0 (19 lines); hunks: -30,6 +30,7; -314,6 +315,15 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +19/-0 (19 lines); hunks: -30,6 +30,7; -314,6 +315,15 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -30,6 +30,7 @@
+from vllm._aiter_ops import rocm_aiter_ops
@@ -314,6 +315,15 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+        from vllm.config import get_current_vllm_config
+        from .qwen3_next import _is_shared_expert_fse_compatible
+        is_fse = (
+            rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +19/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`, `vllm/model_executor/models/qwen3_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46520 - [ROCm][CI] Shard LM Eval Qwen3-5 Models (B200-MI355) in AMD CI

- 链接: https://github.com/vllm-project/vllm/pull/46520
- 状态/时间: merged / 2026-06-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/46520 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml`；关联提交 `b28103e1ca8b`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+5/-3，可读 patch 33 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[ROCm][CI] Shard LM Eval Qwen3-5 Models (B200-MI355) in AMD CI」；模型线: Qwen3.5；类别: 性能/后端优化；主要 diff: `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml`；技术摘要: 覆盖「[ROCm][CI] Shard LM Eval Qwen3-5 Models (B200-MI355) in AMD CI」；主要实现面是 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ accuracy_threshold: 0.89。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ accuracy_threshold: 0.89
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml
@@ -3,6 +3,7 @@ accuracy_threshold: 0.89
+startup_max_wait_seconds: 3600
```

- 已读文件:
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml` modified +1/-0
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-MXFP4-AITER-TP2.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48816 - Fix GPTQ quantized Qwen3.5 MTP weight loading with spec decode

- 链接: https://github.com/vllm-project/vllm/pull/48816
- 状态/时间: merged / 2026-07-23
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/48816 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5_mtp.py`；关联提交 `c8db00b16cc1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+12/-2，可读 patch 38 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix GPTQ quantized Qwen3.5 MTP weight loading with spec decode」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `vllm/model_executor/models/qwen3_5_mtp.py`；技术摘要: 覆盖「Fix GPTQ quantized Qwen3.5 MTP weight loading with spec decode」；主要实现面是 `vllm/model_executor/models/qwen3_5_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5_mtp.py` modified +12/-2 (14 lines); hunks: -103,6 +103,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -111,11 +121,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +12/-2 (14 lines); hunks: -103,6 +103,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -111,11 +121,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -103,6 +103,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        # GPTQ: quantized checkpoints may exclude MTP from quantization via
+        # quantization_config.dynamic with "-:pattern" entries. When detected,
+        # disable quantization for MTP layers so they use unquantized params.
+        original_quant = vllm_config.quant_config
+        if quant_config and quant_config.get_name() not in ("modelopt_fp4",):
+            hf_qc = getattr(model_config.hf_config, "quantization_config", None)
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5_mtp.py` modified +12/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49372 - [Bugfix] Respect declared attention contract for ColQwen3.5 retrievers

- 链接: https://github.com/vllm-project/vllm/pull/49372
- 状态/时间: merged / 2026-07-26
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/49372 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/pooling/test_colqwen3_5.py`；关联提交 `1240c74c0a47`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+135/-16，可读 patch 180 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugfix] Respect declared attention contract for ColQwen3.5 retrievers」；模型线: Qwen3.5；类别: 缺陷修复；主要 diff: `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/config.py`；技术摘要: 覆盖「[Bugfix] Respect declared attention contract for ColQwen3.5 retrievers」；主要实现面是 `tests/models/multimodal/pooling/test_colqwen3_5.py`, `vllm/model_executor/models/config.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +103/-8 (111 lines); hunks: -7,6 +7,8; -154,19 +156,112 @@ def test_colqwen3_5_relevance_ordering(; symbols: test_colqwen3_5_relevance_ordering, test_colqwen3_5_config_enables_bidirectional_attention, test_colqwen3_5_config_applies_declared_attention_contract, test_colqwen3_5_config_rejects_invalid_attention_contract，涉及 `test_colqwen3_5_relevance_ordering, test_colqwen3_5_config_enables_bidirectional_attention, test_colqwen3_5_config_applies_declared_attention_contract`；`vllm/model_executor/models/config.py` modified +32/-8 (40 lines); hunks: -769,17 +769,41 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_config, ColQwen3_5Config, verify_and_update_model_config, SnowflakeGteNewModelConfig，涉及 `verify_and_update_config, ColQwen3_5Config, verify_and_update_model_config`。
- 代码 diff 细节:
  - `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +103/-8 (111 lines); hunks: -7,6 +7,8; -154,19 +156,112 @@ def test_colqwen3_5_relevance_ordering(; symbols: test_colqwen3_5_relevance_ordering, test_colqwen3_5_config_enables_bidirectional_attention, test_colqwen3_5_config_applies_declared_attention_contract, test_colqwen3_5_config_rejects_invalid_attention_contract
  - `vllm/model_executor/models/config.py` modified +32/-8 (40 lines); hunks: -769,17 +769,41 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_config, ColQwen3_5Config, verify_and_update_model_config, SnowflakeGteNewModelConfig
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/pooling/test_colqwen3_5.py
@@ -7,6 +7,8 @@
+from types import SimpleNamespace
@@ -154,19 +156,112 @@ def test_colqwen3_5_relevance_ordering(
-def test_colqwen3_5_config_enables_bidirectional_attention() -> None:
-    """ColQwen3.5 retrieval must be served BIDIRECTIONAL (is_causal=False) so the
-    full_attention layers build with AttentionType.ENCODER_ONLY. This guards the
-    silent-causal regression (no GPU / model load needed)."""
diff -- vllm/model_executor/models/config.py
@@ -769,17 +769,41 @@ def verify_and_update_config(vllm_config: "VllmConfig") -> None:
-    """ColQwen3.5 (late-interaction retrieval) inherits Qwen3.5's mamba cache
-    handling and additionally serves BIDIRECTIONAL attention: ColPali-style
-    document/query encoding attends over the whole sequence, not causally. Set
-    is_causal=False so Qwen3NextAttention builds its full_attention layers with
-    AttentionType.ENCODER_ONLY (the linear_attention GatedDeltaNet layers are
-    unaffected). Generation arches keep the parent (causal) and are untouched.
```

- 已读文件:
  - tests: `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +103/-8
  - runtime: `vllm/model_executor/models/config.py` modified +32/-8
- 验证与风险: diff 自带测试面 `tests/models/multimodal/pooling/test_colqwen3_5.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48912 - [Model] Enable EVS for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/48912
- 状态/时间: merged / 2026-07-27
- 元数据刷新说明: 当前 GitHub API 查询失败（`command failed: gh api repos/vllm-project/vllm/pulls/48912 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`）；保留此前已审计卡片，避免丢弃不可变提交与 diff 证据。
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `dbccc5ae328d`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+32/-12，可读 patch 79 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Model] Enable EVS for Qwen3.5」；模型线: Qwen3.5；类别: 模型支持/运行时入口；主要 diff: `vllm/model_executor/models/qwen3_5.py`；技术摘要: 覆盖「[Model] Enable EVS for Qwen3.5」；主要实现面是 `vllm/model_executor/models/qwen3_5.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `vllm/model_executor/models/qwen3_5.py` modified +32/-12 (44 lines); hunks: -53,6 +53,7; -397,8 +398,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, Qwen3_5ForConditionalGeneration, embed_input_ids, recompute_mrope_positions，涉及 `__init__, Qwen3_5ForConditionalGeneration, embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +32/-12 (44 lines); hunks: -53,6 +53,7; -397,8 +398,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, Qwen3_5ForConditionalGeneration, embed_input_ids, recompute_mrope_positions
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -53,6 +53,7 @@
+from vllm.tokenizers.registry import cached_tokenizer_from_config
@@ -397,8 +398,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-    # Qwen3.5 does not support multimodal pruning (EVS).
-    supports_multimodal_pruning = False
+    supports_multimodal_pruning = True
@@ -416,8 +416,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
```

- 已读文件:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +32/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49881 - [CI] Increase Qwen3.5 MTP GSM8K generation length

- 链接: https://github.com/vllm-project/vllm/pull/49881
- 状态/时间: merged / 2026-07-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`；关联提交 `25ace8fe5df0`；保留自原 history/skill 显式引用
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-1，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` modified +2/-1 (3 lines); hunks: -3,8 +3,9 @@ accuracy_threshold: 0.88。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` modified +2/-1 (3 lines); hunks: -3,8 +3,9 @@ accuracy_threshold: 0.88
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml
@@ -3,8 +3,9 @@ accuracy_threshold: 0.88
+max_tokens: 12000
-  --max-model-len 4096
+  --max-model-len 16384
```

- 提取文件（未人工审阅）:
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` modified +2/-1
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50210 - [Model] Support Qwen3.5 text-only dense and MoE models

- 链接: https://github.com/vllm-project/vllm/pull/50210
- 状态/时间: merged / 2026-07-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `ad5d29db702c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+62/-0，可读 patch 113 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5.py` modified +40/-0 (40 lines); hunks: -282,6 +282,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; -361,6 +362,45 @@ def forward(; symbols: load_weights, Qwen3_5ForCausalLMBase, forward, get_mamba_state_dtype_from_config，涉及 `load_weights, Qwen3_5ForCausalLMBase, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +40/-0 (40 lines); hunks: -282,6 +282,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; -361,6 +362,45 @@ def forward(; symbols: load_weights, Qwen3_5ForCausalLMBase, forward, get_mamba_state_dtype_from_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -282,6 +282,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+    IsHybrid,
@@ -361,6 +362,45 @@ def forward(
+    @classmethod
+    def get_mamba_state_dtype_from_config(
+        cls,
+        vllm_config: "VllmConfig",
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +40/-0
- 验证与风险: diff 自带测试面 `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50704 - [Bugfix][Models] Accept Qwen3_5MoeTextConfig in Qwen3_5MoeProcessingInfo for transformers 5.x compatibility

- 链接: https://github.com/vllm-project/vllm/pull/50704
- 状态/时间: merged / 2026-08-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `060185079115`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-1，可读 patch 13 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5.py` modified +5/-1 (6 lines); hunks: -108,7 +108,11 @@ def get_hf_config(self):; symbols: get_hf_config, Qwen3_5MoeProcessingInfo, to, Qwen3_5DecoderLayer，涉及 `get_hf_config, Qwen3_5MoeProcessingInfo, to`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +5/-1 (6 lines); hunks: -108,7 +108,11 @@ def get_hf_config(self):; symbols: get_hf_config, Qwen3_5MoeProcessingInfo, to, Qwen3_5DecoderLayer
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -108,7 +108,11 @@ def get_hf_config(self):
-        return self.ctx.get_hf_config(Qwen3_5MoeConfig)
+        # transformers 5.x renames the top-level Qwen3.5-MoE config class to
+        # Qwen3_5MoeTextConfig for text-only models, while transformers ≤4.x
+        # returns Qwen3_5MoeConfig (the multimodal wrapper).  Accept both so
+        # that vLLM works regardless of which transformers version is installed.
+        return self.ctx.get_hf_config((Qwen3_5MoeConfig, Qwen3_5MoeTextConfig))
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50355 - [Model] Fix weight prefix mapping for native Qwen3.5 text-only checkp…

- 链接: https://github.com/vllm-project/vllm/pull/50355
- 状态/时间: merged / 2026-08-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `febea17f6aa9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+13/-2，可读 patch 36 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5.py` modified +8/-1 (9 lines); hunks: -303,6 +303,13 @@ class Qwen3_5ForCausalLMBase(; -416,7 +423,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: Qwen3_5ForCausalLMBase, __init__, load_weights, Qwen3_5ForCausalLM，涉及 `Qwen3_5ForCausalLMBase, __init__, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +8/-1 (9 lines); hunks: -303,6 +303,13 @@ class Qwen3_5ForCausalLMBase(; -416,7 +423,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: Qwen3_5ForCausalLMBase, __init__, load_weights, Qwen3_5ForCausalLM
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -303,6 +303,13 @@ class Qwen3_5ForCausalLMBase(
+    # Some community text-only checkpoints keep the extraneous
+    # `model.language_model.` prefix inherited from the VL training stack.
+    # Strip it so both prefixed and clean checkpoints load correctly.
+    hf_to_vllm_mapper = WeightsMapper(
+        orig_to_new_prefix={"model.language_model.": "model."},
+    )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +8/-1
- 验证与风险: diff 自带测试面 `tests/models/registry.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51293 - [CI] Re-enable FI autotune in GSM8K config for Qwen3.5-35B-A3B

- 链接: https://github.com/vllm-project/vllm/pull/51293
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`；关联提交 `5ac2684976ee`；保留自原 history/skill 显式引用
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+0/-1，可读 patch 6 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +0/-1 (1 lines); hunks: -7,4 +7,3 @@ server_args: >-。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +0/-1 (1 lines); hunks: -7,4 +7,3 @@ server_args: >-
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml
@@ -7,4 +7,3 @@ server_args: >-
-  --no-enable-flashinfer-autotune
```

- 提取文件（未人工审阅）:
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml` modified +0/-1
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-35B-A3B-DEP2.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50734 - [Bugfix][Model] Fix Qwen3.5 MTP for text-only checkpoints

- 链接: https://github.com/vllm-project/vllm/pull/50734
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_qwen3_5_mtp_config.py`；关联提交 `900d09f91a1f`；保留自原 history/skill 显式引用
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+55/-7，可读 patch 77 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_qwen3_5_mtp_config.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: _mtp_config, test_mtp_override_recognizes_text_only_types，涉及 `_mtp_config, test_mtp_override_recognizes_text_only_types`；`vllm/multimodal/registry.py` modified +12/-5 (17 lines); hunks: -114,11 +114,18 @@ def supports_multimodal_inputs(self, model_config: "ModelC...; symbols: supports_multimodal_inputs，涉及 `supports_multimodal_inputs`；`vllm/config/speculative.py` modified +10/-2 (12 lines); hunks: -528,8 +528,16 @@ def hf_config_override(hf_config: PretrainedConfig) -> Pret...; symbols: hf_config_override，涉及 `hf_config_override`。
- 代码 diff 细节:
  - `tests/models/test_qwen3_5_mtp_config.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: _mtp_config, test_mtp_override_recognizes_text_only_types
  - `vllm/multimodal/registry.py` modified +12/-5 (17 lines); hunks: -114,11 +114,18 @@ def supports_multimodal_inputs(self, model_config: "ModelC...; symbols: supports_multimodal_inputs
  - `vllm/config/speculative.py` modified +10/-2 (12 lines); hunks: -528,8 +528,16 @@ def hf_config_override(hf_config: PretrainedConfig) -> Pret...; symbols: hf_config_override
- 关键代码摘录:

```diff
diff -- tests/models/test_qwen3_5_mtp_config.py
@@ -0,0 +1,33 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""CPU-only tests for Qwen3.5 text-only MTP speculative decoding."""
+import pytest
+from transformers import PretrainedConfig
+from vllm.config.speculative import SpeculativeConfig
diff -- vllm/multimodal/registry.py
@@ -114,11 +114,18 @@ def supports_multimodal_inputs(self, model_config: "ModelConfig") -> bool:
-            logger.warning_once(
-                "Model %s is treated as multimodal but has no registered "
-                "multimodal processor; running in text-only mode.",
-                model_config.model,
-            )
+            # Speculative drafters for multimodal targets (e.g. Qwen3_5MTP,
diff -- vllm/config/speculative.py
@@ -528,8 +528,16 @@ def hf_config_override(hf_config: PretrainedConfig) -> PretrainedConfig:
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_qwen3_5_mtp_config.py` added +33/-0
  - runtime: `vllm/multimodal/registry.py` modified +12/-5; `vllm/config/speculative.py` modified +10/-2
- 验证与风险: diff 自带测试面 `tests/models/test_qwen3_5_mtp_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52007 - [CI Bug] Fix ci qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/52007
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`；关联提交 `0fb168e6ee54`；保留自原 history/skill 显式引用
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 14 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` modified +1/-1 (2 lines); hunks: -8,6 +8,6 @@ server_args: >-；`tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` modified +1/-1 (2 lines); hunks: -7,4 +7,4 @@ server_args: >-。
- 代码 diff 细节:
  - `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` modified +1/-1 (2 lines); hunks: -8,6 +8,6 @@ server_args: >-
  - `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` modified +1/-1 (2 lines); hunks: -7,4 +7,4 @@ server_args: >-
- 关键代码摘录:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml
@@ -8,6 +8,6 @@ server_args: >-
-  --max-num-seqs 384
+  --max-num-seqs 256
diff -- tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml
@@ -7,4 +7,4 @@ server_args: >-
-  --max-num-seqs 512
+  --max-num-seqs 256
```

- 提取文件（未人工审阅）:
  - tests: `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml` modified +1/-1; `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2-MTP.yaml`, `tests/evals/gsm8k/configs/Qwen3.5-397B-A17B-NVFP4-DEP2.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48850 - [Bugfix][LoRA] Add embedding_modules for Qwen3.5 CausalLM

- 链接: https://github.com/vllm-project/vllm/pull/48850
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `5a4c8d99242e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-0，可读 patch 12 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5.py` modified +5/-0 (5 lines); hunks: -309,6 +309,11 @@ class Qwen3_5ForCausalLMBase(; symbols: Qwen3_5ForCausalLMBase，涉及 `Qwen3_5ForCausalLMBase`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +5/-0 (5 lines); hunks: -309,6 +309,11 @@ class Qwen3_5ForCausalLMBase(; symbols: Qwen3_5ForCausalLMBase
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -309,6 +309,11 @@ class Qwen3_5ForCausalLMBase(
+    # Maps PEFT embed/lm_head LoRA targets onto vLLM embedding wrappers.
+    embedding_modules = {
+        "embed_tokens": "input_embeddings",
+        "lm_head": "output_embeddings",
+    }
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54847 - [Bugfix] Fix ColQwen3.5 pooler projector initialization

- 链接: https://github.com/vllm-project/vllm/pull/54847
- 状态/时间: merged / 2026-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/colqwen3_5.py`；关联提交 `dbf1a044eacd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+10/-17，可读 patch 64 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/colqwen3_5.py` modified +10/-17 (27 lines); hunks: -121,13 +121,13 @@ class ColQwen3_5Model(; -187,7 +187,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: ColQwen3_5Model, __init__, forward, load_weights，涉及 `ColQwen3_5Model, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/colqwen3_5.py` modified +10/-17 (27 lines); hunks: -121,13 +121,13 @@ class ColQwen3_5Model(; -187,7 +187,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: ColQwen3_5Model, __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/colqwen3_5.py
@@ -121,13 +121,13 @@ class ColQwen3_5Model(
-    The model produces per-token embeddings by:
+    The model produces L2-normalized per-token embeddings by:
-    2. Projecting hidden states through a linear layer (hidden_size -> embed_dim)
-    3. L2 normalization is handled by the pooler via PoolerNormalize
+    2. Projection and L2-normalization via the pooler (TokenEmbeddingPoolerHead)
-        custom_text_proj: Linear projection from hidden_size to embed_dim
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/colqwen3_5.py` modified +10/-17
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/colqwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55369 - [Bugfix][Spec Decode] Resolve n_predict from text_config for Qwen3.5 multimodal MTP

- 链接: https://github.com/vllm-project/vllm/pull/55369
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_qwen3_5_mtp_config.py`；关联提交 `b339d75a410e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+101/-9，可读 patch 145 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_qwen3_5_mtp_config.py` modified +96/-8 (104 lines); hunks: -1,19 +1,45; -26,8 +52,70 @@ def _mtp_config(model_type: str) -> PretrainedConfig:; symbols: _mtp_config, _multimodal_wrapper_mtp_config, test_mtp_override_recognizes_text_only_types，涉及 `_mtp_config, _multimodal_wrapper_mtp_config, test_mtp_override_recognizes_text_only_types`；`vllm/config/speculative.py` modified +3/-0 (3 lines); hunks: -897,6 +897,9 @@ def hf_config_override(hf_config: PretrainedConfig) -> Pretr...; symbols: hf_config_override，涉及 `hf_config_override`。
- 代码 diff 细节:
  - `tests/models/test_qwen3_5_mtp_config.py` modified +96/-8 (104 lines); hunks: -1,19 +1,45; -26,8 +52,70 @@ def _mtp_config(model_type: str) -> PretrainedConfig:; symbols: _mtp_config, _multimodal_wrapper_mtp_config, test_mtp_override_recognizes_text_only_types
  - `vllm/config/speculative.py` modified +3/-0 (3 lines); hunks: -897,6 +897,9 @@ def hf_config_override(hf_config: PretrainedConfig) -> Pretr...; symbols: hf_config_override
- 关键代码摘录:

```diff
diff -- tests/models/test_qwen3_5_mtp_config.py
@@ -1,19 +1,45 @@
-"""CPU-only tests for Qwen3.5 text-only MTP speculative decoding."""
+"""CPU-only tests for Qwen3.5 MTP speculative decoding config overrides."""
+from typing import Any
-from transformers import PretrainedConfig
+from transformers import AutoConfig, PretrainedConfig
+_CHECKPOINTS = {
diff -- vllm/config/speculative.py
@@ -897,6 +897,9 @@ def hf_config_override(hf_config: PretrainedConfig) -> PretrainedConfig:
+            if n_predict is None:
+                text_config = get_hf_text_config(hf_config)
+                n_predict = getattr(text_config, "mtp_num_hidden_layers", None)
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_qwen3_5_mtp_config.py` modified +96/-8
  - runtime: `vllm/config/speculative.py` modified +3/-0
- 验证与风险: diff 自带测试面 `tests/models/test_qwen3_5_mtp_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51289 - [Model] Extend device-side mm normalization to Qwen3VL/Qwen3.5/Qwen4Next

- 链接: https://github.com/vllm-project/vllm/pull/51289
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `491f44adfa42`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+87/-25，可读 patch 321 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5.py` modified +3/-0 (3 lines); hunks: -39,6 +39,7; -517,6 +518,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +3/-0 (3 lines); hunks: -39,6 +39,7; -517,6 +518,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -39,6 +39,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -517,6 +518,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+                input_norm=build_mm_input_norm(self.model_config),
@@ -739,6 +741,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+                input_norm=build_mm_input_norm(self.model_config),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +3/-0
- 验证与风险: diff 自带测试面 `tests/models/multimodal/generation_ppl_test/ppl_utils.py`, `tests/models/multimodal/generation_ppl_test/test_qwen.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #59853 - [Model] Drop the 4x M-RoPE cache headroom for Qwen3-VL, Qwen3.5 and Qwen3.8

- 链接: https://github.com/vllm-project/vllm/pull/59853
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`；关联提交 `a98247ab4db6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+56/-6，可读 patch 275 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5.py` modified +2/-0 (2 lines); hunks: -91,6 +91,7; -161,6 +162,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +2/-0 (2 lines); hunks: -91,6 +91,7; -161,6 +162,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -91,6 +91,7 @@
+    mrope_positions_factor,
@@ -161,6 +162,7 @@ def __init__(
+                mrope_positions_factor=mrope_positions_factor(vllm_config),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51012 - [Models] Deprecate `torch.compile` for Qwen3.5 models

- 链接: https://github.com/vllm-project/vllm/pull/51012
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_qwen3_5.py`, `vllm/models/qwen3_5/__init__.py`, `vllm/models/qwen3_5/nvidia/__init__.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/mtp.py` 等 6 个文件；关联提交 `d6fbd9478249`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+2029/-21，可读 patch 2322 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/nvidia/model.py` added +939/-0 (939 lines); hunks: -0,0 +1,939; symbols: Qwen3_5RMSNorm, __init__, forward, Qwen3_5DecoderLayer，涉及 `Qwen3_5RMSNorm, __init__, forward`；`vllm/models/qwen3_5/nvidia/mtp.py` added +295/-0 (295 lines); hunks: -0,0 +1,295; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward，涉及 `Qwen3_5MultiTokenPredictor, __init__, embed_input_ids`；`vllm/models/qwen3_5/__init__.py` added +48/-0 (48 lines); hunks: -0,0 +1,48；`tests/models/test_qwen3_5.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: test_qwen3_5_models_use_platform_specific_implementation, test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrapper, test_qwen3_5_legacy_models_keep_torch_compile_wrapper，涉及 `test_qwen3_5_models_use_platform_specific_implementation, test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrapper, test_qwen3_5_legacy_models_keep_torch_compile_wrapper`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/nvidia/model.py` added +939/-0 (939 lines); hunks: -0,0 +1,939; symbols: Qwen3_5RMSNorm, __init__, forward, Qwen3_5DecoderLayer
  - `vllm/models/qwen3_5/nvidia/mtp.py` added +295/-0 (295 lines); hunks: -0,0 +1,295; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward
  - `vllm/models/qwen3_5/__init__.py` added +48/-0 (48 lines); hunks: -0,0 +1,48
  - `tests/models/test_qwen3_5.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: test_qwen3_5_models_use_platform_specific_implementation, test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrapper, test_qwen3_5_legacy_models_keep_torch_compile_wrapper
  - `vllm/models/qwen3_5/nvidia/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -0,0 +1,939 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The vLLM team.
+# Copyright 2025 The Qwen Team.
+# Copyright 2025 The HuggingFace Inc. team.
+# All rights reserved.
diff -- vllm/models/qwen3_5/nvidia/mtp.py
@@ -0,0 +1,295 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Qwen3_5 MTP model."""
+from collections.abc import Iterable
+import torch
+from torch import nn
diff -- vllm/models/qwen3_5/__init__.py
@@ -0,0 +1,48 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/nvidia/model.py` added +939/-0; `vllm/models/qwen3_5/nvidia/mtp.py` added +295/-0; `vllm/models/qwen3_5/__init__.py` added +48/-0; `vllm/models/qwen3_5/nvidia/__init__.py` added +2/-0; `vllm/models/qwen3_5/nvidia/ops/__init__.py` added +2/-0
  - tests: `tests/models/test_qwen3_5.py` added +47/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_qwen3_5.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64425 - [Perf] Qwen3.5 GDN: overlap in_proj_ba with in_proj_qkvz on the aux stream

- 链接: https://github.com/vllm-project/vllm/pull/64425
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/qwen3_5/nvidia/model.py`；关联提交 `914d61fc538a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+45/-2，可读 patch 114 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/nvidia/model.py` modified +2/-0 (2 lines); hunks: -190,6 +190,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/nvidia/model.py` modified +2/-0 (2 lines); hunks: -190,6 +190,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -190,6 +190,8 @@ def __init__(
+                # This path runs outside torch.compile, as the overlap requires.
+                overlap_ba_proj=True,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/nvidia/model.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/qwen3_5/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64509 - [Perf][Qwen3.5] (NVIDIA-only) Fused norm+quant and gate+quant

- 链接: https://github.com/vllm-project/vllm/pull/64509
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/__init__.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`；关联提交 `6c19299fca37`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+668/-34，可读 patch 994 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: _rcp_approx_ftz, _cvt_e2m1x2, _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant，涉及 `_rcp_approx_ftz, _cvt_e2m1x2, _gemma_add_rms_norm_quant_kernel`；`vllm/models/qwen3_5/nvidia/model.py` modified +125/-18 (143 lines); hunks: -50,6 +50,11; -60,6 +65,14; symbols: _norm_quant_key, _fused_gdn_gated_rms_norm_quant, Qwen3_5RMSNorm, forward，涉及 `_norm_quant_key, _fused_gdn_gated_rms_norm_quant, Qwen3_5RMSNorm`；`tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: _fp8_codes, _fp4_codes, _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain，涉及 `_fp8_codes, _fp4_codes, _swizzled_sf_rows`；`tests/models/qwen3_5/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: _rcp_approx_ftz, _cvt_e2m1x2, _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant
  - `vllm/models/qwen3_5/nvidia/model.py` modified +125/-18 (143 lines); hunks: -50,6 +50,11; -60,6 +65,14; symbols: _norm_quant_key, _fused_gdn_gated_rms_norm_quant, Qwen3_5RMSNorm, forward
  - `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: _fp8_codes, _fp4_codes, _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain
  - `tests/models/qwen3_5/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py
@@ -0,0 +1,216 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Gemma (1 + w) add-RMSNorm fused with the consumer linear's input quant.
+Replaces ``gemma_fused_add_rmsnorm`` followed by a standalone static FP8
+(``scaled_fp8_quant``) or NVFP4 (``scaled_fp4_quant``) kernel. The quantized
+values are computed from the bf16-rounded normed activation with the same
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -50,6 +50,11 @@
+from vllm.model_executor.layers.fusion.quant_activation import (
+    QuantizedActivation,
+    get_input_quant_key,
+)
+from vllm.model_executor.layers.linear import LinearBase
@@ -60,6 +65,14 @@
diff -- tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py
@@ -0,0 +1,109 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` added +216/-0; `vllm/models/qwen3_5/nvidia/model.py` modified +125/-18
  - tests: `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` added +109/-0; `tests/models/qwen3_5/__init__.py` added +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `tests/models/qwen3_5/__init__.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #62111 - [Bugfix] Fix multi-layer MTP module selection for Qwen3.5 and Qwen3-Next

- 链接: https://github.com/vllm-project/vllm/pull/62111
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_qwen3_5_mtp_config.py`, `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/models/qwen3_5/nvidia/mtp.py`；关联提交 `dd5f5eebd7a0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+222/-16，可读 patch 388 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_qwen3_5_mtp_config.py` modified +64/-1 (65 lines); hunks: -2,11 +2,18; -119,3 +126,59 @@ def test_mtp_override_downloads_real_hf_hub_configs(; symbols: test_mtp_override_downloads_real_hf_hub_configs, test_mtp_num_hidden_layers_selects_multi_module_mtp，涉及 `test_mtp_override_downloads_real_hf_hub_configs, test_mtp_num_hidden_layers_selects_multi_module_mtp`；`vllm/model_executor/models/qwen3_5_mtp.py` modified +22/-4 (26 lines); hunks: -28,6 +28,9; -59,7 +62,8; symbols: Qwen3_5MultiTokenPredictor, load_weights, Qwen3_5MTP, forward，涉及 `Qwen3_5MultiTokenPredictor, load_weights, Qwen3_5MTP`；`vllm/model_executor/models/qwen3_next_mtp.py` modified +19/-4 (23 lines); hunks: -41,7 +41,17; -171,7 +181,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: should_torch_compile_mtp_drafter, Qwen3NextMultiTokenPredictor, load_weights, Qwen3NextMTP，涉及 `should_torch_compile_mtp_drafter, Qwen3NextMultiTokenPredictor, load_weights`；`vllm/models/qwen3_5/nvidia/mtp.py` modified +15/-2 (17 lines); hunks: -255,10 +255,15 @@ def forward( # type: ignore[override]; -269,6 +274,14 @@ def compute_logits(; symbols: forward, compute_logits, get_top_tokens, is_unused_checkpoint_weight，涉及 `forward, compute_logits, get_top_tokens`。
- 代码 diff 细节:
  - `tests/models/test_qwen3_5_mtp_config.py` modified +64/-1 (65 lines); hunks: -2,11 +2,18; -119,3 +126,59 @@ def test_mtp_override_downloads_real_hf_hub_configs(; symbols: test_mtp_override_downloads_real_hf_hub_configs, test_mtp_num_hidden_layers_selects_multi_module_mtp
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +22/-4 (26 lines); hunks: -28,6 +28,9; -59,7 +62,8; symbols: Qwen3_5MultiTokenPredictor, load_weights, Qwen3_5MTP, forward
  - `vllm/model_executor/models/qwen3_next_mtp.py` modified +19/-4 (23 lines); hunks: -41,7 +41,17; -171,7 +181,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: should_torch_compile_mtp_drafter, Qwen3NextMultiTokenPredictor, load_weights, Qwen3NextMTP
  - `vllm/models/qwen3_5/nvidia/mtp.py` modified +15/-2 (17 lines); hunks: -255,10 +255,15 @@ def forward( # type: ignore[override]; -269,6 +274,14 @@ def compute_logits(; symbols: forward, compute_logits, get_top_tokens, is_unused_checkpoint_weight
  - `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py` modified +76/-0 (76 lines); hunks: -1,20 +1,96; symbols: _add_random_mtp_module, test_mtp_draft_steps_use_their_own_module
- 关键代码摘录:

```diff
diff -- tests/models/test_qwen3_5_mtp_config.py
@@ -2,11 +2,18 @@
+from pathlib import Path
-from transformers import AutoConfig, PreTrainedConfig
+from transformers import (
+    AutoConfig,
+    PreTrainedConfig,
+    Qwen3_5Config,
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -28,6 +28,9 @@
+from vllm.model_executor.models.qwen3_next_mtp import (
+    should_torch_compile_mtp_drafter,
+)
@@ -59,7 +62,8 @@
-    }
+    },
diff -- vllm/model_executor/models/qwen3_next_mtp.py
@@ -41,7 +41,17 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_qwen3_5_mtp_config.py` modified +64/-1; `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py` modified +76/-0
  - runtime: `vllm/model_executor/models/qwen3_5_mtp.py` modified +22/-4; `vllm/model_executor/models/qwen3_next_mtp.py` modified +19/-4; `vllm/models/qwen3_5/nvidia/mtp.py` modified +15/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_qwen3_5_mtp_config.py`, `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64607 - [Recipe] Qwen3.5-397B-A17B: add the B200 NVFP4 TP2 agentic preset

- 链接: https://github.com/vllm-project/vllm/pull/64607
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml`；关联提交 `e0d00e4b8eb0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+52/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` modified +52/-1 (53 lines)。
- 代码 diff 细节:
  - `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` modified +52/-1 (53 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` modified +52/-1
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #64723 - [Perf][Qwen3.5] (NVIDIA path) Fused AR+norm+quant

- 链接: https://github.com/vllm-project/vllm/pull/64723
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`；关联提交 `523991fec066`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+424/-46，可读 patch 547 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _worker, make_linear, run_one, test_forward_fused，涉及 `_worker, make_linear, run_one`；`vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: _get_workspace, fused_allreduce_gemma_rms_norm_quant，涉及 `_get_workspace, fused_allreduce_gemma_rms_norm_quant`；`vllm/models/qwen3_5/nvidia/model.py` modified +69/-46 (115 lines); hunks: -125,6 +125,7; -179,13 +180,21 @@ class Qwen3_5RMSNorm(nn.Module):; symbols: Qwen3_5RMSNorm, __init__, forward，涉及 `Qwen3_5RMSNorm, __init__, forward`。
- 代码 diff 细节:
  - `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _worker, make_linear, run_one, test_forward_fused
  - `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: _get_workspace, fused_allreduce_gemma_rms_norm_quant
  - `vllm/models/qwen3_5/nvidia/model.py` modified +69/-46 (115 lines); hunks: -125,6 +125,7; -179,13 +180,21 @@ class Qwen3_5RMSNorm(nn.Module):; symbols: Qwen3_5RMSNorm, __init__, forward
- 关键代码摘录:

```diff
diff -- tests/models/qwen3_5/test_fused_allreduce_norm_quant.py
@@ -0,0 +1,186 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""TP2: ``Qwen3_5RMSNorm.forward_fused`` vs the unfused chain it replaces,
+(all-reduce +) Gemma norm, then scaled_fp8_quant / scaled_fp4_quant, for real
+ModelOpt static FP8 and NVFP4 consumers.
+All cases run in one 2-rank spawn; spawning per case re-imports vLLM and
diff -- vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py
@@ -0,0 +1,167 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""TP all-reduce + residual add + Gemma RMSNorm + consumer input quant.
+Calls FlashInfer's ``kARResidualRMSNormOut{FP8,FP4}Quant`` patterns directly
+(no torch.compile custom op). The kernel writes the bf16 normed activation
+(GDN's ``in_proj_ba`` reads it) next to the static FP8 / NVFP4 codes; its
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -125,6 +125,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` added +186/-0
  - runtime: `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` added +167/-0; `vllm/models/qwen3_5/nvidia/model.py` modified +69/-46
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66289 - [Bugfix][Qwen3.5] Replace FlashInfer GemmaRMSNorm JIT with Triton for arch<sm80

- 链接: https://github.com/vllm-project/vllm/pull/66289
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`；关联提交 `e19e540a9e5f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+128/-37，可读 patch 311 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +57/-12 (69 lines); hunks: -6,6 +6,9; -65,7 +68,7 @@ def _gemma_add_rms_norm_quant_kernel(; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant，涉及 `_gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant`；`tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +47/-5 (52 lines); hunks: -1,18 +1,17; -48,6 +47,10 @@ def _swizzled_sf_rows(sf: torch.Tensor, m: int, h: int) -> to...; symbols: _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_correctness，涉及 `_swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_correctness`；`vllm/models/qwen3_5/nvidia/model.py` modified +19/-5 (24 lines); hunks: -122,12 +122,18; -176,10 +182,12 @@ def _fused_gdn_gated_rms_norm_quant(; symbols: _fused_gdn_gated_rms_norm_quant, Qwen3_5RMSNorm, __init__, forward，涉及 `_fused_gdn_gated_rms_norm_quant, Qwen3_5RMSNorm, __init__`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +57/-12 (69 lines); hunks: -6,6 +6,9; -65,7 +68,7 @@ def _gemma_add_rms_norm_quant_kernel(; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant
  - `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +47/-5 (52 lines); hunks: -1,18 +1,17; -48,6 +47,10 @@ def _swizzled_sf_rows(sf: torch.Tensor, m: int, h: int) -> to...; symbols: _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_correctness
  - `vllm/models/qwen3_5/nvidia/model.py` modified +19/-5 (24 lines); hunks: -122,12 +122,18; -176,10 +182,12 @@ def _fused_gdn_gated_rms_norm_quant(; symbols: _fused_gdn_gated_rms_norm_quant, Qwen3_5RMSNorm, __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py
@@ -6,6 +6,9 @@
+`gemma_add_rms_norm` is the same kernel without the quant epilogue, used
+as the pre-SM80 fallback where flashinfer's norm module cannot JIT-build.
@@ -65,7 +68,7 @@ def _gemma_add_rms_norm_quant_kernel(
-    QUANT_NVFP4: tl.constexpr,
+    QUANT: tl.constexpr,  # "none" (plain norm) | "fp8" | "nvfp4"
@@ -91,7 +94,8 @@ def _gemma_add_rms_norm_quant_kernel(
diff -- tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py
@@ -1,18 +1,17 @@
-(flashinfer gemma norm, then scaled_fp8_quant / scaled_fp4_quant)."""
+(flashinfer gemma norm, then scaled_fp8_quant / scaled_fp4_quant), plus the
+unquantized `gemma_add_rms_norm` (pre-SM80 fallback) vs a naive fp32
+reference."""
-pytestmark = pytest.mark.skipif(
-    not current_platform.has_device_capability(100),
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -122,12 +122,18 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +57/-12; `vllm/models/qwen3_5/nvidia/model.py` modified +19/-5
  - tests: `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +47/-5
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64070 - [Recipe] Qwen3.5: keep configuration-specific content out of the guides

- 链接: https://github.com/vllm-project/vllm/pull/64070
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen3.5-0.8B.yaml`, `recipes/models/Qwen/Qwen3.5-122B-A10B.yaml`, `recipes/models/Qwen/Qwen3.5-27B.yaml`, `recipes/models/Qwen/Qwen3.5-2B.yaml`, `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` 等 8 个文件；关联提交 `9cb56aae70d0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+209/-602，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` modified +55/-145 (200 lines)；`recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` modified +40/-103 (143 lines)；`recipes/models/Qwen/Qwen3.5-122B-A10B.yaml` modified +33/-72 (105 lines)；`recipes/models/Qwen/Qwen3.5-27B.yaml` modified +28/-75 (103 lines)。
- 代码 diff 细节:
  - `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` modified +55/-145 (200 lines)
  - `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` modified +40/-103 (143 lines)
  - `recipes/models/Qwen/Qwen3.5-122B-A10B.yaml` modified +33/-72 (105 lines)
  - `recipes/models/Qwen/Qwen3.5-27B.yaml` modified +28/-75 (103 lines)
  - `recipes/models/Qwen/Qwen3.5-4B.yaml` modified +18/-73 (91 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml` modified +55/-145; `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` modified +40/-103; `recipes/models/Qwen/Qwen3.5-122B-A10B.yaml` modified +33/-72; `recipes/models/Qwen/Qwen3.5-27B.yaml` modified +28/-75; `recipes/models/Qwen/Qwen3.5-4B.yaml` modified +18/-73; `recipes/models/Qwen/Qwen3.5-9B.yaml` modified +24/-55
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/Qwen/Qwen3.5-397B-A17B.yaml`, `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml`, `recipes/models/Qwen/Qwen3.5-122B-A10B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #67393 - [Perf][Qwen3.5] Fuse dynamic per-token FP8 input quant into the Gemma add-RMSNorm

- 链接: https://github.com/vllm-project/vllm/pull/67393
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`；关联提交 `12e8576f6f41`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+154/-61，可读 patch 518 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +54/-19 (73 lines); hunks: -2,23 +2,39; -68,7 +84,7 @@ def _gemma_add_rms_norm_quant_kernel(; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant，涉及 `_gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant`；`tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` modified +34/-18 (52 lines); hunks: -2,7 +2,7; -39,6 +39,7 @@ def _worker(local_rank, world_size, port):; symbols: _worker, make_linear，涉及 `_worker, make_linear`；`tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +29/-8 (37 lines); hunks: -1,14 +1,20; -51,27 +57,34 @@ def _swizzled_sf_rows(sf: torch.Tensor, m: int, h: int) -> t...; symbols: _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain，涉及 `_swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain`；`vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +19/-6 (25 lines); hunks: -6,7 +6,9; -15,6 +17,7; symbols: fused_allreduce_gemma_rms_norm_quant，涉及 `fused_allreduce_gemma_rms_norm_quant`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +54/-19 (73 lines); hunks: -2,23 +2,39; -68,7 +84,7 @@ def _gemma_add_rms_norm_quant_kernel(; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant
  - `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` modified +34/-18 (52 lines); hunks: -2,7 +2,7; -39,6 +39,7 @@ def _worker(local_rank, world_size, port):; symbols: _worker, make_linear
  - `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +29/-8 (37 lines); hunks: -1,14 +1,20; -51,27 +57,34 @@ def _swizzled_sf_rows(sf: torch.Tensor, m: int, h: int) -> t...; symbols: _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain
  - `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +19/-6 (25 lines); hunks: -6,7 +6,9; -15,6 +17,7; symbols: fused_allreduce_gemma_rms_norm_quant
  - `vllm/models/qwen3_5/nvidia/model.py` modified +11/-6 (17 lines); hunks: -70,6 +70,7; -145,7 +146,7 @@ def _norm_quant_key(linear: nn.Module) -> QuantKey | None:; symbols: _norm_quant_key, forward_fused
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py
@@ -2,23 +2,39 @@
-Replaces `gemma_fused_add_rmsnorm` followed by a standalone static FP8
-(`scaled_fp8_quant`) or NVFP4 (`scaled_fp4_quant`) kernel. The quantized
-values are computed from the bf16-rounded normed activation with the same
-scale arithmetic as those kernels, so codes match the unfused chain.
+Replaces `gemma_fused_add_rmsnorm` followed by a standalone static FP8 or
+dynamic per-token FP8 (`scaled_fp8_quant`) or NVFP4 (`scaled_fp4_quant`)
diff -- tests/models/qwen3_5/test_fused_allreduce_norm_quant.py
@@ -2,7 +2,7 @@
-ModelOpt static FP8 and NVFP4 consumers.
+ModelOpt static FP8 and NVFP4 and compressed-tensors per-token FP8 consumers.
@@ -39,6 +39,7 @@ def _worker(local_rank, world_size, port):
+    from vllm.config.quantization import resolve_quantization_config
@@ -48,7 +49,11 @@ def _worker(local_rank, world_size, port):
+    from vllm.model_executor.layers.quantization.online.base import (
diff -- tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py
@@ -1,14 +1,20 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +54/-19; `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +19/-6; `vllm/models/qwen3_5/nvidia/model.py` modified +11/-6
  - tests: `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` modified +34/-18; `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +29/-8
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66866 - [Model] Support sequence parallelism with pipeline parallelism for Qwen3-Next, Qwen3.5 and DeepSeek-V2/V3

- 链接: https://github.com/vllm-project/vllm/pull/66866
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/nvidia/model.py`；关联提交 `107763852398`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+25/-14，可读 patch 103 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/nvidia/model.py` modified +8/-4 (12 lines); hunks: -297,9 +297,7 @@ def __init__(; -590,7 +588,8 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`；`vllm/model_executor/models/qwen3_5.py` modified +1/-3 (4 lines); hunks: -139,9 +139,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/nvidia/model.py` modified +8/-4 (12 lines); hunks: -297,9 +297,7 @@ def __init__(; -590,7 +588,8 @@ def forward(; symbols: __init__, forward
  - `vllm/model_executor/models/qwen3_5.py` modified +1/-3 (4 lines); hunks: -139,9 +139,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -297,9 +297,7 @@ def __init__(
-            parallel_config.use_sequence_parallel_moe
-            and parallel_config.pipeline_parallel_size == 1
-            and is_moe_layer
+            parallel_config.use_sequence_parallel_moe and is_moe_layer
@@ -590,7 +588,8 @@ def forward(
-            assert residual is None
diff -- vllm/model_executor/models/qwen3_5.py
@@ -139,9 +139,7 @@ def __init__(
-            parallel_config.use_sequence_parallel_moe
-            and parallel_config.pipeline_parallel_size == 1
-            and is_moe_layer
+            parallel_config.use_sequence_parallel_moe and is_moe_layer
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/nvidia/model.py` modified +8/-4; `vllm/model_executor/models/qwen3_5.py` modified +1/-3
- 验证与风险: runtime 路径改动集中在 `vllm/models/qwen3_5/nvidia/model.py`, `vllm/model_executor/models/qwen3_5.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #66320 - [ROCm][Model] Run Qwen3.5 on the eager breakable-graph model on MI355X

- 链接: https://github.com/vllm-project/vllm/pull/66320
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_amd_model.py`, `tests/models/test_qwen3_5.py`, `vllm/models/qwen3_5/__init__.py`, `vllm/models/qwen3_5/amd/__init__.py`, `vllm/models/qwen3_5/amd/model.py` 等 9 个文件；关联提交 `d48c4dfce391`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+1473/-27，可读 patch 1671 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/amd/model.py` added +990/-0 (990 lines); hunks: -0,0 +1,990; symbols: _fused_gdn_gated_rms_norm, Qwen3_5RMSNorm, __init__, forward，涉及 `_fused_gdn_gated_rms_norm, Qwen3_5RMSNorm, __init__`；`vllm/models/qwen3_5/amd/mtp.py` added +325/-0 (325 lines); hunks: -0,0 +1,325; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward，涉及 `Qwen3_5MultiTokenPredictor, __init__, embed_input_ids`；`tests/models/qwen3_5/test_amd_model.py` added +59/-0 (59 lines); hunks: -0,0 +1,59; symbols: test_models，涉及 `test_models`；`tests/models/test_qwen3_5.py` modified +16/-7 (23 lines); hunks: -1,30 +1,39; -34,8 +43,8 @@ def test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrappe...; symbols: test_qwen3_5_models_use_platform_specific_implementation, test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrapper, test_qwen3_5_platform_models_do_not_use_torch_compile_wrapper, test_qwen3_5_legacy_models_keep_torch_compile_wrapper，涉及 `test_qwen3_5_models_use_platform_specific_implementation, test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrapper, test_qwen3_5_platform_models_do_not_use_torch_compile_wrapper`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/amd/model.py` added +990/-0 (990 lines); hunks: -0,0 +1,990; symbols: _fused_gdn_gated_rms_norm, Qwen3_5RMSNorm, __init__, forward
  - `vllm/models/qwen3_5/amd/mtp.py` added +325/-0 (325 lines); hunks: -0,0 +1,325; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward
  - `tests/models/qwen3_5/test_amd_model.py` added +59/-0 (59 lines); hunks: -0,0 +1,59; symbols: test_models
  - `tests/models/test_qwen3_5.py` modified +16/-7 (23 lines); hunks: -1,30 +1,39; -34,8 +43,8 @@ def test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrappe...; symbols: test_qwen3_5_models_use_platform_specific_implementation, test_qwen3_5_nvidia_models_do_not_use_torch_compile_wrapper, test_qwen3_5_platform_models_do_not_use_torch_compile_wrapper, test_qwen3_5_legacy_models_keep_torch_compile_wrapper
  - `vllm/models/qwen3_5/__init__.py` modified +14/-4 (18 lines); hunks: -2,10 +2,10; -22,6 +22,16
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/amd/model.py
@@ -0,0 +1,990 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The vLLM team.
+# Copyright 2025 The Qwen Team.
+# Copyright 2025 The HuggingFace Inc. team.
+# All rights reserved.
diff -- vllm/models/qwen3_5/amd/mtp.py
@@ -0,0 +1,325 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Qwen3_5 MTP model."""
+from collections.abc import Iterable
+import torch
+from torch import nn
diff -- tests/models/qwen3_5/test_amd_model.py
@@ -0,0 +1,59 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/amd/model.py` added +990/-0; `vllm/models/qwen3_5/amd/mtp.py` added +325/-0; `vllm/models/qwen3_5/__init__.py` modified +14/-4; `vllm/models/qwen3_5/amd/__init__.py` added +2/-0; `vllm/models/qwen3_5/common/__init__.py` added +2/-0; `vllm/models/qwen3_5/nvidia/model.py` modified +1/-1
  - tests: `tests/models/qwen3_5/test_amd_model.py` added +59/-0; `tests/models/test_qwen3_5.py` modified +16/-7
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_amd_model.py`, `tests/models/test_qwen3_5.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64687 - [Models][XPU] Port eager Qwen3.5 models and fuse MoE decode

- 链接: https://github.com/vllm-project/vllm/pull/64687
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/xpu_specialized_decode/__init__.py`, `tests/models/qwen3_5/xpu_specialized_decode/test_integration.py`, `tests/models/test_qwen3_5.py`, `vllm/models/qwen3_5/__init__.py`, `vllm/models/qwen3_5/xpu/__init__.py` 等 15 个文件；关联提交 `dd60cb85406e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+2783/-31，可读 patch 2934 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/xpu/model.py` added +857/-0 (857 lines); hunks: -0,0 +1,857; symbols: Qwen3_5SparseMoeBlock, _xpu_moe_shared_fused_plan, forward, Qwen3_5DecoderLayer，涉及 `Qwen3_5SparseMoeBlock, _xpu_moe_shared_fused_plan, forward`；`tests/models/qwen3_5/xpu_specialized_decode/test_integration.py` added +564/-0 (564 lines); hunks: -0,0 +1,564; symbols: _KernelUpdateInfo, _InProcessKernelTransferEngine, init_transfer_engine, start_weight_update，涉及 `_KernelUpdateInfo, _InProcessKernelTransferEngine, init_transfer_engine`；`vllm/models/qwen3_5/xpu/mtp.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward，涉及 `Qwen3_5MultiTokenPredictor, __init__, embed_input_ids`；`vllm/models/qwen3_5/xpu/specialized_decode/weights.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: get_weights, prepare_weights，涉及 `get_weights, prepare_weights`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/xpu/model.py` added +857/-0 (857 lines); hunks: -0,0 +1,857; symbols: Qwen3_5SparseMoeBlock, _xpu_moe_shared_fused_plan, forward, Qwen3_5DecoderLayer
  - `tests/models/qwen3_5/xpu_specialized_decode/test_integration.py` added +564/-0 (564 lines); hunks: -0,0 +1,564; symbols: _KernelUpdateInfo, _InProcessKernelTransferEngine, init_transfer_engine, start_weight_update
  - `vllm/models/qwen3_5/xpu/mtp.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward
  - `vllm/models/qwen3_5/xpu/specialized_decode/weights.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: get_weights, prepare_weights
  - `vllm/models/qwen3_5/xpu/specialized_decode/moe.py` added +168/-0 (168 lines); hunks: -0,0 +1,168; symbols: FusedMoeDecode, __init__, _binding, bindings_match
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/xpu/model.py
@@ -0,0 +1,857 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright 2025 The vLLM team.
+# Copyright 2025 The Qwen Team.
+# Copyright 2025 The HuggingFace Inc. team.
+# All rights reserved.
diff -- tests/models/qwen3_5/xpu_specialized_decode/test_integration.py
@@ -0,0 +1,564 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import os
+from dataclasses import dataclass
+import pytest
+import torch
diff -- vllm/models/qwen3_5/xpu/mtp.py
@@ -0,0 +1,288 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/xpu/model.py` added +857/-0; `vllm/models/qwen3_5/xpu/mtp.py` added +288/-0; `vllm/models/qwen3_5/xpu/specialized_decode/weights.py` added +192/-0; `vllm/models/qwen3_5/xpu/specialized_decode/moe.py` added +168/-0; `vllm/models/qwen3_5/xpu/specialized_decode/README.md` added +162/-0; `vllm/models/qwen3_5/xpu/specialized_decode/config.py` added +153/-0
  - tests: `tests/models/qwen3_5/xpu_specialized_decode/test_integration.py` added +564/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/xpu_specialized_decode/test_integration.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67414 - [Bugfix][Quantization] Remove the Qwen3.5 MTP draft quantization workaround

- 链接: https://github.com/vllm-project/vllm/pull/67414
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/models/qwen3_5/nvidia/mtp.py`；关联提交 `bd95fa0e689f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+37/-22，可读 patch 101 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5_mtp.py` modified +0/-11 (11 lines); hunks: -106,16 +106,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -124,7 +114,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`；`vllm/models/qwen3_5/nvidia/mtp.py` modified +0/-11 (11 lines); hunks: -85,16 +85,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -103,7 +93,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5_mtp.py` modified +0/-11 (11 lines); hunks: -106,16 +106,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -124,7 +114,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `vllm/models/qwen3_5/nvidia/mtp.py` modified +0/-11 (11 lines); hunks: -85,16 +85,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -103,7 +93,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -106,16 +106,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        # GPTQ: quantized checkpoints may exclude MTP from quantization via
-        # quantization_config.dynamic with "-:pattern" entries. When detected,
-        # disable quantization for MTP layers so they use unquantized params.
-        original_quant = vllm_config.quant_config
-        if quant_config and quant_config.get_name() not in ("modelopt_fp4",):
-            hf_qc = getattr(model_config.hf_config, "quantization_config", None)
diff -- vllm/models/qwen3_5/nvidia/mtp.py
@@ -85,16 +85,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        # GPTQ: quantized checkpoints may exclude MTP from quantization via
-        # quantization_config.dynamic with "-:pattern" entries. When detected,
-        # disable quantization for MTP layers so they use unquantized params.
-        original_quant = vllm_config.quant_config
-        if quant_config and quant_config.get_name() not in ("modelopt_fp4",):
-            hf_qc = getattr(model_config.hf_config, "quantization_config", None)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5_mtp.py` modified +0/-11; `vllm/models/qwen3_5/nvidia/mtp.py` modified +0/-11
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/models/qwen3_5/nvidia/mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #69314 - [XPU][Qwen3.5] Support sequence parallelism with pipeline parallelism

- 链接: https://github.com/vllm-project/vllm/pull/69314
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/qwen3_5/xpu/model.py`；关联提交 `a0c1f162f4de`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-4，可读 patch 33 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/xpu/model.py` modified +8/-4 (12 lines); hunks: -156,9 +156,7 @@ def __init__(; -346,7 +344,8 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/xpu/model.py` modified +8/-4 (12 lines); hunks: -156,9 +156,7 @@ def __init__(; -346,7 +344,8 @@ def forward(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/xpu/model.py
@@ -156,9 +156,7 @@ def __init__(
-            parallel_config.use_sequence_parallel_moe
-            and parallel_config.pipeline_parallel_size == 1
-            and is_moe_layer
+            parallel_config.use_sequence_parallel_moe and is_moe_layer
@@ -346,7 +344,8 @@ def forward(
-            assert residual is None
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/xpu/model.py` modified +8/-4
- 验证与风险: runtime 路径改动集中在 `vllm/models/qwen3_5/xpu/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #70598 - [Recipes][XPU] Fix Qwen3.5 GPTQ-Int4 serving configurations on Intel Arc Pro B70

- 链接: https://github.com/vllm-project/vllm/pull/70598
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen3.5-27B.yaml`, `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml`；关联提交 `5474bd1bc8a1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+22/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/Qwen/Qwen3.5-27B.yaml` modified +20/-0 (20 lines)；`recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` modified +2/-0 (2 lines)。
- 代码 diff 细节:
  - `recipes/models/Qwen/Qwen3.5-27B.yaml` modified +20/-0 (20 lines)
  - `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` modified +2/-0 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/Qwen/Qwen3.5-27B.yaml` modified +20/-0; `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml` modified +2/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/Qwen/Qwen3.5-27B.yaml`, `recipes/models/Qwen/Qwen3.5-35B-A3B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #70784 - [Bugfix][Model] Initialize video pruning state for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/70784
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/xpu/model.py`；关联提交 `cd7499201457`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+9/-36，可读 patch 108 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/qwen3_5.py` modified +2/-8 (10 lines); hunks: -506,10 +506,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -732,10 +729,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/models/qwen3_5/amd/model.py` modified +2/-8 (10 lines); hunks: -762,10 +762,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -971,10 +968,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`；`vllm/models/qwen3_5/nvidia/model.py` modified +2/-8 (10 lines); hunks: -866,10 +866,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -1075,10 +1072,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__，涉及 `__init__`；`vllm/models/qwen3_5/xpu/model.py` modified +2/-8 (10 lines); hunks: -617,10 +617,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -823,10 +820,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/qwen3_5.py` modified +2/-8 (10 lines); hunks: -506,10 +506,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -732,10 +729,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/qwen3_5/amd/model.py` modified +2/-8 (10 lines); hunks: -762,10 +762,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -971,10 +968,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/qwen3_5/nvidia/model.py` modified +2/-8 (10 lines); hunks: -866,10 +866,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -1075,10 +1072,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__
  - `vllm/models/qwen3_5/xpu/model.py` modified +2/-8 (10 lines); hunks: -617,10 +617,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -823,10 +820,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -506,10 +506,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
-        self.is_multimodal_pruning_enabled = (
-            multimodal_config.is_multimodal_pruning_enabled()
-        )
-        self.video_pruning_rate = self.multimodal_config.video_pruning_rate
+        self._init_video_pruning(multimodal_config)
@@ -732,10 +729,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
diff -- vllm/models/qwen3_5/amd/model.py
@@ -762,10 +762,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
-        self.is_multimodal_pruning_enabled = (
-            multimodal_config.is_multimodal_pruning_enabled()
-        )
-        self.video_pruning_rate = self.multimodal_config.video_pruning_rate
+        self._init_video_pruning(multimodal_config)
@@ -971,10 +968,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -866,10 +866,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/qwen3_5.py` modified +2/-8; `vllm/models/qwen3_5/amd/model.py` modified +2/-8; `vllm/models/qwen3_5/nvidia/model.py` modified +2/-8; `vllm/models/qwen3_5/xpu/model.py` modified +2/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #70028 - [Perf] Qwen3.5: fuse block-FP8 (group-128) input quant into the input RMSNorm

- 链接: https://github.com/vllm-project/vllm/pull/70028
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`；关联提交 `f065fb601f2c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+129/-12，可读 patch 288 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +70/-0 (70 lines); hunks: -11,6 +11,7; -133,6 +134,75 @@ def test_gemma_add_rms_norm_quant_matches_chain(; symbols: test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_group128_quant_matches_chain，涉及 `test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_group128_quant_matches_chain`；`vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +44/-10 (54 lines); hunks: -3,10 +3,11; -16,6 +17,7; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant，涉及 `_gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant`；`vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +10/-1 (11 lines); hunks: -27,8 +27,12; -136,7 +140,7 @@ def fused_allreduce_gemma_rms_norm_quant(; symbols: fused_allreduce_gemma_rms_norm_quant，涉及 `fused_allreduce_gemma_rms_norm_quant`；`vllm/models/qwen3_5/nvidia/model.py` modified +5/-1 (6 lines); hunks: -69,6 +69,7; -148,6 +149,9 @@ def _norm_quant_key(linear: nn.Module) -> QuantKey | None:; symbols: _norm_quant_key, forward_fused，涉及 `_norm_quant_key, forward_fused`。
- 代码 diff 细节:
  - `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +70/-0 (70 lines); hunks: -11,6 +11,7; -133,6 +134,75 @@ def test_gemma_add_rms_norm_quant_matches_chain(; symbols: test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_group128_quant_matches_chain
  - `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +44/-10 (54 lines); hunks: -3,10 +3,11; -16,6 +17,7; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant
  - `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +10/-1 (11 lines); hunks: -27,8 +27,12; -136,7 +140,7 @@ def fused_allreduce_gemma_rms_norm_quant(; symbols: fused_allreduce_gemma_rms_norm_quant
  - `vllm/models/qwen3_5/nvidia/model.py` modified +5/-1 (6 lines); hunks: -69,6 +69,7; -148,6 +149,9 @@ def _norm_quant_key(linear: nn.Module) -> QuantKey | None:; symbols: _norm_quant_key, forward_fused
- 关键代码摘录:

```diff
diff -- tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py
@@ -11,6 +11,7 @@
+    kFp8Dynamic128Sym,
@@ -133,6 +134,75 @@ def test_gemma_add_rms_norm_quant_matches_chain(
+# 2048 / 4096: Qwen3.6-35B-A3B / Qwen3.5-397B-A17B hidden sizes; 5120: not a
+# power of 2 (40 groups of 128).
+@pytest.mark.parametrize("H", [2048, 4096, 5120])
+@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
diff -- vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py
@@ -3,10 +3,11 @@
-dynamic per-token FP8 (`scaled_fp8_quant`) or NVFP4 (`scaled_fp4_quant`)
-kernel. The quantized values are computed from the bf16-rounded normed
-activation with the same scale arithmetic as those kernels, so codes match
-the unfused chain.
+dynamic per-token FP8 (`scaled_fp8_quant`), dynamic per-token-group-128 FP8
+(`per_token_group_quant_fp8`, block-FP8 checkpoints) or NVFP4
diff -- vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py
@@ -27,8 +27,12 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +70/-0
  - runtime: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +44/-10; `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +10/-1; `vllm/models/qwen3_5/nvidia/model.py` modified +5/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #61644 - [Qwen3.5][XPU] Support sequence parallelism with fused all-gather/reduce-scatter GEMMs

- 链接: https://github.com/vllm-project/vllm/pull/61644
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_sequence_parallel.py`, `vllm/models/qwen3_5/xpu/model.py`, `vllm/models/qwen3_5/xpu/ops/__init__.py`, `vllm/models/qwen3_5/xpu/ops/ag_gemm.py`, `vllm/models/qwen3_5/xpu/ops/gemm_rs.py`；关联提交 `7540aa478e14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+350/-12，可读 patch 464 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/xpu/model.py` modified +130/-12 (142 lines); hunks: -37,12 +37,19; -101,11 +108,17; symbols: forward, get_full_num_tokens, is_residual_sp_active, Qwen3_5NextAttention，涉及 `forward, get_full_num_tokens, is_residual_sp_active`；`vllm/models/qwen3_5/xpu/ops/ag_gemm.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _has_fused_all_gather_matmul, AgGemm, can_run, __call__，涉及 `_has_fused_all_gather_matmul, AgGemm, can_run`；`tests/models/qwen3_5/test_sequence_parallel.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: _count_fused_all_gathers, counted, _fused_all_gathers, test_tp_sp_generation，涉及 `_count_fused_all_gathers, counted, _fused_all_gathers`；`vllm/models/qwen3_5/xpu/ops/gemm_rs.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: GemmRs, can_run, __call__, get_gemm_rs，涉及 `GemmRs, can_run, __call__`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/xpu/model.py` modified +130/-12 (142 lines); hunks: -37,12 +37,19; -101,11 +108,17; symbols: forward, get_full_num_tokens, is_residual_sp_active, Qwen3_5NextAttention
  - `vllm/models/qwen3_5/xpu/ops/ag_gemm.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _has_fused_all_gather_matmul, AgGemm, can_run, __call__
  - `tests/models/qwen3_5/test_sequence_parallel.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: _count_fused_all_gathers, counted, _fused_all_gathers, test_tp_sp_generation
  - `vllm/models/qwen3_5/xpu/ops/gemm_rs.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: GemmRs, can_run, __call__, get_gemm_rs
  - `vllm/models/qwen3_5/xpu/ops/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/xpu/model.py
@@ -37,12 +37,19 @@
-from vllm.config import MultiModalConfig, VllmConfig
+import vllm.envs as envs
+from vllm.config import (
+    CUDAGraphMode,
+    MultiModalConfig,
+    VllmConfig,
diff -- vllm/models/qwen3_5/xpu/ops/ag_gemm.py
@@ -0,0 +1,86 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from functools import lru_cache
+import torch
+from vllm.model_executor.layers.linear import (
+    ColumnParallelLinear,
diff -- tests/models/qwen3_5/test_sequence_parallel.py
@@ -0,0 +1,78 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/xpu/model.py` modified +130/-12; `vllm/models/qwen3_5/xpu/ops/ag_gemm.py` added +86/-0; `vllm/models/qwen3_5/xpu/ops/gemm_rs.py` added +37/-0; `vllm/models/qwen3_5/xpu/ops/__init__.py` added +2/-0
  - tests: `tests/models/qwen3_5/test_sequence_parallel.py` added +78/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_sequence_parallel.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #73071 - [CI] Move the OmniEVIE tests into their own module so the ColQwen3.5 …

- 链接: https://github.com/vllm-project/vllm/pull/73071
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/pooling/test_colqwen3_5.py`；关联提交 `b088dbb151bf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+177/-171，可读 patch 362 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +0/-171 (171 lines); hunks: -9,13 +9,8; -239,169 +234,3 @@ def test_colqwen3_5_encoder_only_attention_has_no_kv_cache...; symbols: test_colqwen3_5_encoder_only_attention_has_no_kv_cache_spec, omnievie_model, test_omnievie_token_embeddings_use_normalized_prefix, test_omnievie_token_embedding_attends_to_suffix，涉及 `test_colqwen3_5_encoder_only_attention_has_no_kv_cache_spec, omnievie_model, test_omnievie_token_embeddings_use_normalized_prefix`。
- 代码 diff 细节:
  - `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +0/-171 (171 lines); hunks: -9,13 +9,8; -239,169 +234,3 @@ def test_colqwen3_5_encoder_only_attention_has_no_kv_cache...; symbols: test_colqwen3_5_encoder_only_attention_has_no_kv_cache_spec, omnievie_model, test_omnievie_token_embeddings_use_normalized_prefix, test_omnievie_token_embedding_attends_to_suffix
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/pooling/test_colqwen3_5.py
@@ -9,13 +9,8 @@
-import numpy as np
-import torch.nn.functional as F
-from PIL import Image
-from vllm import PoolingParams
@@ -239,169 +234,3 @@ def test_colqwen3_5_encoder_only_attention_has_no_kv_cache_spec() -> None:
-@pytest.fixture(scope="module")
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/pooling/test_colqwen3_5.py` modified +0/-171
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/pooling/test_colqwen3_5.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #72990 - [Perf][Qwen3.5] Fuse dynamic per-token INT8 input quant into Gemma add-RMSNorm

- 链接: https://github.com/vllm-project/vllm/pull/72990
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`；关联提交 `5bd642bd42d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+146/-49，可读 patch 439 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +47/-12 (59 lines); hunks: -2,8 +2,8; -14,14 +14,15; symbols: _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_group128_quant_matches_chain，涉及 `_swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_group128_quant_matches_chain`；`vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +35/-14 (49 lines); hunks: -2,12 +2,12; -20,6 +20,7; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant，涉及 `_gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant`；`vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +13/-8 (21 lines); hunks: -6,9 +6,9; -34,6 +34,7; symbols: fused_allreduce_gemma_rms_norm_quant，涉及 `fused_allreduce_gemma_rms_norm_quant`；`vllm/models/qwen3_5/nvidia/model.py` modified +3/-2 (5 lines); hunks: -72,6 +72,7; -147,7 +148,7 @@ def _norm_quant_key(linear: nn.Module) -> QuantKey | None:; symbols: _norm_quant_key, forward_fused，涉及 `_norm_quant_key, forward_fused`。
- 代码 diff 细节:
  - `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +47/-12 (59 lines); hunks: -2,8 +2,8; -14,14 +14,15; symbols: _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain, test_gemma_add_rms_norm_group128_quant_matches_chain
  - `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +35/-14 (49 lines); hunks: -2,12 +2,12; -20,6 +20,7; symbols: _gemma_add_rms_norm_quant_kernel, gemma_add_rms_norm_quant
  - `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +13/-8 (21 lines); hunks: -6,9 +6,9; -34,6 +34,7; symbols: fused_allreduce_gemma_rms_norm_quant
  - `vllm/models/qwen3_5/nvidia/model.py` modified +3/-2 (5 lines); hunks: -72,6 +72,7; -147,7 +148,7 @@ def _norm_quant_key(linear: nn.Module) -> QuantKey | None:; symbols: _norm_quant_key, forward_fused
- 关键代码摘录:

```diff
diff -- tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py
@@ -2,8 +2,8 @@
-scaled_fp4_quant), plus the unquantized `gemma_add_rms_norm` (pre-SM80
-fallback) vs a naive fp32 reference."""
+scaled_int8_quant / scaled_fp4_quant), plus the unquantized `gemma_add_rms_norm`
+(pre-SM80 fallback) vs a naive fp32 reference."""
@@ -14,14 +14,15 @@
+    kInt8DynamicTokenSym,
diff -- vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py
@@ -2,12 +2,12 @@
-Replaces `gemma_fused_add_rmsnorm` followed by a standalone static FP8 or
+Replaces `gemma_fused_add_rmsnorm` followed by a standalone static FP8,
-(`per_token_group_quant_fp8`, block-FP8 checkpoints) or NVFP4
-(`scaled_fp4_quant`) kernel. The quantized values are computed from the
-bf16-rounded normed activation with the same scale arithmetic as those
-kernels, so codes match the unfused chain.
diff -- vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py
@@ -6,9 +6,9 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +47/-12
  - runtime: `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +35/-14; `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +13/-8; `vllm/models/qwen3_5/nvidia/model.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #72624 - [Bugfix][XPU] Fix draft step routing and local argmax for Qwen3.5 MTP

- 链接: https://github.com/vllm-project/vllm/pull/72624
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/qwen3_5/xpu/mtp.py`；关联提交 `080618df55d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+14/-2，可读 patch 32 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/qwen3_5/xpu/mtp.py` modified +14/-2 (16 lines); hunks: -245,10 +245,15 @@ def forward( # type: ignore[override]; -259,6 +264,13 @@ def compute_logits(; symbols: forward, compute_logits, get_top_tokens, is_unused_checkpoint_weight，涉及 `forward, compute_logits, get_top_tokens`。
- 代码 diff 细节:
  - `vllm/models/qwen3_5/xpu/mtp.py` modified +14/-2 (16 lines); hunks: -245,10 +245,15 @@ def forward( # type: ignore[override]; -259,6 +264,13 @@ def compute_logits(; symbols: forward, compute_logits, get_top_tokens, is_unused_checkpoint_weight
- 关键代码摘录:

```diff
diff -- vllm/models/qwen3_5/xpu/mtp.py
@@ -245,10 +245,15 @@ def forward(  # type: ignore[override]
-        **kwargs: object,
+        spec_step_idx: int = 0,
-            input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds
+            input_ids,
+            positions,
+            hidden_states,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/qwen3_5/xpu/mtp.py` modified +14/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/qwen3_5/xpu/mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #74099 - [Bugfix] Do not initialize CUDA when importing Qwen3.5 models

- 链接: https://github.com/vllm-project/vllm/pull/74099
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/mtp.py`；关联提交 `9ccb0961074f`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+24/-9，可读补丁 90 行。

- `vllm/models/qwen3_5/nvidia/model.py` modified +20/-6 (26 lines); hunks: -44,10 +44,6; -132,7 +128,6; symbols: forward_fused, __init__, forward
- `vllm/models/qwen3_5/nvidia/mtp.py` modified +4/-3 (7 lines); hunks: -11,9 +11,6; -141,6 +138,10 @@ def forward(; symbols: forward

```diff
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -44,10 +44,6 @@
-from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
-    flashinfer_trtllm_fused_allreduce_norm,
-    fused_allreduce_gemma_rms_norm,
-)
@@ -132,7 +128,6 @@
-from .ops.fused_allreduce_norm_quant import fused_allreduce_gemma_rms_norm_quant
diff -- vllm/models/qwen3_5/nvidia/mtp.py
@@ -11,9 +11,6 @@
-from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
-    fused_allreduce_gemma_rms_norm,
-)
@@ -141,6 +138,10 @@ def forward(
+            from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
+                fused_allreduce_gemma_rms_norm,
```

### PR #73785 - [Bugfix][Model] Initialize marker embeddings for Qwen3.5 encoder-only pruning

- 链接: https://github.com/vllm-project/vllm/pull/73785
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/xpu/model.py`；关联提交 `33adfb3a5d32`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+40/-8，可读补丁 153 行。

- `vllm/model_executor/models/qwen3_5.py` modified +2/-0 (2 lines); hunks: -524,6 +524,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -747,6 +748,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- `vllm/models/qwen3_5/amd/model.py` modified +2/-0 (2 lines); hunks: -778,6 +778,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -984,6 +985,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- `vllm/models/qwen3_5/nvidia/model.py` modified +2/-0 (2 lines); hunks: -896,6 +896,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -1102,6 +1103,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- `vllm/models/qwen3_5/xpu/model.py` modified +2/-0 (2 lines); hunks: -749,6 +749,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -952,6 +953,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__

```diff
diff -- vllm/model_executor/models/qwen3_5.py
@@ -524,6 +524,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)
@@ -747,6 +748,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)
diff -- vllm/models/qwen3_5/amd/model.py
@@ -778,6 +778,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)
@@ -984,6 +985,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)
diff -- vllm/models/qwen3_5/nvidia/model.py
@@ -896,6 +896,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)
@@ -1102,6 +1103,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)
diff -- vllm/models/qwen3_5/xpu/model.py
@@ -749,6 +749,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
+        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)
```

### PR #76110 - [Quantization][Humming] Support QuantizedActivation fusion for Humming linears and Qwen3.5 norms

- 链接: https://github.com/vllm-project/vllm/pull/76110
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`, `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py`；关联提交 `10977f19be58`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+705/-180，可读补丁 1612 行。

- `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` modified +96/-43 (139 lines); hunks: -5,9 +5,10; -18,10 +19,12; symbols: _cvt_e2m1x2, _swizzled_128x4_off, _gemma_add_rms_norm_quant_kernel
- `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` modified +64/-24 (88 lines); hunks: -1,20 +1,22; -56,25 +58,43 @@ def _swizzled_sf_rows(sf: torch.Tensor, m: int, h: int) -> t...; symbols: _swizzled_sf_rows, test_gemma_add_rms_norm_quant_matches_chain
- `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` modified +65/-19 (84 lines); hunks: -1,8 +1,8; -19,7 +19,7; symbols: _worker, make_linear
- `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +37/-22 (59 lines); hunks: -3,12 +3,9; -30,11 +27,17; symbols: fused_allreduce_gemma_rms_norm_quant
- `vllm/models/qwen3_5/nvidia/model.py` modified +32/-26 (58 lines); hunks: -48,6 +48,7; -65,10 +66,10; symbols: _norm_quant_key, _norm_quant_spec, _fused_gdn_gated_rms_norm_quant, forward_fused

```diff
diff -- vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py
@@ -5,9 +5,10 @@
-(`scaled_int8_quant`), or NVFP4 (`scaled_fp4_quant`) kernel. The quantized
-values are computed from the bf16-rounded normed activation with the same
-scale arithmetic as those kernels, so codes match the unfused chain.
+(`scaled_int8_quant`), NVFP4 (`scaled_fp4_quant`), or MXFP8
+(`mxfp8_e4m3_quantize`) kernel. The quantized values are computed from the
+bf16-rounded normed activation with the same scale arithmetic as those kernels,
diff -- tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py
@@ -1,20 +1,22 @@
-(flashinfer gemma norm, then static or per-token scaled_fp8_quant /
-scaled_int8_quant / scaled_fp4_quant), plus the unquantized `gemma_add_rms_norm`
-(pre-SM80 fallback) vs a naive fp32 reference."""
+(flashinfer gemma norm, then static/per-token/group FP8, INT8, NVFP4, or MXFP8
+quantization), plus the unquantized `gemma_add_rms_norm` (pre-SM80 fallback)
+vs a naive fp32 reference."""
diff -- tests/models/qwen3_5/test_fused_allreduce_norm_quant.py
@@ -1,8 +1,8 @@
```

### PR #75182 - [Bugfix][Model] Load Qwen3.5 pooling checkpoints saved by Transformers

- 链接: https://github.com/vllm-project/vllm/pull/75182
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_qwen3_5.py`, `vllm/model_executor/models/qwen3_5.py`, `vllm/models/qwen3_5/amd/model.py`, `vllm/models/qwen3_5/nvidia/model.py`, `vllm/models/qwen3_5/xpu/model.py`；关联提交 `ef8e00a5e060`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+78/-4，可读补丁 160 行。

- `tests/models/test_qwen3_5.py` modified +28/-0 (28 lines); hunks: -73,3 +73,31 @@ def test_clef_flash_uses_checkpoint_ssm_dtype(tmp_path):; symbols: test_clef_flash_uses_checkpoint_ssm_dtype, test_qwen3_5_text_only_mapper_accepts_vl_checkpoint
- `vllm/model_executor/models/qwen3_5.py` modified +9/-1 (10 lines); hunks: -327,8 +327,16 @@ class Qwen3_5ForCausalLMBase(; symbols: Qwen3_5ForCausalLMBase, __init__
- `vllm/models/qwen3_5/amd/model.py` modified +9/-1 (10 lines); hunks: -578,8 +578,16 @@ class Qwen3_5ForCausalLMBase(; symbols: Qwen3_5ForCausalLMBase, __init__
- `vllm/models/qwen3_5/nvidia/model.py` modified +9/-1 (10 lines); hunks: -696,8 +696,16 @@ class Qwen3_5ForCausalLMBase(; symbols: Qwen3_5ForCausalLMBase, __init__
- `vllm/models/qwen3_5/xpu/model.py` modified +9/-1 (10 lines); hunks: -545,8 +545,16 @@ def get_model_state_cls(self) -> type:; symbols: get_model_state_cls, __init__

```diff
diff -- tests/models/test_qwen3_5.py
@@ -73,3 +73,31 @@ def test_clef_flash_uses_checkpoint_ssm_dtype(tmp_path):
+@pytest.mark.parametrize(
+    "module",
+    [
+        "vllm.model_executor.models.qwen3_5",
+        "vllm.models.qwen3_5.nvidia.model",
+        "vllm.models.qwen3_5.xpu.model",
diff -- vllm/model_executor/models/qwen3_5.py
@@ -327,8 +327,16 @@ class Qwen3_5ForCausalLMBase(
+    # Pooling checkpoints saved from the VL classes also carry the vision tower,
+    # and the bare `Qwen3_5Model` layout has no leading `model.`.
-        orig_to_new_prefix={"model.language_model.": "model.", "mtp.": None},
+        orig_to_new_prefix={
+            "model.language_model.": "model.",
+            "model.visual.": None,
diff -- vllm/models/qwen3_5/amd/model.py
@@ -578,8 +578,16 @@ class Qwen3_5ForCausalLMBase(
```

### PR #76590 - [Perf][Qwen3.5] Quantize MXFP8 inside FlashInfer's fused all-reduce norm

- 链接: https://github.com/vllm-project/vllm/pull/76590
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py`, `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py`；关联提交 `0eca8df08165`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+20/-13，可读补丁 69 行。

- `vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py` modified +14/-11 (25 lines); hunks: -2,10 +2,9; -27,9 +26,6; symbols: fused_allreduce_gemma_rms_norm_quant
- `tests/models/qwen3_5/test_fused_allreduce_norm_quant.py` modified +6/-2 (8 lines); hunks: -182,9 +182,13 @@ def run_one(case, allreduce, num_tokens):; symbols: run_one

```diff
diff -- vllm/models/qwen3_5/nvidia/ops/fused_allreduce_norm_quant.py
@@ -2,10 +2,9 @@
-Calls FlashInfer's `kARResidualRMSNormOut{FP8,FP4}Quant` patterns directly
-(no torch.compile custom op) for static FP8 and NVFP4; dynamic FP8/INT8 and
-MXFP8 have no fused FlashInfer AR+quant pattern and run FlashInfer AR+norm
-followed by the standalone quantizer.
+Calls FlashInfer's `kARResidualRMSNormOut{FP8,FP4,MXFP8}Quant` patterns directly
+(no torch.compile custom op) for static FP8, NVFP4 and MXFP8; dynamic FP8/INT8
diff -- tests/models/qwen3_5/test_fused_allreduce_norm_quant.py
@@ -182,9 +182,13 @@ def run_one(case, allreduce, num_tokens):
-            assert torch.equal(qa.scale, ref_sf)
+            # Swizzled padding rows, which FlashInfer's AR kernel does not write.
+            padding = ref_sf == 0
+            assert torch.equal(qa.scale.masked_fill(padding, 0), ref_sf)
-            if not allreduce and not swizzled:
+            if swizzled or not allreduce:
```

### PR #68286 - [Bugfix][Spec Decode] Fail when a Qwen3.5 MTP checkpoint has no mtp.* weights

- 链接: https://github.com/vllm-project/vllm/pull/68286
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py`, `vllm/model_executor/models/qwen3_5_mtp.py`, `vllm/models/qwen3_5/amd/mtp.py`, `vllm/models/qwen3_5/nvidia/mtp.py`, `vllm/models/qwen3_5/xpu/mtp.py`；关联提交 `62c3bfea93fb`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+95/-4，可读补丁 206 行。

- `vllm/model_executor/models/qwen3_5_mtp.py` modified +13/-1 (14 lines); hunks: -17,6 +17,7; -292,18 +293,29 @@ def is_unused_checkpoint_weight(self, name: str) -> bool:; symbols: is_unused_checkpoint_weight, load_weights, remap_weight_names, Qwen3_5MoeMTP
- `vllm/models/qwen3_5/amd/mtp.py` modified +13/-1 (14 lines); hunks: -21,6 +21,7; -302,18 +303,29 @@ def is_unused_checkpoint_weight(self, name: str) -> bool:; symbols: is_unused_checkpoint_weight, load_weights, remap_weight_names, Qwen3_5MoeMTP
- `vllm/models/qwen3_5/nvidia/mtp.py` modified +13/-1 (14 lines); hunks: -17,6 +17,7; -259,18 +260,29 @@ def is_unused_checkpoint_weight(self, name: str) -> bool:; symbols: is_unused_checkpoint_weight, load_weights, remap_weight_names, Qwen3_5MoeMTP
- `vllm/models/qwen3_5/xpu/mtp.py` modified +13/-1 (14 lines); hunks: -18,6 +18,7; -296,18 +297,29 @@ def is_unused_checkpoint_weight(self, name: str) -> bool:; symbols: is_unused_checkpoint_weight, load_weights, remap_weight_names, Qwen3_5MoeMTP
- `tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py` modified +43/-0 (43 lines); hunks: -133,6 +133,49 @@ def test_mtp_draft_steps_use_their_own_module(; symbols: test_mtp_draft_steps_use_their_own_module, _drop_mtp_weights, test_mtp_without_mtp_weights_fails_to_load, test_multi_module_mtp_reused_slot_has_only_current_request_inputs

```diff
diff -- vllm/model_executor/models/qwen3_5_mtp.py
@@ -17,6 +17,7 @@
+from vllm.model_executor.model_loader.reload import weight_update_active
@@ -292,18 +293,29 @@ def is_unused_checkpoint_weight(self, name: str) -> bool:
+        num_mtp_weights = 0
+            nonlocal num_mtp_weights
+                    num_mtp_weights += 1
-        return loader.load_weights(remap_weight_names(weights))
diff -- vllm/models/qwen3_5/amd/mtp.py
@@ -21,6 +21,7 @@
+from vllm.model_executor.model_loader.reload import weight_update_active
@@ -302,18 +303,29 @@ def is_unused_checkpoint_weight(self, name: str) -> bool:
+        num_mtp_weights = 0
+            nonlocal num_mtp_weights
+                    num_mtp_weights += 1
-        return loader.load_weights(remap_weight_names(weights))
diff -- vllm/models/qwen3_5/nvidia/mtp.py
@@ -17,6 +17,7 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
