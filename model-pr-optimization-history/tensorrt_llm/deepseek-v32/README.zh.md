# TensorRT-LLM DeepSeek V3.2 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md` | [#10565](https://github.com/NVIDIA/TensorRT-LLM/pull/10565) |
| `examples/models/core/deepseek_v3/README.md` | [#9141](https://github.com/NVIDIA/TensorRT-LLM/pull/9141), [#9383](https://github.com/NVIDIA/TensorRT-LLM/pull/9383) |
| `examples/serve/chat_templates/tool_chat_template_deepseekv31.jinja` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/configs/deepseek_v3.py` | [#8405](https://github.com/NVIDIA/TensorRT-LLM/pull/8405) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/modeling.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/ops/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/ops/moe/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/ops/moe/fused_moe.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/weights.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/routing.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/models/modeling_deepseekv3.py` | [#8405](https://github.com/NVIDIA/TensorRT-LLM/pull/8405), [#11507](https://github.com/NVIDIA/TensorRT-LLM/pull/11507), [#11989](https://github.com/NVIDIA/TensorRT-LLM/pull/11989), [#14848](https://github.com/NVIDIA/TensorRT-LLM/pull/14848) |
| `tensorrt_llm/serve/parsers/tool/deepseekv31_parser.py` | 未匹配到收录的 PR |
| `tensorrt_llm/serve/parsers/tool/deepseekv32_parser.py` | 未匹配到收录的 PR |
| `tensorrt_llm/serve/parsers/tool/deepseekv3_parser.py` | 未匹配到收录的 PR |
| `tensorrt_llm/serve/tool_parser/deepseekv31_parser.py` | 未匹配到收录的 PR |
| `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` | [#10126](https://github.com/NVIDIA/TensorRT-LLM/pull/10126), [#11935](https://github.com/NVIDIA/TensorRT-LLM/pull/11935) |
| `tensorrt_llm/serve/tool_parser/deepseekv3_parser.py` | 未匹配到收录的 PR |
| `tensorrt_llm/tokenizer/deepseek_v32/__init__.py` | [#9814](https://github.com/NVIDIA/TensorRT-LLM/pull/9814) |
| `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` | [#9814](https://github.com/NVIDIA/TensorRT-LLM/pull/9814), [#11935](https://github.com/NVIDIA/TensorRT-LLM/pull/11935), [#21055](https://github.com/NVIDIA/TensorRT-LLM/pull/21055) |
| `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` | [#9814](https://github.com/NVIDIA/TensorRT-LLM/pull/9814) |
| `tests/integration/defs/accuracy/modeling_v2/deepseek_v3/__init__.py` | 未匹配到收录的 PR |
| `tests/integration/defs/accuracy/modeling_v2/deepseek_v3/r1_0528_nvfp4__sm_10x__default/__init__.py` | 未匹配到收录的 PR |
| `tests/integration/defs/accuracy/modeling_v2/deepseek_v3/r1_0528_nvfp4__sm_10x__default/test_accuracy.py` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_cache_aware_balance_deepseek_v3.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_cache_reuse_deepseek_v3.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_conditional_deepseek_v3_v2.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp1_gentp1_deepseek_v3_lite.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_one_mtp.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_one_mtp_attention_dp_overlap.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_one_mtp_ctxpp2_gentp2.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_two_mtp.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp1cp2_deepseek_v3_lite_bf16_tllm_gen.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_one.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_one_mtp.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_overlap.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_overlap_cuda_graph.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_nixl.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_overlap_cuda_graph.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2ep2pp2_gentp4_deepseek_v3_lite_one_mtp_block_reuse.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp2ep2pp2_gentp4_deepseek_v3_lite_one_mtp_block_reuse_chunked.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_deepseek_v3_lite_empty_batch.yaml` | 未匹配到收录的 PR |
| `tests/integration/defs/disaggregated/test_configs/disagg_config_gentp2_deepseek_v3_lite_attention_dp_gen_only.yaml` | 未匹配到收录的 PR |
| `tests/scripts/perf-sanity/aggregated/deepseek_v32_fp4_blackwell.yaml` | 未匹配到收录的 PR |
| `tests/scripts/perf-sanity/aggregated/deepseek_v32_fp4_grace_blackwell.yaml` | 未匹配到收录的 PR |
| `tests/scripts/perf-sanity/aggregated/dynamo_deepseek_v32_fp4_2_nodes_grace_blackwell.yaml` | 未匹配到收录的 PR |
| `tests/scripts/perf-sanity/aggregated/host_perf_deepseek_v3_lite.yaml` | 未匹配到收录的 PR |
| `tests/unittest/_torch/modeling/test_modeling_deepseekv3.py` | 未匹配到收录的 PR |
| `tests/unittest/_torch/modeling/test_modeling_deepseekv32.py` | [#19332](https://github.com/NVIDIA/TensorRT-LLM/pull/19332) |
| `tests/unittest/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/ops/moe/test_modeling_v2_fused_moe.py` | 未匹配到收录的 PR |
| `tests/unittest/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/test_modeling_v2_deepseek_alltoall.py` | 未匹配到收录的 PR |
| `tests/unittest/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/test_modeling_v2_deepseek_default_shards.py` | 未匹配到收录的 PR |
| `tests/unittest/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/test_modeling_v2_deepseek_eplb.py` | 未匹配到收录的 PR |
| `tests/unittest/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/test_modeling_v2_deepseek_eplb_shards.py` | 未匹配到收录的 PR |
| `tests/unittest/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/test_modeling_v2_deepseek_weight_table.py` | 未匹配到收录的 PR |
| `tests/unittest/_torch/pyexecutor/test_model_loader_mx_deepseek_v3.py` | 未匹配到收录的 PR |
| `tests/unittest/llmapi/test_deepseek_v32_encoding.py` | [#21055](https://github.com/NVIDIA/TensorRT-LLM/pull/21055) |
| `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` | 未匹配到收录的 PR |

## PR 覆盖总览

- Git 时间线核对至 [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f)（2026-12-26）
- git 追溯 PR 数: 12
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 12
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2025-10-24 | [#8405](https://github.com/NVIDIA/TensorRT-LLM/pull/8405) | merged | [TRTLLM-8535][feat] Support DeepSeek V3.2 with FP8 + BF16 KV cache/NVFP4 + BF16 KV cache | `tensorrt_llm/_torch/configs/deepseek_v3.py`, `tensorrt_llm/_torch/models/modeling_deepseekv3.py` |
| 2025-11-14 | [#9141](https://github.com/NVIDIA/TensorRT-LLM/pull/9141) | merged | [None][doc] Add DeepSeek-V3.2-Exp document | `examples/models/core/deepseek_v3/README.md` |
| 2025-12-02 | [#9383](https://github.com/NVIDIA/TensorRT-LLM/pull/9383) | merged | [None][feat] Add support for KVCache reuse for DSv32 | `examples/models/core/deepseek_v3/README.md`, `tensorrt_llm/_torch/attention_backend/sparse/dsa.py`, `cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp` |
| 2025-12-19 | [#9814](https://github.com/NVIDIA/TensorRT-LLM/pull/9814) | merged | [TRTLLM-9654][feat] Support DeepSeek-V32 chat template | `tensorrt_llm/tokenizer/deepseek_v32/encoding.py`, `tensorrt_llm/llmapi/tokenizer.py`, `tensorrt_llm/tokenizer/tokenizer.py` |
| 2025-12-23 | [#10126](https://github.com/NVIDIA/TensorRT-LLM/pull/10126) | merged | [TRTLLM-9677][feat] Support DeepSeek-V3.2 tool parser | `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` |
| 2026-01-09 | [#10565](https://github.com/NVIDIA/TensorRT-LLM/pull/10565) | merged | [None][doc] blog: Optimizing DeepSeek-V3.2 on NVIDIA Blackwell GPUs | `docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md` |
| 2026-03-06 | [#11507](https://github.com/NVIDIA/TensorRT-LLM/pull/11507) | merged | [TRTLLM-11057][feat] Add Helix CP support for DSV3.2 | `tensorrt_llm/_torch/models/modeling_deepseekv3.py` |
| 2026-03-10 | [#11935](https://github.com/NVIDIA/TensorRT-LLM/pull/11935) | merged | [https://nvbugs/5937478][fix] Fix DS v32 tool calling type and parse error | `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py`, `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` |
| 2026-03-17 | [#11989](https://github.com/NVIDIA/TensorRT-LLM/pull/11989) | merged | [TRTLLM-9521][feat] Unfuse indexer.wk from attention GEMM for DS-V3.2 NVFP4 | `tensorrt_llm/_torch/models/modeling_deepseekv3.py` |
| 2026-07-15 | [#14848](https://github.com/NVIDIA/TensorRT-LLM/pull/14848) | merged | [TRTLLM-12373][feat] RMSNorm nvfp4 quant fusion for DS V3.2 / Kimi-K2.5 | `tensorrt_llm/_torch/models/modeling_deepseekv3.py` |
| 2026-09-21 | [#19332](https://github.com/NVIDIA/TensorRT-LLM/pull/19332) | merged | [None][test] Add coverage for DeepseekV32ForCausalLM | `tests/unittest/_torch/modeling/test_modeling_deepseekv32.py` |
| 2026-10-27 | [#21055](https://github.com/NVIDIA/TensorRT-LLM/pull/21055) | merged | [None][fix] DeepSeek-V3.2 encoder: restore the blank lines of the tools preamble | `tensorrt_llm/tokenizer/deepseek_v32/encoding.py`, `tests/unittest/llmapi/test_deepseek_v32_encoding.py` |

## 逐 PR diff 审计卡

### PR #8405 - [TRTLLM-8535][feat] Support DeepSeek V3.2 with FP8 + BF16 KV cache/NVFP4 + BF16 KV cache

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/8405
- 状态/时间: merged / 2025-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v3.py`, `tensorrt_llm/_torch/models/modeling_deepseekv3.py`；关联提交 `e47c787dd702`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+4914/-153，可读 patch 5772 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/configs/deepseek_v3.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: DeepseekV3Config, __init__，涉及 `DeepseekV3Config, __init__`；`tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +1/-0 (1 lines); hunks: -1468,6 +1468,7 @@ def forward(; symbols: forward, DeepseekV3ForCausalLM，涉及 `forward, DeepseekV3ForCausalLM`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/configs/deepseek_v3.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: DeepseekV3Config, __init__
  - `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +1/-0 (1 lines); hunks: -1468,6 +1468,7 @@ def forward(; symbols: forward, DeepseekV3ForCausalLM
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/configs/deepseek_v3.py
@@ -0,0 +1,103 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from transformers.configuration_utils import PretrainedConfig
+from transformers.utils import logging
+logger = logging.get_logger(__name__)
+# This is a temporary workaround for DeepSeek-V3.2 model as HF does not support it yet
diff -- tensorrt_llm/_torch/models/modeling_deepseekv3.py
@@ -1468,6 +1468,7 @@ def forward(
+@register_auto_model("DeepseekV32ForCausalLM")
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/configs/deepseek_v3.py` added +103/-0; `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +1/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/gpqa_diamond.yaml`, `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #9141 - [None][doc] Add DeepSeek-V3.2-Exp document

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/9141
- 状态/时间: merged / 2025-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/models/core/deepseek_v3/README.md`；关联提交 `25bd2e691790`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+21/-10，可读 patch 88 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/models/core/deepseek_v3/README.md` modified +21/-10 (31 lines); hunks: -1,7 +1,8; -14,7 +15,7 @@ Please refer to [this guide](https://nvidia.github.io/TensorRT...。
- 代码 diff 细节:
  - `examples/models/core/deepseek_v3/README.md` modified +21/-10 (31 lines); hunks: -1,7 +1,8; -14,7 +15,7 @@ Please refer to [this guide](https://nvidia.github.io/TensorRT...
- 关键代码摘录:

```diff
diff -- examples/models/core/deepseek_v3/README.md
@@ -1,7 +1,8 @@
-# DeepSeek‑V3 and DeepSeek-R1
+# DeepSeek‑V3, DeepSeek-R1, and DeepSeek-V3.2-Exp
+This guide walks you through the examples to run the DeepSeek‑V3/DeepSeek-R1/DeepSeek-V3.2-Exp models using NVIDIA's TensorRT LLM framework with the PyTorch backend.
+**DeepSeek-R1 and DeepSeek-V3 share exact same model architecture other than weights differences, and share same code path in TensorRT LLM. DeepSeek-V3.2-Exp features DeepSeek Spa
-This guide walks you through the examples to run the DeepSeek‑V3/DeepSeek-R1 models using NVIDIA's TensorRT LLM framework with the PyTorch backend.
-**DeepSeek-R1 and DeepSeek-V3 share exact same model architecture other than weights differences, and share same code path in TensorRT-LLM, for brevity we only provide one model e
```

- 提取文件（未人工审阅）:
  - docs: `examples/models/core/deepseek_v3/README.md` modified +21/-10
- 验证与风险: 该 PR 主要落在文档/示例 `examples/models/core/deepseek_v3/README.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #9383 - [None][feat] Add support for KVCache reuse for DSv32

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/9383
- 状态/时间: merged / 2025-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/models/core/deepseek_v3/README.md`；关联提交 `356a52edf56e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+14/-38，可读 patch 146 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/models/core/deepseek_v3/README.md` modified +0/-9 (9 lines); hunks: -881,12 +881,3 @@ python quickstart_advanced.py --model_dir --enable_chunked_...；`tensorrt_llm/_torch/attention_backend/sparse/dsa.py` modified +4/-8 (12 lines); hunks: -930,15 +930,15 @@ def prepare(metadata: DSAtrtllmAttentionMetadata):; -1018,9 +1018,9 @@ def prepare(metadata: DSAtrtllmAttentionMetadata):; symbols: prepare, __init__，涉及 `prepare, __init__`；`cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp` modified +1/-8 (9 lines); hunks: -876,14 +876,7 @@ void WindowBlockManager::allocatePools(bool useUvm)；`cpp/include/tensorrt_llm/batch_manager/kvCacheUtils.h` modified +4/-0 (4 lines); hunks: -183,6 +183,10 @@ class BlockRange; symbols: BlockRange，涉及 `BlockRange`。
- 代码 diff 细节:
  - `examples/models/core/deepseek_v3/README.md` modified +0/-9 (9 lines); hunks: -881,12 +881,3 @@ python quickstart_advanced.py --model_dir --enable_chunked_...
  - `tensorrt_llm/_torch/attention_backend/sparse/dsa.py` modified +4/-8 (12 lines); hunks: -930,15 +930,15 @@ def prepare(metadata: DSAtrtllmAttentionMetadata):; -1018,9 +1018,9 @@ def prepare(metadata: DSAtrtllmAttentionMetadata):; symbols: prepare, __init__
  - `cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp` modified +1/-8 (9 lines); hunks: -876,14 +876,7 @@ void WindowBlockManager::allocatePools(bool useUvm)
  - `cpp/include/tensorrt_llm/batch_manager/kvCacheUtils.h` modified +4/-0 (4 lines); hunks: -183,6 +183,10 @@ class BlockRange; symbols: BlockRange
  - `cpp/tensorrt_llm/batch_manager/dataTransceiver.cpp` modified +1/-1 (2 lines); hunks: -806,7 +806,7 @@ class CacheReceiver::Impl; symbols: CacheReceiver
- 关键代码摘录:

```diff
diff -- examples/models/core/deepseek_v3/README.md
@@ -881,12 +881,3 @@ python quickstart_advanced.py --model_dir <YOUR_MODEL_DIR> --enable_chunked_pref
-## Known Issues
-- Support for KV Cache Reuse and Chunked Prefill in DeepSeek-V3.2-Exp is currently under development. When running `quickstart_advanced.py`, please include `--disable_kv_cache_reu
-'''
-kv_cache_config:
-    enable_block_reuse: false
-    tokens_per_block: 64
diff -- tensorrt_llm/_torch/attention_backend/sparse/dsa.py
@@ -930,15 +930,15 @@ def prepare(metadata: DSAtrtllmAttentionMetadata):
-                if len(chunk_groups) > 1:
+                if len(chunk_groups
+                       ) > 1 or metadata.enable_context_mla_with_cached_kv:
-                    # Single chunk - use non-chunked fallback path
@@ -1018,9 +1018,9 @@ def prepare(metadata: DSAtrtllmAttentionMetadata):
-        # Only when MLA chunked prefill is enabled, we need to gather the full KV for indexer's logit computation.
diff -- cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp
@@ -876,14 +876,7 @@ void WindowBlockManager::allocatePools(bool useUvm)
```

- 提取文件（未人工审阅）:
  - docs: `examples/models/core/deepseek_v3/README.md` modified +0/-9
  - runtime: `tensorrt_llm/_torch/attention_backend/sparse/dsa.py` modified +4/-8; `cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp` modified +1/-8; `cpp/include/tensorrt_llm/batch_manager/kvCacheUtils.h` modified +4/-0; `cpp/tensorrt_llm/batch_manager/dataTransceiver.cpp` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/test_disaggregated_serving.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #9814 - [TRTLLM-9654][feat] Support DeepSeek-V32 chat template

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/9814
- 状态/时间: merged / 2025-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v32/__init__.py`, `tensorrt_llm/tokenizer/deepseek_v32/encoding.py`, `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py`；关联提交 `31bc14b3507d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1098/-389，可读 patch 1591 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: to_json, tools_from_openai_format, tool_calls_from_openai_format, tool_calls_to_openai_format，涉及 `to_json, tools_from_openai_format, tool_calls_from_openai_format`；`tensorrt_llm/llmapi/tokenizer.py` modified +21/-365 (386 lines); hunks: -1,365 +1,21; symbols: TokenizerBase, TransformersTokenizer, __init__, __call__，涉及 `TokenizerBase, TransformersTokenizer, __init__`；`tensorrt_llm/tokenizer/tokenizer.py` added +365/-0 (365 lines); hunks: -0,0 +1,365; symbols: TokenizerBase, TransformersTokenizer, __init__, __call__，涉及 `TokenizerBase, TransformersTokenizer, __init__`；`tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: DeepseekV32Tokenizer, __init__, from_pretrained, apply_chat_template，涉及 `DeepseekV32Tokenizer, __init__, from_pretrained`。
- 代码 diff 细节:
  - `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: to_json, tools_from_openai_format, tool_calls_from_openai_format, tool_calls_to_openai_format
  - `tensorrt_llm/llmapi/tokenizer.py` modified +21/-365 (386 lines); hunks: -1,365 +1,21; symbols: TokenizerBase, TransformersTokenizer, __init__, __call__
  - `tensorrt_llm/tokenizer/tokenizer.py` added +365/-0 (365 lines); hunks: -0,0 +1,365; symbols: TokenizerBase, TransformersTokenizer, __init__, __call__
  - `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: DeepseekV32Tokenizer, __init__, from_pretrained, apply_chat_template
  - `tensorrt_llm/tokenizer/__init__.py` added +21/-0 (21 lines); hunks: -0,0 +1,21
- 关键代码摘录:

```diff
diff -- tensorrt_llm/tokenizer/deepseek_v32/encoding.py
@@ -0,0 +1,425 @@
+# copy from https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/encoding/encoding_dsv32.py
+# ruff: noqa: E501
+import copy
+import json
+import re
+from typing import Any, Dict, List, Optional, Tuple, Union
diff -- tensorrt_llm/llmapi/tokenizer.py
@@ -1,365 +1,21 @@
-import os
-from pathlib import Path
-from typing import Any, Dict, List, Optional, Tuple, Union
-from transformers import (AutoTokenizer, PreTrainedTokenizerBase,
-                          PreTrainedTokenizerFast)
-from .._utils import nvtx_range_debug
diff -- tensorrt_llm/tokenizer/tokenizer.py
@@ -0,0 +1,365 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` added +425/-0; `tensorrt_llm/llmapi/tokenizer.py` modified +21/-365; `tensorrt_llm/tokenizer/tokenizer.py` added +365/-0; `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` added +147/-0; `tensorrt_llm/tokenizer/__init__.py` added +21/-0; `tensorrt_llm/tokenizer/deepseek_v32/__init__.py` added +14/-0
- 验证与风险: diff 自带测试面 `tests/unittest/api_stability/references/llm.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #10126 - [TRTLLM-9677][feat] Support DeepSeek-V3.2 tool parser

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/10126
- 状态/时间: merged / 2025-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py`；关联提交 `0d2500c631d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+444/-0，可读 patch 480 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` added +296/-0 (296 lines); hunks: -0,0 +1,296; symbols: DeepSeekV32Parser, __init__, has_tool_call, _parse_parameters_from_xml，涉及 `DeepSeekV32Parser, __init__, has_tool_call`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` added +296/-0 (296 lines); hunks: -0,0 +1,296; symbols: DeepSeekV32Parser, __init__, has_tool_call, _parse_parameters_from_xml
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/deepseekv32_parser.py
@@ -0,0 +1,296 @@
+# Adapted from https://github.com/sgl-project/sglang/blob/0071fe9c407ad59f2803cc319e1bcaa3ac2021f1/python/sglang/srt/function_call/deepseekv32_detector.py
+import json
+import re
+from typing import List
+from tensorrt_llm.logger import logger
+from ..openai_protocol import ChatCompletionToolsParam as Tool
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` added +296/-0
- 验证与风险: diff 自带测试面 `tests/unittest/llmapi/apps/test_tool_parsers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #10565 - [None][doc] blog: Optimizing DeepSeek-V3.2 on NVIDIA Blackwell GPUs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/10565
- 状态/时间: merged / 2026-01-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md`；关联提交 `4632a8642d4d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+423/-0，可读 patch 424 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md` added +423/-0 (423 lines); hunks: -0,0 +1,423。
- 代码 diff 细节:
  - `docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md` added +423/-0 (423 lines); hunks: -0,0 +1,423
- 关键代码摘录:

```diff
diff -- docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md
@@ -0,0 +1,423 @@
+# Optimizing DeepSeek-V3.2 on NVIDIA Blackwell GPUs
+By NVIDIA TensorRT LLM team
+## Table of Contents
+- [Optimizing DeepSeek-V3.2 on NVIDIA Blackwell GPUs](#optimizing-deepseek-v32-on-nvidia-blackwell-gpus)
+    - [Table of Contents](#table-of-contents)
+    - [Introduction](#introduction)
```

- 提取文件（未人工审阅）:
  - docs: `docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md` added +423/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #11507 - [TRTLLM-11057][feat] Add Helix CP support for DSV3.2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/11507
- 状态/时间: merged / 2026-03-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv3.py`；关联提交 `ac8bc6ed1112`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+178/-26，可读 patch 363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +13/-11 (24 lines); hunks: -764,6 +764,7 @@ def __init__(; -789,6 +790,7 @@ def __init__(; symbols: __init__, _compute_shared_expert_tp_size, _create_ideal_expert_load_balanced_logits，涉及 `__init__, _compute_shared_expert_tp_size, _create_ideal_expert_load_balanced_logits`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +13/-11 (24 lines); hunks: -764,6 +764,7 @@ def __init__(; -789,6 +790,7 @@ def __init__(; symbols: __init__, _compute_shared_expert_tp_size, _create_ideal_expert_load_balanced_logits
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv3.py
@@ -764,6 +764,7 @@ def __init__(
+        mapping_with_cp: Optional[Mapping] = None,
@@ -789,6 +790,7 @@ def __init__(
+                         mapping_with_cp=mapping_with_cp,
@@ -1008,7 +1010,7 @@ def __init__(self,
-                dtype=dtype)
+                dtype=torch.float32)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +13/-11
- 验证与风险: diff 自带测试面 `cpp/tests/unit_tests/multi_gpu/cacheTransceiverTest.cpp`, `tests/integration/defs/accuracy/test_disaggregated_serving.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11935 - [https://nvbugs/5937478][fix] Fix DS v32 tool calling type and parse error

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/11935
- 状态/时间: merged / 2026-03-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py`, `tensorrt_llm/tokenizer/deepseek_v32/encoding.py`；关联提交 `a20de8832494`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+18/-2，可读 patch 69 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` modified +7/-1 (8 lines); hunks: -61,6 +61,10 @@ class DeepSeekV32Parser(BaseToolParser):; -118,6 +122,8 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: DeepSeekV32Parser, __init__, detect_and_parse, parse_streaming_increment，涉及 `DeepSeekV32Parser, __init__, detect_and_parse`；`tensorrt_llm/tokenizer/deepseek_v32/encoding.py` modified +2/-1 (3 lines); hunks: -91,7 +91,8 @@ def encode_arguments_to_dsml(tool_call: Dict[str, str]) -> str:; symbols: encode_arguments_to_dsml，涉及 `encode_arguments_to_dsml`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` modified +7/-1 (8 lines); hunks: -61,6 +61,10 @@ class DeepSeekV32Parser(BaseToolParser):; -118,6 +122,8 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: DeepSeekV32Parser, __init__, detect_and_parse, parse_streaming_increment
  - `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` modified +2/-1 (3 lines); hunks: -91,7 +91,8 @@ def encode_arguments_to_dsml(tool_call: Dict[str, str]) -> str:; symbols: encode_arguments_to_dsml
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/deepseekv32_parser.py
@@ -61,6 +61,10 @@ class DeepSeekV32Parser(BaseToolParser):
+    needs_raw_special_tokens = True
+    _eos_token = "<｜end▁of▁sentence｜>"  # nosec B105
@@ -118,6 +122,8 @@ def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult
+        if self._eos_token in text:
+            text = text.replace(self._eos_token, "")
@@ -177,7 +183,7 @@ def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> Streami
diff -- tensorrt_llm/tokenizer/deepseek_v32/encoding.py
@@ -91,7 +91,8 @@ def encode_arguments_to_dsml(tool_call: Dict[str, str]) -> str:
-    arguments = json.loads(tool_call["arguments"])
+    raw_args = tool_call["arguments"]
+    arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py` modified +7/-1; `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/openai_server.py`, `tensorrt_llm/serve/tool_parser/base_tool_parser.py`, `tensorrt_llm/serve/tool_parser/deepseekv32_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #11989 - [TRTLLM-9521][feat] Unfuse indexer.wk from attention GEMM for DS-V3.2 NVFP4

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/11989
- 状态/时间: merged / 2026-03-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv3.py`；关联提交 `2f45640c1991`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+37/-46，可读 patch 174 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +7/-39 (46 lines); hunks: -414,7 +414,12 @@ def split_kv_b_proj(kv_b_proj: torch.Tensor,; -497,8 +502,6 @@ def split_kv_b_proj(kv_b_proj: torch.Tensor,; symbols: split_kv_b_proj, __init__，涉及 `split_kv_b_proj, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +7/-39 (46 lines); hunks: -414,7 +414,12 @@ def split_kv_b_proj(kv_b_proj: torch.Tensor,; -497,8 +502,6 @@ def split_kv_b_proj(kv_b_proj: torch.Tensor,; symbols: split_kv_b_proj, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv3.py
@@ -414,7 +414,12 @@ def split_kv_b_proj(kv_b_proj: torch.Tensor,
-                        f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight"].dtype == fp4_utils.float4_e2m1x2 and weights[
+                        f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight"].dtype == fp4_utils.float4_e2m1x2
+                    # Non-lite models (V3, R1, V3.2) fuse q_a_proj into
+                    # kv_a_proj_with_mqa, so both must be NVFP4 for the fused
+                    # path. Lite models (V3-Lite) have no q_a_proj.
+                    if not is_lite:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +7/-39
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #14848 - [TRTLLM-12373][feat] RMSNorm nvfp4 quant fusion for DS V3.2 / Kimi-K2.5

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/14848
- 状态/时间: merged / 2026-07-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv3.py`；关联提交 `501777ac89b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+1993/-101，可读 patch 2418 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +98/-12 (110 lines); hunks: -66,7 +66,8; -145,6 +146,18 @@ def moe_reduce_add_shared_output(routed_output, shared_outp...; symbols: moe_reduce_add_shared_output, _static_nvfp4_input_scale, DeepseekV3WeightLoader, __init__，涉及 `moe_reduce_add_shared_output, _static_nvfp4_input_scale, DeepseekV3WeightLoader`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +98/-12 (110 lines); hunks: -66,7 +66,8; -145,6 +146,18 @@ def moe_reduce_add_shared_output(routed_output, shared_outp...; symbols: moe_reduce_add_shared_output, _static_nvfp4_input_scale, DeepseekV3WeightLoader, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv3.py
@@ -66,7 +66,8 @@
-from ..modules.linear import Linear, TensorParallelMode, WeightsLoadingConfig
+from ..modules.linear import (Linear, TensorParallelMode, WeightsLoadingConfig,
+                              is_static_nvfp4_input_eligible)
@@ -145,6 +146,18 @@ def moe_reduce_add_shared_output(routed_output, shared_output, out=None):
+def _static_nvfp4_input_scale(linear):
+    """Return `linear`'s calibrated NVFP4 input_scale if it is eligible to be
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +98/-12
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/modules/test_fp4_num_tokens_slice.py`, `tests/unittest/_torch/modules/test_fused_rmsnorm_fp4_quantize.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19332 - [None][test] Add coverage for DeepseekV32ForCausalLM

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19332
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv32.py`；关联提交 `a7eae4beee5b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+202/-0，可读 patch 210 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv32.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: test_deepseek_v32_context_forward, fresh_metadata，涉及 `test_deepseek_v32_context_forward, fresh_metadata`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv32.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: test_deepseek_v32_context_forward, fresh_metadata
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv32.py
@@ -0,0 +1,201 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv32.py` added +201/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_h100.yml`, `tests/unittest/_torch/modeling/test_modeling_deepseekv32.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21055 - [None][fix] DeepSeek-V3.2 encoder: restore the blank lines of the tools preamble

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21055
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v32/encoding.py`, `tests/unittest/llmapi/test_deepseek_v32_encoding.py`；关联提交 `c932dd8abb2c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+129/-0，可读 patch 160 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` modified +7/-0 (7 lines); hunks: -6,6 +6,7; -17,15 +18,21；`tests/unittest/llmapi/test_deepseek_v32_encoding.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: test_tools_preamble_keeps_its_blank_lines, test_matches_the_checkpoint_golden_prompts，涉及 `test_tools_preamble_keeps_its_blank_lines, test_matches_the_checkpoint_golden_prompts`。
- 代码 diff 细节:
  - `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` modified +7/-0 (7 lines); hunks: -6,6 +6,7; -17,15 +18,21
  - `tests/unittest/llmapi/test_deepseek_v32_encoding.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: test_tools_preamble_keeps_its_blank_lines, test_matches_the_checkpoint_golden_prompts
- 关键代码摘录:

```diff
diff -- tensorrt_llm/tokenizer/deepseek_v32/encoding.py
@@ -6,6 +6,7 @@
@@ -17,15 +18,21 @@
diff -- tests/unittest/llmapi/test_deepseek_v32_encoding.py
@@ -0,0 +1,121 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/tokenizer/deepseek_v32/encoding.py` modified +7/-0
  - tests: `tests/unittest/llmapi/test_deepseek_v32_encoding.py` added +121/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v32_encoding.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
