# TensorRT-LLM DeepSeek V4.1 模型 PR 优化历史

## 2026-12-07 人工审阅的服务端改动

对照 GB300 上的 Flash NVFP4 结果时，先看每端 worker 占几个 rank。[ModelingV2 改动](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) 针对各自部署角色，支持 2、8 或 32 个 rank 的特定布局。[跨节点压测](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) 的每端各占四个 rank，检查取消覆盖并在压测后继续跑 GSM8K。下方两张 PR 卡分别列出路由条件和验收口径。

### 加载时检查 CSA2 候选块的消费端

部分 V4.1 权重由一个索引层先选出候选块，后续索引层只对这些块打分。设备或 DeepGEMM 构建缺少对应实现时，这条执行路径无法运行。[TRT-LLM #23345](https://github.com/NVIDIA/TensorRT-LLM/pull/23345) 同时改了模型支持表和加载逻辑。2026-12-04 10:33 UTC 合并，2 个文件，+23/−34。已读完 105 行 diff，涉及 `modeling_deepseekv41.py` 和 `docs/source/models/supported-models.md`。

模型构造函数中的 `_validate_candidate_prefilter` 检查转换后的 CSA2 布局。已配置候选块生产层且有索引层消费时，会调用：

```python
missing = candidate_consumer_requirement(
    layout.index_heads, layout.index_head_dim, layout.candidate_block_size
)
```

返回缺失条件就抛出 `ValueError`。12 月 7 日源码检查 SM100 系列、DeepGEMM sparse MQA 支持以及索引形状。只有生产层而无消费层时会跳过该检查。若权重要求生产候选块，但实际布局没有生产层，原来的上下文长度限制仍会生效。复测应分开构造这三种布局，记录实际后端和请求长度。[固定版本的条件检查](https://github.com/NVIDIA/TensorRT-LLM/blob/7a6a9d4fb7137f52e61e8f981620b260a0f1281d/tensorrt_llm/_torch/attention/backends/sparse/csa2/indexer.py)

### 在启动时编译 eager 路径实际会用到的行数

一次 warmup forward 只覆盖少数行数。真实请求换一个批次，可能选到新的 low-M GEMM tactic 或 mHC tile，在服务中触发首次编译。[TRT-LLM #22880](https://github.com/NVIDIA/TensorRT-LLM/pull/22880) 把这部分工作移到启动阶段。2026-12-04 08:33 UTC 合并，12 个文件，+362/−43。已读完 711 行 diff，覆盖 decoder warmup、FP8 权重读取与线性层、GEMM/mHC dispatch、CSA2 metadata 和 4 个测试文件。

线性层按权重形状汇总可达行数，预编译与执行共用 tactic 选择逻辑。行数上限计入 attention DP 的 gather。需要计算的 speculative drafter 可能比目标模型验证时占用更多行，此时遍历该 kernel 支持的范围。在 eager 路径上会排除调优后由另一 kernel 处理的行数。模型也会预热有、无 post-update 两类 BF16 mHC 边界。CSA2 的预热覆盖长前缀后追加短 chunk 时使用的逐 query metadata。

```python
for tactic in {_bf16_tactic(m, n, k) for m in rows if 1 <= m <= max_m}:
    _bf16_kernels(n, k, tactic, TRTLLM_ENABLE_PDL)
```

上游 SM100 测试以 4608 × 5120 权重运行 low/mid-M 分界两侧的全部受支持行数，对比执行前后的 JIT cache miss 计数。mHC 用例还跨过单次处理的 tile 和 stream/finalize 分界。定位延迟突刺时，应单独记录冷启动，并检查每种形状首个请求的编译计数。[固定版本的 warmup 调用方](https://github.com/NVIDIA/TensorRT-LLM/blob/7a6a9d4fb7137f52e61e8f981620b260a0f1281d/tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `tensorrt_llm/_torch/configs/deepseek_v41.py` | [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727), [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438), [#22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414), [#22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/common.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/engram_hash.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/a2a_experts.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/megamoe.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/attention/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/attention/csa2_gen_fmha.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/attention/csa2_rms_norm_mxfp8.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/engram/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/engram/engram_adp_exchange.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/cute_dsl_megamoe_nvfp4.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/megamoe_expert_slots.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/megamoe_pack_experts.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/megamoe_placement.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/megamoe_shared_expert.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/megamoe_stage_inputs.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/moe/megamoe_workspace.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/residual/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/residual/hc_collapse.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/ops/residual/hc_lagged_coefficients.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/attention/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/attention/csa2_compress_decode.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/engram/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/engram/engram_packed.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/moe/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/moe/cute_dsl_moe_nvfp4.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/attention/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/attention/csa2_logits_schedule.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/attention/csa2_q_norm.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/attention/csa2_staged_context.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/engram/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/engram/engram_ll_allgather.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/engram/engram_ll_allgather_pair.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/moe/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/moe/dsv4_route_tables.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/ops/moe/shared_expert_lowm.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/image_input.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/loaders.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/activation/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/activation/clamped_swiglu.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_bf16_lowm_proj.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_chunk_window.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compress.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compressor.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_consumer_schedule.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_decoder_replay.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_candidates.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_descriptors.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_split_row.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_o_projection.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_pack_rows.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_rope.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_rows_io.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_shared_stage.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| ... | 163 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [a08399bed391](https://github.com/NVIDIA/TensorRT-LLM/commit/a08399bed39147c05f87b7aefe81bf9f8ecc6ecc)（2026-12-08）
- git 追溯 PR 数: 41
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 41
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-11 | [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727) | merged | [TRTLLM-16621][feat] Support DeepSeek-V4.1-Flash | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` |
| 2026-10-14 | [#20071](https://github.com/NVIDIA/TensorRT-LLM/pull/20071) | merged | [TRTLLM-14620][feat] Integrate calibrated DSpark confidence scoring | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` |
| 2026-10-19 | [#20134](https://github.com/NVIDIA/TensorRT-LLM/pull/20134) | merged | [TRTLLM-15766][refactor] Decouple decoder tests from private methods and split DecoderRunner by phase | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py`, `tensorrt_llm/_torch/models/modeling_multimodal_utils.py` |
| 2026-10-22 | [#20232](https://github.com/NVIDIA/TensorRT-LLM/pull/20232) | merged | [None][chore] Mass merge release/1.3 branch back to main | `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`, `tensorrt_llm/_torch/configs/nemotron_h.py`, `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` |
| 2026-10-22 | [#20680](https://github.com/NVIDIA/TensorRT-LLM/pull/20680) | merged | [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts | `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` |
| 2026-10-26 | [#20391](https://github.com/NVIDIA/TensorRT-LLM/pull/20391) | merged | [TRTLLM-14477][refactor] unify multimodal request data and item metadata | `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tensorrt_llm/inputs/multimodal.py`, `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` |
| 2026-10-27 | [#21051](https://github.com/NVIDIA/TensorRT-LLM/pull/21051) | merged | [None][fix] DeepSeek renderers: tools join the leading system message; V4.1 renders developer as system | `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` |
| 2026-10-28 | [#21080](https://github.com/NVIDIA/TensorRT-LLM/pull/21080) | merged | [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases | `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` |
| 2026-10-30 | [#21053](https://github.com/NVIDIA/TensorRT-LLM/pull/21053) | merged | [None][fix] Responses: a reasoning object turns thinking on; DeepSeek-V4.1 takes OpenAI effort levels | `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` |
| 2026-10-30 | [#21088](https://github.com/NVIDIA/TensorRT-LLM/pull/21088) | merged | [None][feat] Support layer and buffer reuse policies for attention and SSM | `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp`, `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` |
| 2026-10-30 | [#21104](https://github.com/NVIDIA/TensorRT-LLM/pull/21104) | merged | [None][fix] DeepSeek-V4.1: namespaced Responses tools and calls in the checkpoint's form | `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` |
| 2026-10-30 | [#20769](https://github.com/NVIDIA/TensorRT-LLM/pull/20769) | merged | [None][fix] Run DeepSeek-V4.1-Flash on SM120 | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/modules/linear.py`, `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` |
| 2026-11-03 | [#20078](https://github.com/NVIDIA/TensorRT-LLM/pull/20078) | merged | [TRTLLM-14620][feat] Enable opt-in DSpark decode confidence scheduling | `tensorrt_llm/_torch/models/modeling_dspark_v41.py` |
| 2026-11-04 | [#21063](https://github.com/NVIDIA/TensorRT-LLM/pull/21063) | merged | [None][test] Add coverage for DeepseekV41ForConditionalGeneration | `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` |
| 2026-11-10 | [#21067](https://github.com/NVIDIA/TensorRT-LLM/pull/21067) | merged | [None][feat] Rubin merge back: MLA, DSpark, DWDP, Helix | `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tensorrt_llm/_torch/models/modeling_dspark.py`, `tensorrt_llm/_torch/models/modeling_dflash.py` |
| 2026-11-12 | [#21976](https://github.com/NVIDIA/TensorRT-LLM/pull/21976) | merged | [None][chore] Follow-ups for #21067 review comments | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` |
| 2026-11-13 | [#22006](https://github.com/NVIDIA/TensorRT-LLM/pull/22006) | merged | [None][infra] Extend advisory Pyrefly coverage to tests | `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` |
| 2026-11-14 | [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: Perf optimizations for DS-V4.1-Flash-NVFP4 | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py` |
| 2026-11-15 | [#21778](https://github.com/NVIDIA/TensorRT-LLM/pull/21778) | merged | [TRTLLM-14954][feat] Add MoeConfig.tactic to pin a MoE implementation by its id | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` |
| 2026-11-16 | [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802) | merged | [None][feat] Let users choose the attention backend for each multimodal encoder | `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` |
| 2026-11-18 | [#22022](https://github.com/NVIDIA/TensorRT-LLM/pull/22022) | merged | [None][fix] Enable draft_len_schedule for dspark | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/speculative/dspark.py`, `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` |
| 2026-11-18 | [#22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: MXFP4 Engram tables | `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-18 | [#22360](https://github.com/NVIDIA/TensorRT-LLM/pull/22360) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: mHC split boundaries and coefficient kernels for decode batches | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-18 | [#22336](https://github.com/NVIDIA/TensorRT-LLM/pull/22336) | merged | [TRTLLM-17681][test] Select MoE implementations by tactic in tests | `tests/integration/defs/test_deepseek_v41_ced.py`, `tests/integration/defs/deepseek_v41_serving.py`, `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` |
| 2026-11-18 | [#22364](https://github.com/NVIDIA/TensorRT-LLM/pull/22364) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: Engram decode hashes and history scatter in one launch, pair gathers and a prologue fork | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-20 | [#22355](https://github.com/NVIDIA/TensorRT-LLM/pull/22355) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: cheaper executor, scheduler and sampler host work per step | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-11-21 | [#22363](https://github.com/NVIDIA/TensorRT-LLM/pull/22363) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: MoE decode at attention TP with FC1-only TRTLLM-Gen runs, a CuTe DSL FC2, one-cluster routing and dynamic EP | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-23 | [#22352](https://github.com/NVIDIA/TensorRT-LLM/pull/22352) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: restore earlier encoder checkpoints without shortening prefix reuse (KVCacheManagerV2 OPTIONAL endpoints) | `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-26 | [#22370](https://github.com/NVIDIA/TensorRT-LLM/pull/22370) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: steady decode-step prepare, row-bounded CSA2 page tables and cross-rank tactic merge | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-26 | [#22694](https://github.com/NVIDIA/TensorRT-LLM/pull/22694) | merged | [None][perf] Enable qualified SM107 DeepSeek-V4.1 decode paths | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-11-27 | [#22367](https://github.com/NVIDIA/TensorRT-LLM/pull/22367) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: mHC all-reduce boundaries | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-27 | [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333) | merged | [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests | `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` |
| 2026-11-30 | [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) | merged | [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks | `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` |
| 2026-12-01 | [#21052](https://github.com/NVIDIA/TensorRT-LLM/pull/21052) | merged | [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests | `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tensorrt_llm/_torch/models/deepseek_v41_vision.py` |
| 2026-12-01 | [#22368](https://github.com/NVIDIA/TensorRT-LLM/pull/22368) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: CSA2 small-M decode with keys-as-M direct decode, rotated-back output and projection prefetch | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-02 | [#22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866) | merged | [None][feat] BREAKING: Support V4.1 CTX DSpark with unified draft KV | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py` |
| 2026-12-04 | [#22880](https://github.com/NVIDIA/TensorRT-LLM/pull/22880) | merged | [https://nvbugs/7144939][fix] DeepSeek-V4.1: compile row-count-specialized kernels during warmup | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-04 | [#23345](https://github.com/NVIDIA/TensorRT-LLM/pull/23345) | merged | [https://nvbugs/7191154][docs] Clarify support for DS v4.1 Flash | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-05 | [#23330](https://github.com/NVIDIA/TensorRT-LLM/pull/23330) | merged | [https://nvbugs/7191627][fix] Restrict CuteDSL NVFP4 FC1 output zeroing to dense all-to-all layouts | `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`, `tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py`, `tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` |
| 2026-12-07 | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) | merged | [TRTLLM-18168][feat] DeepSeek-V4.1: Flash NVFP4 modeling_v2 targets | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` |
| 2026-12-07 | [#22971](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) | merged | [TRTLLM-18337][test] Add multi-node DeepSeek V4.1 Flash stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`, `tests/integration/defs/deepseek_v41_gsm8k.py` |

## 逐 PR diff 审计卡

### PR #19727 - [TRTLLM-16621][feat] Support DeepSeek-V4.1-Flash

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19727
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py`, `tensorrt_llm/_torch/models/deepseek_v41_vision.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` 等 27 个文件；关联提交 `16df7eaf251a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 262 个文件，+54974/-1547，可读 patch 43948 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0 (2568 lines)；`tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0 (1314 lines); hunks: -0,0 +1,1314; symbols: DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors, DeepseekV41QuantRole，涉及 `DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors`；`tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: _to_json, _reject_image_content, _message_content_to_text, _split_tool_name，涉及 `_to_json, _reject_image_content, _message_content_to_text`；`tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: _DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default, test_chat_mode_emits_no_reasoning_effort_preamble，涉及 `_DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0 (2568 lines)
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0 (1314 lines); hunks: -0,0 +1,1314; symbols: DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors, DeepseekV41QuantRole
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: _to_json, _reject_image_content, _message_content_to_text, _split_tool_name
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: _DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default, test_chat_mode_emits_no_reasoning_effort_preamble
  - `tensorrt_llm/_torch/models/deepseek_v41_processor.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: _num_image_tokens, _plan_image_grid, _image_token_types, DeepseekV41InputProcessor
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -0,0 +1,1314 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""In-tree config for DeepSeek-V4.1 ("deepseek_v41") checkpoints.
+DeepSeek-V4.1 is **not** a config-compatible variant of DeepSeek-V4. Reusing
+:class:`~tensorrt_llm._torch.configs.deepseekv4.DeepseekV4Config` for it builds a
+silently wrong network, so this module ships a separate config family:
diff -- tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py
@@ -0,0 +1,638 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -0,0 +1,576 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0; `tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0; `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0; `tensorrt_llm/_torch/models/deepseek_v41_processor.py` added +387/-0; `tensorrt_llm/_torch/models/modeling_dspark_v41.py` added +318/-0
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` added +302/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` added +282/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20071 - [TRTLLM-14620][feat] Integrate calibrated DSpark confidence scoring

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20071
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；关联提交 `f9637256af35`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+1017/-129，可读 patch 1602 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +1/-0 (1 lines); hunks: -298,6 +298,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights，涉及 `load_weights`；`tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +6/-5 (11 lines); hunks: -136,7 +136,7 @@ def test_v41_remap_rejects_orphan_draft_scale():; -154,16 +154,17 @@ def test_dspark_confidence_and_lm_head_use_variant_correct...; symbols: test_v41_remap_rejects_orphan_draft_scale, test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states, test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states, _draft_routing，涉及 `test_v41_remap_rejects_orphan_draft_scale, test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states, test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +1/-0 (1 lines); hunks: -298,6 +298,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +6/-5 (11 lines); hunks: -136,7 +136,7 @@ def test_v41_remap_rejects_orphan_draft_scale():; -154,16 +154,17 @@ def test_dspark_confidence_and_lm_head_use_variant_correct...; symbols: test_v41_remap_rejects_orphan_draft_scale, test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states, test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states, _draft_routing
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -298,6 +298,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], weight_mapper=None, **k
+        self._prepare_confidence_head_for_load(remapped)
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -136,7 +136,7 @@ def test_v41_remap_rejects_orphan_draft_scale():
-def test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states(v41):
+def test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states(v41):
@@ -154,16 +154,17 @@ def test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states(v41):
-    _, num_proposed, logits = model.forward_head(
+    draft_tokens, confidence_scores, logits = model.forward_head(
-        confidence_threshold=0.5,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +1/-0
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +6/-5
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20134 - [TRTLLM-15766][refactor] Decouple decoder tests from private methods and split DecoderRunner by phase

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20134
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `a3766d68f98c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 49 个文件，+8057/-6615，可读 patch 7408 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +5/-3 (8 lines); hunks: -2135,21 +2135,23 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution，涉及 `test_adp_replay_counts_follow_final_execution`；`tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +2/-2 (4 lines); hunks: -1063,7 +1063,7 @@ def prepare_multimodal_inputs(; -1748,7 +1748,7 @@ def _dispatch_cross_iter_prefetch(; symbols: prepare_multimodal_inputs, _dispatch_cross_iter_prefetch，涉及 `prepare_multimodal_inputs, _dispatch_cross_iter_prefetch`；`tensorrt_llm/_torch/models/modeling_multimodal_utils.py` modified +1/-1 (2 lines); hunks: -579,7 +579,7 @@ def fuse_input_embeds(; symbols: fuse_input_embeds，涉及 `fuse_input_embeds`；`tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +1/-1 (2 lines); hunks: -160,7 +160,7 @@ def setup_mm_encoder_attn_metadata(; symbols: setup_mm_encoder_attn_metadata，涉及 `setup_mm_encoder_attn_metadata`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +5/-3 (8 lines); hunks: -2135,21 +2135,23 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution
  - `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +2/-2 (4 lines); hunks: -1063,7 +1063,7 @@ def prepare_multimodal_inputs(; -1748,7 +1748,7 @@ def _dispatch_cross_iter_prefetch(; symbols: prepare_multimodal_inputs, _dispatch_cross_iter_prefetch
  - `tensorrt_llm/_torch/models/modeling_multimodal_utils.py` modified +1/-1 (2 lines); hunks: -579,7 +579,7 @@ def fuse_input_embeds(; symbols: fuse_input_embeds
  - `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +1/-1 (2 lines); hunks: -160,7 +160,7 @@ def setup_mm_encoder_attn_metadata(; symbols: setup_mm_encoder_attn_metadata
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` modified +350/-4748 (5098 lines)
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2135,21 +2135,23 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
-        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
+        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
+            DecoderInputPreparer,
+        )
-        engine = SimpleNamespace(
+        inputs = SimpleNamespace(
diff -- tensorrt_llm/_torch/models/modeling_multimodal_mixin.py
@@ -1063,7 +1063,7 @@ def prepare_multimodal_inputs(
-            # executor (see DecoderRunner._prepare_inputs) and must reach
+            # executor (see DecoderInputPreparer.prepare_inputs) and must reach
@@ -1748,7 +1748,7 @@ def _dispatch_cross_iter_prefetch(
-            # DecoderRunner._prepare_inputs.
+            # DecoderInputPreparer.prepare_inputs.
diff -- tensorrt_llm/_torch/models/modeling_multimodal_utils.py
@@ -579,7 +579,7 @@ def fuse_input_embeds(
-          executor (``DecoderRunner._prepare_inputs`` /
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +5/-3
  - runtime: `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +2/-2; `tensorrt_llm/_torch/models/modeling_multimodal_utils.py` modified +1/-1; `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +1/-1; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` modified +350/-4748; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` added +2405/-0; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` added +1435/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20232 - [None][chore] Mass merge release/1.3 branch back to main

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20232
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`；关联提交 `491fe185c642`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 133 个文件，+9583/-1065，可读 patch 13874 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-33 (69 lines); hunks: -34,6 +34,7; -243,41 +244,43 @@ def _run_shared_moe(ep_size: int, attention_dp: bool) -> N...; symbols: _run_shared_moe，涉及 `_run_shared_moe`；`tensorrt_llm/_torch/configs/nemotron_h.py` added +294/-0 (294 lines); hunks: -0,0 +1,294; symbols: _pattern_to_block_types, _block_types_to_pattern, _is_natively_representable, name，涉及 `_pattern_to_block_types, _block_types_to_pattern, _is_natively_representable`；`tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +51/-35 (86 lines); hunks: -21,6 +21,7; -520,44 +521,59 @@ def requests_using_cache_keys(cache_keys: set[Hashable]) -...; symbols: requests_using_cache_keys，涉及 `requests_using_cache_keys`；`tensorrt_llm/_torch/models/multimodal_encoder_graph.py` modified +21/-9 (30 lines); hunks: -24,7 +24,6; -39,6 +38,8; symbols: maybe_run, clear, _capture_key, _snapshot_metadata_tensor_ptrs，涉及 `maybe_run, clear, _capture_key`。
- 代码 diff 细节:
  - `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-33 (69 lines); hunks: -34,6 +34,7; -243,41 +244,43 @@ def _run_shared_moe(ep_size: int, attention_dp: bool) -> N...; symbols: _run_shared_moe
  - `tensorrt_llm/_torch/configs/nemotron_h.py` added +294/-0 (294 lines); hunks: -0,0 +1,294; symbols: _pattern_to_block_types, _block_types_to_pattern, _is_natively_representable, name
  - `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +51/-35 (86 lines); hunks: -21,6 +21,7; -520,44 +521,59 @@ def requests_using_cache_keys(cache_keys: set[Hashable]) -...; symbols: requests_using_cache_keys
  - `tensorrt_llm/_torch/models/multimodal_encoder_graph.py` modified +21/-9 (30 lines); hunks: -24,7 +24,6; -39,6 +38,8; symbols: maybe_run, clear, _capture_key, _snapshot_metadata_tensor_ptrs
  - `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +13/-8 (21 lines); hunks: -46,6 +46,7; -1752,14 +1753,18 @@ def _dispatch_cross_iter_prefetch(; symbols: _dispatch_cross_iter_prefetch
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py
@@ -34,6 +34,7 @@
+from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
@@ -243,41 +244,43 @@ def _run_shared_moe(ep_size: int, attention_dp: bool) -> None:
-            # Saturation hides wrong positive FC1 shards from the final output.
-            torch.testing.assert_close(
-                moe.shared_experts.gate_up_proj(x),
-                expected_local_gate_up,
diff -- tensorrt_llm/_torch/configs/nemotron_h.py
@@ -0,0 +1,294 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/pyexecutor/engine/multimodal.py
@@ -21,6 +21,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-33
  - runtime: `tensorrt_llm/_torch/configs/nemotron_h.py` added +294/-0; `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +51/-35; `tensorrt_llm/_torch/models/multimodal_encoder_graph.py` modified +21/-9; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +13/-8; `tensorrt_llm/_torch/configs/__init__.py` modified +12/-0; `tensorrt_llm/_torch/visual_gen/models/ltx2/pipeline_ltx2.py` modified +8/-3
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20680 - [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20680
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`；关联提交 `e9d64fd54d5b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+514/-85，可读 patch 822 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml
@@ -0,0 +1,102 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# DeepSeek-V4.1-Flash NVFP4 on one 4xGB300 tray, 8k/1k, embedded DSpark k=5.
+# Two shapes, the same ones the CI accuracy gate
+# TestDeepSeekV41::test_gsm8k_dspark[nvfp4-tp4 / nvfp4-dp4] runs: TEP4
+# (attention TP) at low concurrency and DEP4 (attention DP) at high
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20391 - [TRTLLM-14477][refactor] unify multimodal request data and item metadata

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20391
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`；关联提交 `9ffa6f439576`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 62 个文件，+4130/-1417，可读 patch 8404 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +2/-1 (3 lines); hunks: -165,7 +165,8 @@ def test_processor_preserves_interleaved_text_and_image_payl...; symbols: test_processor_preserves_interleaved_text_and_image_payload，涉及 `test_processor_preserves_interleaved_text_and_image_payload`；`tensorrt_llm/inputs/multimodal.py` modified +520/-78 (598 lines); hunks: -1,16 +1,28; -24,6 +36,417; symbols: MultimodalItemPartition, select, select_multimodal_fields, MultimodalItemMetadata，涉及 `MultimodalItemPartition, select, select_multimodal_fields`；`tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256 (457 lines); hunks: -31,18 +31,21; -87,7 +90,7 @@ class EncoderGroup:; symbols: EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest，涉及 `EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest`；`tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108 (204 lines); hunks: -23,7 +23,7; -42,13 +42,12; symbols: _padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor, _audio_tokens_per_item，涉及 `_padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +2/-1 (3 lines); hunks: -165,7 +165,8 @@ def test_processor_preserves_interleaved_text_and_image_payl...; symbols: test_processor_preserves_interleaved_text_and_image_payload
  - `tensorrt_llm/inputs/multimodal.py` modified +520/-78 (598 lines); hunks: -1,16 +1,28; -24,6 +36,417; symbols: MultimodalItemPartition, select, select_multimodal_fields, MultimodalItemMetadata
  - `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256 (457 lines); hunks: -31,18 +31,21; -87,7 +90,7 @@ class EncoderGroup:; symbols: EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest
  - `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108 (204 lines); hunks: -23,7 +23,7; -42,13 +42,12; symbols: _padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor, _audio_tokens_per_item
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31 (165 lines); hunks: -30,9 +30,9; -194,11 +194,11 @@ def processor(self) -> AutoProcessor:; symbols: processor, dtype, get_mm_encoder_item_metadata, _build_mm_item_metadata
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py
@@ -165,7 +165,8 @@ def test_processor_preserves_interleaved_text_and_image_payload() -> None:
-    assert image["num_tokens"] == data["multimodal_embedding_lengths"] == [4, 10]
+    assert image["num_tokens"] == [4, 10]
+    assert data["multimodal_encoder_item_metadata"].output_embedding_lengths == (4, 10)
diff -- tensorrt_llm/inputs/multimodal.py
@@ -1,16 +1,28 @@
-"""Multimodal utilities for handling images and other media types in TensorRT-LLM."""
+"""Common multimodal data contracts and layout operations.
+`MultimodalItemMetadata` describes request items. `MultimodalParams`
+references processed payloads and the `MultimodalRuntimeData` view for the
+current forward. `MultimodalInput` carries the executor boundary representation.
+`MultimodalItemPartition` describes item axes and packed ranges within payloads.
diff -- tensorrt_llm/_torch/models/modeling_multimodal_mixin.py
@@ -31,18 +31,21 @@
-    Union,
-from tensorrt_llm.inputs.multimodal import MultimodalInput, MultimodalParams, MultimodalRuntimeData
-from tensorrt_llm.inputs.registry import (
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +2/-1
  - runtime: `tensorrt_llm/inputs/multimodal.py` modified +520/-78; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256; `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +57/-10; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +32/-15
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21051 - [None][fix] DeepSeek renderers: tools join the leading system message; V4.1 renders developer as system

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21051
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；关联提交 `32d8adad8625`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+165/-6，可读 patch 226 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: _DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt, test_tools_argument_without_a_system_message_gets_one，涉及 `_DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt`；`tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0 (49 lines); hunks: -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_mes...; -464,6 +493,26 @@ def _load_vendor_encoding():; symbols: test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message, render，涉及 `test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message`；`tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0 (24 lines); hunks: -484,3 +484,27 @@ async def pending_image_load():; symbols: pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message，涉及 `pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message`；`tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3 (17 lines); hunks: -43,7 +43,8; -616,9 +617,19 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template，涉及 `apply_chat_template`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: _DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt, test_tools_argument_without_a_system_message_gets_one
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0 (49 lines); hunks: -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_mes...; -464,6 +493,26 @@ def _load_vendor_encoding():; symbols: test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message, render
  - `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0 (24 lines); hunks: -484,3 +484,27 @@ async def pending_image_load():; symbols: pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3 (17 lines); hunks: -43,7 +43,8; -616,9 +617,19 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
  - `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` modified +7/-2 (9 lines); hunks: -53,8 +53,13 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
- 关键代码摘录:

```diff
diff -- tests/unittest/llmapi/test_deepseek_v32_tokenizer.py
@@ -0,0 +1,62 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_message():
+def test_tools_argument_joins_the_leading_system_message():
+    """Tools render after the leading system message's content, in one system block."""
+    tokenizer = DeepseekV41Tokenizer(_DummyTokenizer())
+    conversation = [
+        {"role": "system", "content": "You are terse."},
+        {"role": "user", "content": "weather?"},
diff -- tests/unittest/llmapi/test_deepseek_v4_tokenizer.py
@@ -484,3 +484,27 @@ async def pending_image_load():
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0; `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0; `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3; `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` modified +7/-2; `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +7/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21080 - [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21080
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`；关联提交 `1c661a0927b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+1315/-15，可读 patch 1477 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1 (7 lines); hunks: -10,7 +10,9; -49,6 +51,7 @@ server_configs:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1 (7 lines); hunks: -10,7 +10,9; -49,6 +51,7 @@ server_configs:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml
@@ -10,7 +10,9 @@
-#                             anything but auto/bfloat16.
+#                             anything but auto/bfloat16. Written out as `auto`
+#                             (the default) only because the perf harness
+#                             records a missing dtype as fp8.
@@ -49,6 +51,7 @@ server_configs:
+      dtype: auto
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21053 - [None][fix] Responses: a reasoning object turns thinking on; DeepSeek-V4.1 takes OpenAI effort levels

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21053
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；关联提交 `0c259e600387`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+77/-4，可读 patch 119 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1 (15 lines); hunks: -89,6 +89,16; -612,8 +622,11 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template，涉及 `apply_chat_template`；`tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0 (15 lines); hunks: -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effor...; symbols: test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt，涉及 `test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt`。
- 代码 diff 细节:
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1 (15 lines); hunks: -89,6 +89,16; -612,8 +622,11 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0 (15 lines); hunks: -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effor...; symbols: test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt
- 关键代码摘录:

```diff
diff -- tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py
@@ -89,6 +89,16 @@
+# OpenAI's reasoning levels, placed on the same budget: the levels the checkpoint
+# names keep their budgets, and the others fall between them in order.
+OPENAI_REASONING_EFFORTS = {
+    "minimal": 25,
+    "low": 50,
+    "medium": 62,
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effort(effort, budget):
+@pytest.mark.parametrize(
+    "effort, budget",
+    [("minimal", 25), ("low", 50), ("medium", 62), ("high", 75), ("xhigh", 87), ("max", 100)],
+)
+def test_apply_chat_template_places_openai_effort_levels_on_the_budget(effort, budget):
+    """OpenAI's level names reach the renderer as budgets; the renderer itself stays strict."""
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21088 - [None][feat] Support layer and buffer reuse policies for attention and SSM

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21088
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`；关联提交 `f58c2fecb9ea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+1508/-380，可读 patch 3285 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +7/-7 (14 lines); hunks: -17,7 +17,7; -72,18 +72,18 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery，涉及 `test_snapshot_policy_follows_reuse_and_encoder_recovery`；`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +137/-86 (223 lines); hunks: -236,8 +236,8 @@ void KvCache::_collectReuseCandidates(); -259,8 +259,7 @@ void KvCache::_collectReuseCandidates()；`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` modified +29/-71 (100 lines); hunks: -69,6 +69,11 @@ std::map StorageConfig::bufferAttributes() const; -77,7 +82,8 @@ std::map StorageConfig::bufferAttributes() const；`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/lifeCycleRegistry.h` modified +49/-34 (83 lines); hunks: -40,22 +40,7 @@ struct AttnLifeCycle; -89,7 +74,7 @@ struct AttnLifeCycle; symbols: LifeCycleRegistry，涉及 `LifeCycleRegistry`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +7/-7 (14 lines); hunks: -17,7 +17,7; -72,18 +72,18 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +137/-86 (223 lines); hunks: -236,8 +236,8 @@ void KvCache::_collectReuseCandidates(); -259,8 +259,7 @@ void KvCache::_collectReuseCandidates()
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` modified +29/-71 (100 lines); hunks: -69,6 +69,11 @@ std::map StorageConfig::bufferAttributes() const; -77,7 +82,8 @@ std::map StorageConfig::bufferAttributes() const
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/lifeCycleRegistry.h` modified +49/-34 (83 lines); hunks: -40,22 +40,7 @@ struct AttnLifeCycle; -89,7 +74,7 @@ struct AttnLifeCycle; symbols: LifeCycleRegistry
  - `cpp/tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.cpp` modified +38/-25 (63 lines); hunks: -1492,18 +1492,18 @@ void KvCacheManagerV2Bindings::initBindings(nb::module_& m); -1512,7 +1512,8 @@ void KvCacheManagerV2Bindings::initBindings(nb::module_& m)
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py
@@ -17,7 +17,7 @@
-from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionReusePolicy, _introspection
+from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy, _introspection
@@ -72,18 +72,18 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(
-            AttentionReusePolicy.PRIVATE
+            ReusePolicy.PRIVATE
-            else AttentionReusePolicy.OPTIONAL
diff -- cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp
@@ -236,8 +236,8 @@ void KvCache::_collectReuseCandidates()
-        auto const policy = attention ? attention->reusePolicy : AttentionReusePolicy::REQUIRED;
-        ReuseGroupStatus status{lc, policy, end, end > 0 && policy == AttentionReusePolicy::REQUIRED, {}};
+        auto const policy = reusePolicy(lifeCycles[lc]);
+        ReuseGroupStatus status{lc, policy, end, end > 0 && policy == ReusePolicy::REQUIRED, {}};
@@ -259,8 +259,7 @@ void KvCache::_collectReuseCandidates()
-        if (attention && attention->allowsCheckpoint() && end > 0 && end % mTokensPerBlock == 0
diff -- cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp
@@ -69,6 +69,11 @@ std::map<BufferId, BufferAttr> StorageConfig::bufferAttributes() const
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +7/-7
  - runtime: `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +137/-86; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` modified +29/-71; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/lifeCycleRegistry.h` modified +49/-34; `cpp/tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.cpp` modified +38/-25; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.cpp` modified +46/-9; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.cpp` modified +27/-23
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21104 - [None][fix] DeepSeek-V4.1: namespaced Responses tools and calls in the checkpoint's form

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21104
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/extensions/deepseek_v41.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；关联提交 `a8ec29c58e19`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+745/-28，可读 patch 900 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0 (119 lines); hunks: -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():; -426,6 +524,21 @@ def _load_vendor_encoding():; symbols: test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified, test_a_call_name_the_encoder_rejects_is_rendered_as_written，涉及 `test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified`；`tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8 (95 lines); hunks: -40,8 +40,9; -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]])...; symbols: _tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding, _qualified_names_by_dotted_spelling，涉及 `_tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding`；`tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0 (323 lines); hunks: -0,0 +1,323; symbols: _object, _responses_tools, _checkpoint_tools, _request，涉及 `_object, _responses_tools, _checkpoint_tools`；`tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: DeepseekV41ServingExtension, serialize_tool，涉及 `DeepseekV41ServingExtension, serialize_tool`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0 (119 lines); hunks: -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():; -426,6 +524,21 @@ def _load_vendor_encoding():; symbols: test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified, test_a_call_name_the_encoder_rejects_is_rendered_as_written
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8 (95 lines); hunks: -40,8 +40,9; -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]])...; symbols: _tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding, _qualified_names_by_dotted_spelling
  - `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0 (323 lines); hunks: -0,0 +1,323; symbols: _object, _responses_tools, _checkpoint_tools, _request
  - `tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: DeepseekV41ServingExtension, serialize_tool
- 关键代码摘录:

```diff
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():
+def _assistant_call(name, **namespace_fields):
+    """An assistant turn with one call; ``namespace_fields`` go on the call."""
+    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
+    for location, namespace in namespace_fields.items():
+        target = call if location == "call" else call["function"]
+        target["namespace"] = namespace
diff -- tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py
@@ -40,8 +40,9 @@
-5. **Tool names are namespace-qualified** (``namespace::name``), and a namespace
-   description is prepended to the tool description.
+5. **Tool names are namespace-qualified** (``namespace::name``), in the tool
+   schemas and in the tool calls, and a namespace description is prepended to
+   the tool description.
@@ -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any
diff -- tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py
@@ -0,0 +1,323 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0; `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8; `tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20769 - [None][fix] Run DeepSeek-V4.1-Flash on SM120

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20769
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `c94fc1c5ada2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+140/-31，可读 patch 411 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required...; symbols: test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms，涉及 `test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms`；`tensorrt_llm/_torch/modules/linear.py` modified +35/-7 (42 lines); hunks: -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,; -3532,8 +3559,9 @@ class MXFP8LinearMethod(LinearMethodBase):; symbols: apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only, mxfp8_gemm_backend_override，涉及 `apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only`；`tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5 (24 lines); hunks: -13,7 +13,11; -108,15 +112,21 @@ def __init__(; symbols: __init__, _project_output, forward，涉及 `__init__, _project_output, forward`；`tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0 (17 lines); hunks: -5,6 +5,9; -188,5 +191,19 @@ def load_attention_weights(; symbols: load_attention_weights，涉及 `load_attention_weights`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required...; symbols: test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms
  - `tensorrt_llm/_torch/modules/linear.py` modified +35/-7 (42 lines); hunks: -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,; -3532,8 +3559,9 @@ class MXFP8LinearMethod(LinearMethodBase):; symbols: apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only, mxfp8_gemm_backend_override
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5 (24 lines); hunks: -13,7 +13,11; -108,15 +112,21 @@ def __init__(; symbols: __init__, _project_output, forward
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0 (17 lines); hunks: -5,6 +5,9; -188,5 +191,19 @@ def load_attention_weights(; symbols: load_attention_weights
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` modified +7/-3 (10 lines); hunks: -961,7 +961,11 @@ def _run_autotuner_warmup(; -985,15 +989,15 @@ def _run_autotuner_warmup(; symbols: _run_autotuner_warmup
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required_collectives(
+# SM120 pads attention-DP inputs to the largest rank; this checks the unpadded path.
+@skip_blackwell_geforce
diff -- tensorrt_llm/_torch/modules/linear.py
@@ -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,
-    """Cached check for whether the CUTLASS MXFP8xMXFP8 GEMM op is compiled in.
+    """Check whether the CUTLASS MXFP8xMXFP8 GEMM op is compiled in and runs on this GPU.
-    return hasattr(torch.ops.trtllm,
-                   "mxfp8_mxfp8_gemm") and torch.cuda.is_available(
-                   ) and torch.cuda.get_device_capability()[0] >= 10
+    return hasattr(
diff -- tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py
@@ -13,7 +13,11 @@
-from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
+from tensorrt_llm._torch.modules.linear import (
+    Linear,
+    TensorParallelMode,
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0
  - runtime: `tensorrt_llm/_torch/modules/linear.py` modified +35/-7; `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5; `tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` modified +7/-3; `cpp/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/sm120_blockwise_gemm/sm120_fp8_gemm_1d1d.cuh` modified +7/-1; `tensorrt_llm/_torch/attention/backends/sparse/csa2/backend.py` modified +4/-4
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20078 - [TRTLLM-14620][feat] Enable opt-in DSpark decode confidence scheduling

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20078
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_dspark_v41.py`；关联提交 `63ef35ea7ebb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+3845/-1963，可读 patch 6826 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-3 (3 lines); hunks: -295,9 +295,6 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-3 (3 lines); hunks: -295,9 +295,6 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -295,9 +295,6 @@ def load_weights(self, weights: dict[str, torch.Tensor], weight_mapper=None, **k
-        confidence_prefix = f"mtp_layers.{self.num_stages - 1}.confidence_head."
-        if not any(name.startswith(confidence_prefix) for name in remapped):
-            last.confidence_head = None
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_dspark_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21063 - [None][test] Add coverage for DeepseekV41ForConditionalGeneration

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21063
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py`；关联提交 `19c1f46acc73`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+168/-0，可读 patch 176 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: test_conditional_generation_image_forward，涉及 `test_conditional_generation_image_forward`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: test_conditional_generation_image_forward
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py
@@ -0,0 +1,167 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21067 - [None][feat] Rubin merge back: MLA, DSpark, DWDP, Helix

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21067
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；关联提交 `87e8679bb103`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+6081/-1900，可读 patch 10515 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +2/-2 (4 lines); hunks: -360,7 +360,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; -421,7 +421,7 @@ def capture_attention(q, *args):; symbols: test_v41_stage_collapses_with_previous_not_current_mix, capture_attention，涉及 `test_v41_stage_collapses_with_previous_not_current_mix, capture_attention`；`tensorrt_llm/_torch/models/modeling_dspark.py` modified +634/-95 (729 lines); hunks: -83,7 +83,7 @@ class or the edge would become a cycle.; -99,7 +99,7 @@ class or the edge would become a cycle.; symbols: or, _rope_last_dims，涉及 `or, _rope_last_dims`；`tensorrt_llm/_torch/models/modeling_dflash.py` modified +113/-52 (165 lines); hunks: -24,10 +24,12; -157,7 +159,7 @@ def dflash_trtllm_windowed_block_attention(; symbols: dflash_trtllm_windowed_block_attention, dflash_trtllm_folded_block_attention, declares_lilicorr, __init__，涉及 `dflash_trtllm_windowed_block_attention, dflash_trtllm_folded_block_attention, declares_lilicorr`；`tensorrt_llm/_torch/models/modeling_speculative.py` modified +1/-0 (1 lines); hunks: -1599,6 +1599,7 @@ def external_drafter_config_kwargs(model_config, spec_conf...; symbols: external_drafter_config_kwargs，涉及 `external_drafter_config_kwargs`。
- 代码 diff 细节:
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +2/-2 (4 lines); hunks: -360,7 +360,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; -421,7 +421,7 @@ def capture_attention(q, *args):; symbols: test_v41_stage_collapses_with_previous_not_current_mix, capture_attention
  - `tensorrt_llm/_torch/models/modeling_dspark.py` modified +634/-95 (729 lines); hunks: -83,7 +83,7 @@ class or the edge would become a cycle.; -99,7 +99,7 @@ class or the edge would become a cycle.; symbols: or, _rope_last_dims
  - `tensorrt_llm/_torch/models/modeling_dflash.py` modified +113/-52 (165 lines); hunks: -24,10 +24,12; -157,7 +159,7 @@ def dflash_trtllm_windowed_block_attention(; symbols: dflash_trtllm_windowed_block_attention, dflash_trtllm_folded_block_attention, declares_lilicorr, __init__
  - `tensorrt_llm/_torch/models/modeling_speculative.py` modified +1/-0 (1 lines); hunks: -1599,6 +1599,7 @@ def external_drafter_config_kwargs(model_config, spec_conf...; symbols: external_drafter_config_kwargs
  - `tensorrt_llm/_torch/attention/backends/fp4_mla/fp4_mla_cutedsl_mufu16.py` modified +947/-688 (1635 lines); hunks: -377,13 +377,19 @@ def _initial_float_from_argv(option: str, default: float)...; -408,7 +414,6 @@ def _initial_float_from_argv(option: str, default: float) ->...; symbols: _initial_float_from_argv, KvCache3DLayout
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -360,7 +360,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(monkeypatch):
-        modeling_dspark, "dspark_attention_forward", Mock(return_value=attention_output)
+        modeling_dspark, "_dspark_attention_forward_legacy", Mock(return_value=attention_output)
@@ -421,7 +421,7 @@ def capture_attention(q, *args):
-        modeling_dspark.dspark_attention_forward(x, main_x, 1, window, **kwargs)
+        modeling_dspark._dspark_attention_forward_legacy(x, main_x, 1, window, **kwargs)
diff -- tensorrt_llm/_torch/models/modeling_dspark.py
@@ -83,7 +83,7 @@ class or the edge would become a cycle.
-from typing import Any, Dict, List, NamedTuple, Optional
+from typing import Any, Callable, Dict, List, NamedTuple, Optional
@@ -99,7 +99,7 @@ class or the edge would become a cycle.
-from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
+from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, IS_CUTLASS_DSL_RUBIN_AVAILABLE
@@ -112,7 +112,7 @@ class or the edge would become a cycle.
diff -- tensorrt_llm/_torch/models/modeling_dflash.py
@@ -24,10 +24,12 @@
-    DFLASH_CONTEXT_LOWERING,
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +2/-2
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark.py` modified +634/-95; `tensorrt_llm/_torch/models/modeling_dflash.py` modified +113/-52; `tensorrt_llm/_torch/models/modeling_speculative.py` modified +1/-0; `tensorrt_llm/_torch/attention/backends/fp4_mla/fp4_mla_cutedsl_mufu16.py` modified +947/-688; `tensorrt_llm/_torch/custom_ops/dspark_attention_custom_op.py` modified +404/-232; `tensorrt_llm/_torch/attention/kernels/blackwell/dspark/attention_kernel.py` modified +466/-137
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21976 - [None][chore] Follow-ups for #21067 review comments

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21976
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；关联提交 `8fc326f32f31`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+503/-1361，可读 patch 2988 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +3/-2 (5 lines); hunks: -144,6 +144,8 @@ class DSv41DSparkDraftModel(DSv4DSparkDraftModel):; -303,8 +305,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: DSv41DSparkDraftModel, load_weights，涉及 `DSv41DSparkDraftModel, load_weights`；`tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +12/-2 (14 lines); hunks: -253,6 +253,16 @@ def test_v41_block32_dequant_uses_each_tile_scale():; -360,7 +370,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; symbols: test_v41_block32_dequant_uses_each_tile_scale, test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_uses_smaller_expert_bank_without_changing_target, test_v41_stage_collapses_with_previous_not_current_mix，涉及 `test_v41_block32_dequant_uses_each_tile_scale, test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_uses_smaller_expert_bank_without_changing_target`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +3/-2 (5 lines); hunks: -144,6 +144,8 @@ class DSv41DSparkDraftModel(DSv4DSparkDraftModel):; -303,8 +305,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: DSv41DSparkDraftModel, load_weights
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +12/-2 (14 lines); hunks: -253,6 +253,16 @@ def test_v41_block32_dequant_uses_each_tile_scale():; -360,7 +370,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; symbols: test_v41_block32_dequant_uses_each_tile_scale, test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_uses_smaller_expert_bank_without_changing_target, test_v41_stage_collapses_with_previous_not_current_mix
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -144,6 +144,8 @@ class DSv41DSparkDraftModel(DSv4DSparkDraftModel):
+    # V4.1 binds BF16 attention projections; the FP8 backend is rejected.
+    supports_fp8_attn_projections = False
@@ -303,8 +305,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], weight_mapper=None, **k
-        self.dspark_model.post_load_weights()
-        self.dspark_model.cache_attn_weights_from_state_dict(weights)
+        self.dspark_model.post_load_weights(weights)
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -253,6 +253,16 @@ def test_v41_block32_dequant_uses_each_tile_scale():
+def test_v41_draft_rejects_fp8_attention_projections(monkeypatch: pytest.MonkeyPatch) -> None:
+    monkeypatch.setenv("TRTLLM_DSPARK_LINEAR_BACKEND", "fp8")
+    assert DSv41DSparkDraftModel.supports_fp8_attn_projections is False
+    mapping = SimpleNamespace(tp_size=1, enable_attention_dp=False)
+    with pytest.raises(ValueError, match="not supported by this DSpark drafter"):
+        modeling_dspark._use_dspark_bf16_linear(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +3/-2
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +12/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22006 - [None][infra] Extend advisory Pyrefly coverage to tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22006
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`；关联提交 `18fa527c1e20`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 160 个文件，+1102/-788，可读 patch 3992 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` modified +1/-0 (1 lines); hunks: -242,6 +242,7 @@ def test_engram_image_boundaries_survive_request_lifecycle(m...; symbols: test_engram_image_boundaries_survive_request_lifecycle，涉及 `test_engram_image_boundaries_survive_request_lifecycle`；`tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-0 (2 lines); hunks: -41,6 +41,7 @@ def independent_window_reference(model, metadata, ids, window=...; -424,6 +425,7 @@ def configure_deferral(ced_enabled):; symbols: independent_window_reference, configure_deferral，涉及 `independent_window_reference, configure_deferral`；`tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +1/-0 (1 lines); hunks: -231,6 +231,7 @@ def admit(request_id):; symbols: admit，涉及 `admit`；`tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +1/-0 (1 lines); hunks: -304,6 +304,7 @@ def fail_resize(self, req, num_tokens):; symbols: fail_resize，涉及 `fail_resize`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` modified +1/-0 (1 lines); hunks: -242,6 +242,7 @@ def test_engram_image_boundaries_survive_request_lifecycle(m...; symbols: test_engram_image_boundaries_survive_request_lifecycle
  - `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-0 (2 lines); hunks: -41,6 +41,7 @@ def independent_window_reference(model, metadata, ids, window=...; -424,6 +425,7 @@ def configure_deferral(ced_enabled):; symbols: independent_window_reference, configure_deferral
  - `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +1/-0 (1 lines); hunks: -231,6 +231,7 @@ def admit(request_id):; symbols: admit
  - `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +1/-0 (1 lines); hunks: -304,6 +304,7 @@ def fail_resize(self, req, num_tokens):; symbols: fail_resize
  - `tensorrt_llm/executor/ray/gpu_worker.py` modified +7/-1 (8 lines); hunks: -18,7 +18,7; -42,6 +42,12
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py
@@ -242,6 +242,7 @@ def test_engram_image_boundaries_survive_request_lifecycle(monkeypatch: pytest.M
+    addresses = None
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_ced.py
@@ -41,6 +41,7 @@ def independent_window_reference(model, metadata, ids, window=128, chunks=None):
+    state = None
@@ -424,6 +425,7 @@ def configure_deferral(ced_enabled):
+                out = None
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py
@@ -231,6 +231,7 @@ def admit(request_id):
+                output = None
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py
@@ -304,6 +304,7 @@ def fail_resize(self, req, num_tokens):
+        output = None
diff -- tensorrt_llm/executor/ray/gpu_worker.py
@@ -18,7 +18,7 @@
-from typing import Any, List, Optional, Type
+from typing import TYPE_CHECKING, Any, List, Optional, Type
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` modified +1/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +1/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +1/-0
  - runtime: `tensorrt_llm/executor/ray/gpu_worker.py` modified +7/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21438 - [TRTLLM-16622][feat] DeepSeek-V4.1: Perf optimizations for DS-V4.1-Flash-NVFP4

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21438
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` 等 19 个文件；关联提交 `bb8356191651`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 419 个文件，+61116/-5851，可读 patch 73313 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106 (1404 lines); hunks: -15,14 +15,18; -44,20 +48,37; symbols: __init__, forward, attend_live_rows, _forward_live_rows，涉及 `__init__, forward, attend_live_rows`；`tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: PassRows, clear, live_counts, decoder_pass_buckets，涉及 `PassRows, clear, live_counts`；`tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2 (123 lines); hunks: -14,8 +14,10; -29,15 +31,101; symbols: _TurnPrefixTokenCache, __init__, supports, encode，涉及 `_TurnPrefixTokenCache, __init__, supports`；`tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0 (107 lines); hunks: -2,6 +2,8; -25,6 +27,7; symbols: test_wrapper_request_lifecycle_preserves_image_history, _shared_cache_frontend, test_prompt_token_cache_shared_by_processes，涉及 `test_wrapper_request_lifecycle_preserves_image_history, _shared_cache_frontend, test_prompt_token_cache_shared_by_processes`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106 (1404 lines); hunks: -15,14 +15,18; -44,20 +48,37; symbols: __init__, forward, attend_live_rows, _forward_live_rows
  - `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: PassRows, clear, live_counts, decoder_pass_buckets
  - `tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2 (123 lines); hunks: -14,8 +14,10; -29,15 +31,101; symbols: _TurnPrefixTokenCache, __init__, supports, encode
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0 (107 lines); hunks: -2,6 +2,8; -25,6 +27,7; symbols: test_wrapper_request_lifecycle_preserves_image_history, _shared_cache_frontend, test_prompt_token_cache_shared_by_processes
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +54/-10 (64 lines); hunks: -470,25 +470,69 @@ def parse_quantization_layout(; symbols: parse_quantization_layout, encoder_replay_enabled, bounded_replay_tokens, decoder_bounded_replay_enabled
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -15,14 +15,18 @@
+import json
+from collections.abc import Callable
+from pathlib import Path
+from tensorrt_llm._utils import mpi_disabled
@@ -44,20 +48,37 @@
+    bounded_replay_tokens,
diff -- tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py
@@ -0,0 +1,427 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Breakable CUDA graphs for the two passes of attention-DP bounded-replay prefill.
+The model builds them only with breakable prefill CUDA graphs
+(``prefill_cuda_graph_backend=breakable``). Every attention-DP prefill batch then carries a
+decoder replay plan, so no prefill replays a whole-body graph: prefill forwards run their
diff -- tensorrt_llm/_torch/models/deepseek_v41_processor.py
@@ -14,8 +14,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0; `tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2; `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +54/-10; `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +4/-0; `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-0
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +595/-26
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21778 - [TRTLLM-14954][feat] Add MoeConfig.tactic to pin a MoE implementation by its id

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21778
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；关联提交 `ef83ce246944`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 67 个文件，+6951/-1349，可读 patch 10831 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +6/-3 (9 lines); hunks: -32,7 +32,7; -316,7 +316,7 @@ def __init__(; symbols: __init__, _draft_quant_config_dict，涉及 `__init__, _draft_quant_config_dict`；`tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +107/-3 (110 lines); hunks: -22,6 +22,8; -33,6 +35,8; symbols: test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_draft_uses_smaller_expert_bank_without_changing_target, fake_init，涉及 `test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_draft_uses_smaller_expert_bank_without_changing_target`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +6/-3 (9 lines); hunks: -32,7 +32,7; -316,7 +316,7 @@ def __init__(; symbols: __init__, _draft_quant_config_dict
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +107/-3 (110 lines); hunks: -22,6 +22,8; -33,6 +35,8; symbols: test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_draft_uses_smaller_expert_bank_without_changing_target, fake_init
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -32,7 +32,7 @@
-from ..model_config import ModelConfig
+from ..model_config import ModelConfig, MoESelection
@@ -316,7 +316,7 @@ def __init__(
-        draft_moe_backend: str | None = None,
+        draft_moe_selection: MoESelection | None = None,
@@ -377,9 +377,10 @@ def __init__(
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -22,6 +22,8 @@
+from tensorrt_llm._torch import model_config as model_config_module
+from tensorrt_llm._torch.model_config import ModelConfig, MoESelection
@@ -33,6 +35,8 @@
+from tensorrt_llm.models.modeling_utils import QuantConfig
+from tensorrt_llm.quantization.mode import QuantAlgo
@@ -274,11 +278,85 @@ def test_v41_draft_rejects_fp8_attention_projections(monkeypatch: pytest.MonkeyP
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +6/-3
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +107/-3
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`；关联提交 `ed33911e7de4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+1097/-14，可读 patch 1633 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +3/-0 (3 lines); hunks: -41,6 +41,9 @@ class DeepseekV41ForConditionalGeneration(MultimodalModelMixin...; symbols: DeepseekV41ForConditionalGeneration, __init__，涉及 `DeepseekV41ForConditionalGeneration, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +3/-0 (3 lines); hunks: -41,6 +41,9 @@ class DeepseekV41ForConditionalGeneration(MultimodalModelMixin...; symbols: DeepseekV41ForConditionalGeneration, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -41,6 +41,9 @@ class DeepseekV41ForConditionalGeneration(MultimodalModelMixin, PreTrainedModel)
+    # The vision encoder calls SDPA directly.
+    supported_encoder_attention_backends = {"vision": frozenset()}
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22022 - [None][fix] Enable draft_len_schedule for dspark

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22022
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `12621d786e72`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+702/-41，可读 patch 921 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +7/-5 (12 lines); hunks: -2171,8 +2171,8 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; -2181,12 +2181,14 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution，涉及 `test_adp_replay_counts_follow_final_execution`；`tensorrt_llm/_torch/speculative/dspark.py` modified +221/-33 (254 lines); hunks: -1288,7 +1288,9 @@ def _fork_backfill_projection(; -1464,6 +1466,205 @@ def _draft_gen_block_batched(; symbols: _fork_backfill_projection, _draft_gen_block_batched, _snapshot_persistent_state, _restore_persistent_state，涉及 `_fork_backfill_projection, _draft_gen_block_batched, _snapshot_persistent_state`；`tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +21/-2 (23 lines); hunks: -69,7 +69,11; -106,6 +110,13 @@ def resolve_runtime_draft_len(; symbols: resolve_runtime_draft_len, dspark_schedules_draft_len, uses_full_generation_page_table, _get_all_rank_num_tokens_and_spec_counts，涉及 `resolve_runtime_draft_len, dspark_schedules_draft_len, uses_full_generation_page_table`；`tensorrt_llm/llmapi/llm_args.py` modified +7/-0 (7 lines); hunks: -4510,6 +4510,13 @@ def validate_confidence_scheduling(self):; symbols: validate_confidence_scheduling，涉及 `validate_confidence_scheduling`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +7/-5 (12 lines); hunks: -2171,8 +2171,8 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; -2181,12 +2181,14 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution
  - `tensorrt_llm/_torch/speculative/dspark.py` modified +221/-33 (254 lines); hunks: -1288,7 +1288,9 @@ def _fork_backfill_projection(; -1464,6 +1466,205 @@ def _draft_gen_block_batched(; symbols: _fork_backfill_projection, _draft_gen_block_batched, _snapshot_persistent_state, _restore_persistent_state
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +21/-2 (23 lines); hunks: -69,7 +69,11; -106,6 +110,13 @@ def resolve_runtime_draft_len(; symbols: resolve_runtime_draft_len, dspark_schedules_draft_len, uses_full_generation_page_table, _get_all_rank_num_tokens_and_spec_counts
  - `tensorrt_llm/llmapi/llm_args.py` modified +7/-0 (7 lines); hunks: -4510,6 +4510,13 @@ def validate_confidence_scheduling(self):; symbols: validate_confidence_scheduling
  - `tensorrt_llm/_torch/speculative/interface.py` modified +5/-1 (6 lines); hunks: -534,7 +534,8 @@ def support_capturable_guided_decoder(self):; -746,6 +747,9 @@ class SpecMetadata:; symbols: support_capturable_guided_decoder, support_dynamic_draft_len, need_load_draft_weights, SpecMetadata
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2171,8 +2171,8 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
-                    [local_rows, decoder_rows, required, 6, 1, 1],
-                    [513, peer_rows, peer_required, 9, 2, 2],
+                    [local_rows, decoder_rows, required, 6, 1, 1, 3],
+                    [513, peer_rows, peer_required, 9, 2, 2, 0],
@@ -2181,12 +2181,14 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
-        spec = SimpleNamespace(dp_num_tokens=lambda: 6, seq_lens=[6], num_generations=1)
diff -- tensorrt_llm/_torch/speculative/dspark.py
@@ -1288,7 +1288,9 @@ def _fork_backfill_projection(
-            width <= 1
+            # The draft step back-fills max_draft_len rows per request, so only
+            # a full-length window projects exactly the rows it takes.
+            spec_metadata.runtime_draft_len != self.max_draft_len
@@ -1464,6 +1466,205 @@ def _draft_gen_block_batched(
+    def _snapshot_persistent_state(self) -> tuple:
diff -- tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py
@@ -69,7 +69,11 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +7/-5
  - runtime: `tensorrt_llm/_torch/speculative/dspark.py` modified +221/-33; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +21/-2; `tensorrt_llm/llmapi/llm_args.py` modified +7/-0; `tensorrt_llm/_torch/speculative/interface.py` modified +5/-1; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/metadata.py` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22414 - [TRTLLM-16622][feat] DeepSeek-V4.1: MXFP4 Engram tables

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22414
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `befcc89dcf1f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+296/-78，可读 patch 866 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0 (43 lines); hunks: -63,6 +63,7; -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tup...; symbols: logical_shape, parse_quantization_layout, engram_table_is_mxfp4，涉及 `logical_shape, parse_quantization_layout, engram_table_is_mxfp4`；`tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7 (25 lines); hunks: -52,6 +52,7; -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], l...; symbols: _engram_table_share_key, DeepseekV41Engram, __init__, _load_from_state_dict，涉及 `_engram_table_share_key, DeepseekV41Engram, __init__`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26 (82 lines); hunks: -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:; -100,7 +118,7 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _buckets, _checkpoint, _table_values, _config，涉及 `_buckets, _checkpoint, _table_values`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0 (43 lines); hunks: -63,6 +63,7; -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tup...; symbols: logical_shape, parse_quantization_layout, engram_table_is_mxfp4
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7 (25 lines); hunks: -52,6 +52,7; -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], l...; symbols: _engram_table_share_key, DeepseekV41Engram, __init__, _load_from_state_dict
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26 (82 lines); hunks: -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:; -100,7 +118,7 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _buckets, _checkpoint, _table_values, _config
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -63,6 +63,7 @@
+    "engram_table_is_mxfp4",
@@ -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tuple[int, ...]:
+# Engram tables of a checkpoint with ``quantization_config.engram_embed_quant == "mxfp4"``: e2m1
+# pairs in uint8, element ``2k`` in byte ``k``'s low nibble, one e8m0 scale per 32 columns.
+_ENGRAM_EMBED_MXFP4 = DeepseekV41QuantLayout(
+    weight_dtype="mxfp4_e2m1",
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -52,6 +52,7 @@
+    engram_table_is_mxfp4,
@@ -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], layer_id: int) -> Opt
-    """Pinned-CPU FP8 lookup, keys-first WKV and FP32 gating, without convolution.
+    """Pinned-CPU FP8 or MXFP4 (``table_mxfp4``) lookup, keys-first WKV and FP32 gating, without
+    convolution.
@@ -452,6 +454,7 @@ def __init__(
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7
  - tests: `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22360 - [TRTLLM-16622][perf] DeepSeek-V4.1: mHC split boundaries and coefficient kernels for decode batches

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22360
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `079a3fb6bc3c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+3167/-107，可读 patch 3729 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21 (84 lines); hunks: -60,9 +60,12; -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:; symbols: apply, _mhc_split, _mhc_fused_allreduce, forward，涉及 `apply, _mhc_split, _mhc_fused_allreduce`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21 (84 lines); hunks: -60,9 +60,12; -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:; symbols: apply, _mhc_split, _mhc_fused_allreduce, forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -60,9 +60,12 @@
+    LOWM_MAX_TOKENS,
+    MMA_SYNC_MAX_TOKENS,
+    mhc_post_collapse_norm,
@@ -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:
-    def _mhc_split(self, num_tokens: int) -> bool:
-        """Split this layer's boundaries: decode-sized rows under CUDA-graph multi-stream.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22336 - [TRTLLM-17681][test] Select MoE implementations by tactic in tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22336
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/deepseek_v41_serving.py`, `tests/integration/defs/test_deepseek_v41_ced.py`；关联提交 `5e539ccff189`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 51 个文件，+1621/-1003，可读 patch 2875 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -15,6 +15,7; -56,7 +57,7 @@ def ced_llm():; symbols: ced_llm，涉及 `ced_llm`；`tests/integration/defs/deepseek_v41_serving.py` modified +1/-1 (2 lines); hunks: -49,7 +49,7 @@ def model_kwargs(tp_size: int = 4, *, attention_dp: bool = Fal...; symbols: model_kwargs，涉及 `model_kwargs`；`tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` modified +86/-12 (98 lines); hunks: -605,7 +605,10 @@ impl_cls = impl_class_for(report) # raises, with the full t...; -839,14 +842,85 @@ Add a member to `MoEDep` or `MoEEnvFlag` and a probe funct...。
- 代码 diff 细节:
  - `tests/integration/defs/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -15,6 +15,7; -56,7 +57,7 @@ def ced_llm():; symbols: ced_llm
  - `tests/integration/defs/deepseek_v41_serving.py` modified +1/-1 (2 lines); hunks: -49,7 +49,7 @@ def model_kwargs(tp_size: int = 4, *, attention_dp: bool = Fal...; symbols: model_kwargs
  - `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` modified +86/-12 (98 lines); hunks: -605,7 +605,10 @@ impl_cls = impl_class_for(report) # raises, with the full t...; -839,14 +842,85 @@ Add a member to `MoEDep` or `MoEEnvFlag` and a probe funct...
- 关键代码摘录:

```diff
diff -- tests/integration/defs/test_deepseek_v41_ced.py
@@ -15,6 +15,7 @@
+from test_common.moe_tactics import sm100f_moe_tactic_or_cutlass
@@ -56,7 +57,7 @@ def ced_llm():
-        moe_config={"backend": "TRTLLM"},
+        moe_config={"tactic": sm100f_moe_tactic_or_cutlass("trtllm_gen")},
diff -- tests/integration/defs/deepseek_v41_serving.py
@@ -49,7 +49,7 @@ def model_kwargs(tp_size: int = 4, *, attention_dp: bool = False) -> dict[str, o
-        "moe_config": {"backend": "CUTLASS", "disable_finalize_fusion": True},
+        "moe_config": {"tactic": "cutlass", "disable_finalize_fusion": True},
diff -- tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md
@@ -605,7 +605,10 @@ impl_cls = impl_class_for(report)      # raises, with the full trail, if nothing
-to any `backend` other than `AUTO`. Validation is split in two. Parsing a
+to any `backend` other than `AUTO`. A selection is either a pin (a tactic) or
+auto (neither set); `backend` literals other than `AUTO` are planned for
+deprecation (see [Pin or auto](#pin-or-auto-what-a-selection-promises)).
+Validation is split in two. Parsing a
@@ -839,14 +842,85 @@ Add a member to `MoEDep` or `MoEEnvFlag` and a probe function to the table in
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/test_deepseek_v41_ced.py` modified +2/-1; `tests/integration/defs/deepseek_v41_serving.py` modified +1/-1
  - runtime: `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` modified +86/-12
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/test_deepseek_v41_ced.py`, `tests/integration/defs/deepseek_v41_serving.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22364 - [TRTLLM-16622][perf] DeepSeek-V4.1: Engram decode hashes and history scatter in one launch, pair gathers and a prologue fork

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22364
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `6e0b82f87d69`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+861/-110，可读 patch 1478 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29 (273 lines); hunks: -26,7 +26,7; -70,7 +70,7; symbols: __init__, _EngramKvPair, launch_on, take，涉及 `__init__, _EngramKvPair, launch_on`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0 (4 lines); hunks: -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _hash_provider，涉及 `_hash_provider`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29 (273 lines); hunks: -26,7 +26,7; -70,7 +70,7; symbols: __init__, _EngramKvPair, launch_on, take
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0 (4 lines); hunks: -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _hash_provider
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -26,7 +26,7 @@
-from tensorrt_llm._utils import mpi_disabled
+from tensorrt_llm._utils import is_blackwell_datacenter, mpi_disabled
@@ -70,7 +70,7 @@
-from ..utils import AuxStreamType, MxFp8QuantizedTensor
+from ..utils import AuxStreamType, MxFp8QuantizedTensor, decode_stream_priority
@@ -94,6 +94,7 @@
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:
+    provider._moduli_keys = {0: tuple(tuple(moduli) for moduli in provider._moduli_ints[0])}
+    provider._cached_hash_stacks = {}
+    provider._multiplier_stack = None
+    provider._moduli_stack = (provider._moduli_keys[0],)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29
  - tests: `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22355 - [TRTLLM-16622][perf] DeepSeek-V4.1: cheaper executor, scheduler and sampler host work per step

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22355
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `886ac90c524c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+890/-223，可读 patch 2144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5 (11 lines); hunks: -3890,11 +3890,12 @@ def prepare_request_inputs(; symbols: prepare_request_inputs，涉及 `prepare_request_inputs`；`tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; symbols: test_adp_replay_counts_follow_final_execution，涉及 `test_adp_replay_counts_follow_final_execution`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5 (11 lines); hunks: -3890,11 +3890,12 @@ def prepare_request_inputs(; symbols: prepare_request_inputs
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; symbols: test_adp_replay_counts_follow_final_execution
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -3890,11 +3890,12 @@ def prepare_request_inputs(
-        contexts.extend(
-            request
-            for request in scheduled_requests.generation_requests
-            if not request.is_dummy and request.py_request_id in promoted_context_request_ids
-        )
+        if promoted_context_request_ids:
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
+            cuda_graph_runner=None,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22363 - [TRTLLM-16622][perf] DeepSeek-V4.1: MoE decode at attention TP with FC1-only TRTLLM-Gen runs, a CuTe DSL FC2, one-cluster routing and dynamic EP

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22363
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `97e061417cce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+1944/-220，可读 patch 3100 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1 (17 lines); hunks: -18,7 +18,7; -70,6 +70,7; symbols: _AttentionDPEngramEmbeddings, DeepseekV41Model, __init__，涉及 `_AttentionDPEngramEmbeddings, DeepseekV41Model, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1 (17 lines); hunks: -18,7 +18,7; -70,6 +70,7; symbols: _AttentionDPEngramEmbeddings, DeepseekV41Model, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -18,7 +18,7 @@
-from dataclasses import dataclass, field
+from dataclasses import dataclass, field, replace
@@ -70,6 +70,7 @@
+from ..moe.fused_moe.impl_contract import MOE_DECODE_OPTIONS, MoEDecodeOptions
@@ -334,6 +335,9 @@ class _AttentionDPEngramEmbeddings:
+# MoE calls of up to this many rows (decode sizes, where the 8-row FC2 cubin tiles run in rounds) take the CuTe DSL
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22352 - [TRTLLM-16622][feat] DeepSeek-V4.1: restore earlier encoder checkpoints without shortening prefix reuse (KVCacheManagerV2 OPTIONAL endpoints)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22352
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `8727fd0b19e2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+1537/-338，可读 patch 3294 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16 (188 lines); hunks: -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):; -77,10 +78,11 @@ def reference(model, metadata, ids, prefix=256, chunks=None,...; symbols: _prepare_chunk, reference，涉及 `_prepare_chunk, reference`；`tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30 (82 lines); hunks: -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; -132,11 +133,16 @@ def test_partial_global_hit_copies_tail_and_replays_encode...; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing，涉及 `test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6 (19 lines); hunks: -520,7 +520,9 @@ def check(indices, rows, counts, label):; -854,7 +856,7 @@ def cache(local_mapping: Mapping) -> Iterator[tuple]:; symbols: check, _replay_attention, cache, check_floor，涉及 `check, _replay_attention, cache`；`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134 (399 lines); hunks: -61,7 +61,7 @@ int64_t sumSlotBytes(StorageManager const& storage, CacheLevel...; -130,7 +130,9 @@ KvCache::KvCache(KvCacheManager& manager, ReuseScope reuseSc...。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16 (188 lines); hunks: -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):; -77,10 +78,11 @@ def reference(model, metadata, ids, prefix=256, chunks=None,...; symbols: _prepare_chunk, reference
  - `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30 (82 lines); hunks: -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; -132,11 +133,16 @@ def test_partial_global_hit_copies_tail_and_replays_encode...; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6 (19 lines); hunks: -520,7 +520,9 @@ def check(indices, rows, counts, label):; -854,7 +856,7 @@ def cache(local_mapping: Mapping) -> Iterator[tuple]:; symbols: check, _replay_attention, cache, check_floor
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134 (399 lines); hunks: -61,7 +61,7 @@ int64_t sumSlotBytes(StorageManager const& storage, CacheLevel...; -130,7 +130,9 @@ KvCache::KvCache(KvCacheManager& manager, ReuseScope reuseSc...
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/cache_manager.py` modified +117/-19 (136 lines); hunks: -175,6 +175,18 @@ def _get_replay_capture_window(; -271,7 +283,7 @@ class _CSA2LayerKind(Enum):; symbols: _get_replay_capture_window, _validate_encoder_replay_window, _swa_cache_window, _CSA2LayerKind
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py
@@ -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):
-def reference(model, metadata, ids, prefix=256, chunks=None, window=128, *, request):
-    """Explicit frozen Global encoder and final-window Decoder, without replay plans."""
-    start, end = max(0, prefix - window), ids.numel()
+def reference(model, metadata, ids, prefix=256, chunks=None, window=128, *, request, start, floor):
+    """Explicit layer loop from the request's recovery start and read floor: frozen Global
+    encoder and final-window Decoder."""
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py
@@ -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(
-@pytest.mark.parametrize("prefix", [129, 255])
-def test_partial_global_hit_copies_tail_and_replays_encoder(cache_config, monkeypatch, prefix):
-    from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay
+@pytest.mark.parametrize("prefix,source_end", [(129, 384), (254, 384), (255, 384), (253, 255)])
+def test_partial_global_hit_copies_tail_and_replays_encoder(
+    cache_config, monkeypatch, prefix, source_end
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -520,7 +520,9 @@ def check(indices, rows, counts, label):
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16; `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6
  - runtime: `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134; `tensorrt_llm/_torch/attention/backends/sparse/csa2/cache_manager.py` modified +117/-19; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.cpp` modified +88/-8; `cpp/tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.cpp` modified +37/-17; `tensorrt_llm/runtime/kv_cache_manager_v2/__init__.pyi` modified +35/-10
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22370 - [TRTLLM-16622][perf] DeepSeek-V4.1: steady decode-step prepare, row-bounded CSA2 page tables and cross-rank tactic merge

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22370
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `7a8a07721021`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+3359/-505，可读 patch 5680 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3 (25 lines); hunks: -57,7 +57,13; -73,6 +79,7; symbols: DeepseekV41ForCausalLM, runtime_hooks, __pp_init__, forward，涉及 `DeepseekV41ForCausalLM, runtime_hooks, __pp_init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3 (25 lines); hunks: -57,7 +57,13; -73,6 +79,7; symbols: DeepseekV41ForCausalLM, runtime_hooks, __pp_init__, forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -57,7 +57,13 @@
-from ..modules.engram import Engram, ShardedFp8MultiHeadEmbedding, adp_exchange, engram_gate
+from ..modules.engram import (
+    Engram,
+    EngramPreReplayHook,
+    ShardedFp8MultiHeadEmbedding,
+    adp_exchange,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22694 - [None][perf] Enable qualified SM107 DeepSeek-V4.1 decode paths

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22694
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `837548d6ce55`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+2043/-437，可读 patch 3542 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21 (95 lines); hunks: -26,7 +26,7; -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:; symbols: __init__, _EngramKvPair, on_first_use，涉及 `__init__, _EngramKvPair, on_first_use`；`tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0 (93 lines); hunks: -56,6 +56,7; -68,6 +69,98; symbols: test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit, test_engram_wkv_pair_joins_projection_once，涉及 `test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21 (95 lines); hunks: -26,7 +26,7; -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:; symbols: __init__, _EngramKvPair, on_first_use
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0 (93 lines); hunks: -56,6 +56,7; -68,6 +69,98; symbols: test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit, test_engram_wkv_pair_joins_projection_once
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -26,7 +26,7 @@
-from tensorrt_llm._utils import is_blackwell_datacenter, mpi_disabled
+from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, mpi_disabled
@@ -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:
+# SM107 pairs the small TP8 WKV projections and gathers on the consuming stream.
+_SM107_ENGRAM_PAIR_MAX_ROWS = 8
-    """Two Engram layers' WKV shards ``[rows, out / tp]``, gathered in one launch on the Engram
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -56,6 +56,7 @@
+    _EngramKvPair,
@@ -68,6 +69,98 @@
+@pytest.mark.parametrize(
+    "capability,tp_size,attention_dp,pair_on_consumer,schedule",
+    [
+        ((10, 7), 8, False, True, {0: (1, 14)}),
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22367 - [TRTLLM-16622][perf] DeepSeek-V4.1: mHC all-reduce boundaries

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22367
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `125850cb2e0b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+833/-128，可读 patch 1426 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6 (63 lines); hunks: -206,6 +206,35 @@ def forward(; -245,6 +274,8 @@ def _forward_live_rows(self, hidden_states, positions, attn_...; symbols: forward, _forward, _forward_live_rows, forward_live_rows，涉及 `forward, _forward, _forward_live_rows`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6 (63 lines); hunks: -206,6 +206,35 @@ def forward(; -245,6 +274,8 @@ def _forward_live_rows(self, hidden_states, positions, attn_...; symbols: forward, _forward, _forward_live_rows, forward_live_rows
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -206,6 +206,35 @@ def forward(
+        # O-B's TP reduction takes the caller's parameters, e.g. an early PDL trigger.
+        self.o_b_all_reduce_params = all_reduce_params
+        try:
+            return self._forward(
+                position_ids,
+                hidden_states,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21333 - [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21333
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`；关联提交 `b976c4136ca0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 46 个文件，+2785/-211，可读 patch 3881 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +0/-8 (8 lines); hunks: -72,10 +72,6 @@ def __init__(self, model_config: ModelConfig) -> None:; -96,10 +92,6 @@ def draft_config(self):; symbols: __init__, language_model, samples_from_vocab_shards, draft_config，涉及 `__init__, language_model, samples_from_vocab_shards`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +0/-8 (8 lines); hunks: -72,10 +72,6 @@ def __init__(self, model_config: ModelConfig) -> None:; -96,10 +92,6 @@ def draft_config(self):; symbols: __init__, language_model, samples_from_vocab_shards, draft_config
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -72,10 +72,6 @@ def __init__(self, model_config: ModelConfig) -> None:
-    @property
-    def language_model(self):
-        return self.llm
@@ -96,10 +92,6 @@ def draft_config(self):
-    @property
-    def text_embedding_layer(self):
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +0/-8
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22656 - [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22656
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；关联提交 `6610b4154cb6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 105 个文件，+8035/-2093，可读 patch 12363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +25/-10 (35 lines); hunks: -20,7 +20,9; -56,9 +58,9 @@ def test_dspark_generation_never_silently_substitutes_missing_...; symbols: test_dspark_generation_never_silently_substitutes_missing_captures, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_stage_collapses_with_previous_not_current_mix, fake_init，涉及 `test_dspark_generation_never_silently_substitutes_missing_captures, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_stage_collapses_with_previous_not_current_mix`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +3/-2 (5 lines); hunks: -1258,7 +1258,7 @@ def _run_decoder_pass_graph() -> None:; -1370,7 +1370,7 @@ def test_attention_dp_decoder_pass_graph(parallel_moe_exec...; symbols: _run_decoder_pass_graph, test_attention_dp_decoder_pass_graph, _dep2_engram_config, _run_encoder_pass_graph，涉及 `_run_decoder_pass_graph, test_attention_dp_decoder_pass_graph, _dep2_engram_config`；`tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -458,6 +458,7 @@ def test_dspark_scratch_preserves_reserved_pages(cache_confi...; -521,7 +522,7 @@ def test_dspark_verification_retains_all_generation_rows(; symbols: test_dspark_scratch_preserves_reserved_pages, test_dspark_verification_retains_all_generation_rows，涉及 `test_dspark_scratch_preserves_reserved_pages, test_dspark_verification_retains_all_generation_rows`；`tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0 (8 lines); hunks: -966,6 +966,14 @@ class LlmRequest(tensorrt_llm.bindings.internal.batch_manag...; symbols: LlmRequest, kv_cache_retention_config, __init__，涉及 `LlmRequest, kv_cache_retention_config, __init__`。
- 代码 diff 细节:
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +25/-10 (35 lines); hunks: -20,7 +20,9; -56,9 +58,9 @@ def test_dspark_generation_never_silently_substitutes_missing_...; symbols: test_dspark_generation_never_silently_substitutes_missing_captures, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_stage_collapses_with_previous_not_current_mix, fake_init
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +3/-2 (5 lines); hunks: -1258,7 +1258,7 @@ def _run_decoder_pass_graph() -> None:; -1370,7 +1370,7 @@ def test_attention_dp_decoder_pass_graph(parallel_moe_exec...; symbols: _run_decoder_pass_graph, test_attention_dp_decoder_pass_graph, _dep2_engram_config, _run_encoder_pass_graph
  - `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -458,6 +458,7 @@ def test_dspark_scratch_preserves_reserved_pages(cache_confi...; -521,7 +522,7 @@ def test_dspark_verification_retains_all_generation_rows(; symbols: test_dspark_scratch_preserves_reserved_pages, test_dspark_verification_retains_all_generation_rows
  - `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0 (8 lines); hunks: -966,6 +966,14 @@ class LlmRequest(tensorrt_llm.bindings.internal.batch_manag...; symbols: LlmRequest, kv_cache_retention_config, __init__
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -20,7 +20,9 @@
+from test_common.interface_checks import mock_target
+from transformers import PretrainedConfig
@@ -56,9 +58,9 @@ def test_dspark_generation_never_silently_substitutes_missing_captures():
-            worker,
+            (worker),
-            metadata,
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -1258,7 +1258,7 @@ def _run_decoder_pass_graph() -> None:
-    from test_modeling_deepseekv41 import _tiny_v41_model_config
+    from _torch.modeling.test_modeling_deepseekv41 import _tiny_v41_model_config
@@ -1370,7 +1370,7 @@ def test_attention_dp_decoder_pass_graph(parallel_moe_executor: MPIPoolExecutor
-    from test_modeling_deepseekv41 import RELEASE_CHECKPOINT, V41_TINY_TEXT_CONFIG
+    from _torch.modeling.test_modeling_deepseekv41 import RELEASE_CHECKPOINT, V41_TINY_TEXT_CONFIG
@@ -1502,6 +1502,7 @@ def _run_encoder_pass_graph() -> None:
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_ced.py
@@ -458,6 +458,7 @@ def test_dspark_scratch_preserves_reserved_pages(cache_config, monkeypatch):
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +25/-10; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +3/-2; `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-1
  - runtime: `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21052 - [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21052
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/deepseek_v41_vision.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`；关联提交 `921ec5a63bba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+2498/-917，可读 patch 5240 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +70/-18 (88 lines); hunks: -26,6 +26,7; -198,6 +199,9 @@ def test_complete_vision_and_aligner_match_reference(; symbols: test_complete_vision_and_aligner_match_reference, test_wrapper_encodes_image_spans_and_tracks_active_positions, test_wrapper_bounds_image_batches, encode，涉及 `test_complete_vision_and_aligner_match_reference, test_wrapper_encodes_image_spans_and_tracks_active_positions, test_wrapper_bounds_image_batches`；`tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +61/-26 (87 lines); hunks: -11,16 +11,22; -185,42 +191,71 @@ def load_image_weight(; symbols: load_image_weight, _encode_images, encode_multimodal_inputs, get_language_model_extra_forward_kwargs，涉及 `load_image_weight, _encode_images, encode_multimodal_inputs`；`tensorrt_llm/_torch/models/deepseek_v41_vision.py` modified +27/-16 (43 lines); hunks: -63,7 +63,7 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; -75,19 +75,19 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; symbols: __init__, forward, _DeepseekV41VisionAttention，涉及 `__init__, forward, _DeepseekV41VisionAttention`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +70/-18 (88 lines); hunks: -26,6 +26,7; -198,6 +199,9 @@ def test_complete_vision_and_aligner_match_reference(; symbols: test_complete_vision_and_aligner_match_reference, test_wrapper_encodes_image_spans_and_tracks_active_positions, test_wrapper_bounds_image_batches, encode
  - `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +61/-26 (87 lines); hunks: -11,16 +11,22; -185,42 +191,71 @@ def load_image_weight(; symbols: load_image_weight, _encode_images, encode_multimodal_inputs, get_language_model_extra_forward_kwargs
  - `tensorrt_llm/_torch/models/deepseek_v41_vision.py` modified +27/-16 (43 lines); hunks: -63,7 +63,7 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; -75,19 +75,19 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; symbols: __init__, forward, _DeepseekV41VisionAttention
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py
@@ -26,6 +26,7 @@
+from tensorrt_llm._torch.pyexecutor.engine.multimodal import setup_mm_encoder_attn_metadata
@@ -198,6 +199,9 @@ def test_complete_vision_and_aligner_match_reference(
+    torch.testing.assert_close(model(patches.flatten(2), 4, 5), model(patches, 4, 5))
+    patch = patches[:1].flatten(1)
+    torch.testing.assert_close(model(patch.unsqueeze(0), 1, 1), model(patch, 1, 1).unsqueeze(0))
@@ -217,27 +221,41 @@ def test_wrapper_encodes_image_spans_and_tracks_active_positions(
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -11,16 +11,22 @@
+    MultimodalItemMetadata,
+    MultimodalItemPartition,
-from tensorrt_llm.inputs.multimodal import MultimodalParams
+from tensorrt_llm.inputs.multimodal import MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalParams
-from .modeling_multimodal_mixin import MultimodalModelMixin
+from .modeling_multimodal_mixin import (
diff -- tensorrt_llm/_torch/models/deepseek_v41_vision.py
@@ -63,7 +63,7 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +70/-18
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +61/-26; `tensorrt_llm/_torch/models/deepseek_v41_vision.py` modified +27/-16
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22368 - [TRTLLM-16622][perf] DeepSeek-V4.1: CSA2 small-M decode with keys-as-M direct decode, rotated-back output and projection prefetch

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22368
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `8ff2f5ffb6fc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+1318/-157，可读 patch 2516 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0 (3 lines); hunks: -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0 (3 lines); hunks: -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):; symbols: forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):
+            join_swa_refresh = getattr(attn_metadata, "join_swa_refresh_fork", None)
+            if join_swa_refresh is not None:
+                join_swa_refresh()
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22866 - [None][feat] BREAKING: Support V4.1 CTX DSpark with unified draft KV

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22866
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py` 等 8 个文件；关联提交 `39a2b2959adf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 54 个文件，+4514/-315，可读 patch 6808 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +170/-7 (177 lines); hunks: -14,9 +14,9; -27,12 +27,17; symbols: __init__, _draft_sparse_config, _DSv41DSparkContextBlock, _DSv41DSparkContextDraftModel，涉及 `__init__, _draft_sparse_config, _DSv41DSparkContextBlock`；`tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6 (51 lines); hunks: -1240,6 +1240,21 @@ def _mhc_split(; -1297,6 +1312,7 @@ def forward(; symbols: _mhc_split, _capture_pass_rows, capture, _mhc_fused_allreduce，涉及 `_mhc_split, _capture_pass_rows, capture`；`tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0 (11 lines); hunks: -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_...; symbols: disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role，涉及 `disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role`；`tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0 (7 lines); hunks: -45,6 +45,7; -68,11 +69,13 @@ class PassRows:; symbols: PassRows, clear, live_counts, _replay，涉及 `PassRows, clear, live_counts`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +170/-7 (177 lines); hunks: -14,9 +14,9; -27,12 +27,17; symbols: __init__, _draft_sparse_config, _DSv41DSparkContextBlock, _DSv41DSparkContextDraftModel
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6 (51 lines); hunks: -1240,6 +1240,21 @@ def _mhc_split(; -1297,6 +1312,7 @@ def forward(; symbols: _mhc_split, _capture_pass_rows, capture, _mhc_fused_allreduce
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0 (11 lines); hunks: -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_...; symbols: disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role
  - `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0 (7 lines); hunks: -45,6 +45,7; -68,11 +69,13 @@ class PassRows:; symbols: PassRows, clear, live_counts, _replay
  - `tensorrt_llm/_torch/speculative/dspark_v41.py` added +776/-0 (776 lines); hunks: -0,0 +1,776; symbols: DSparkCopySite, DSv41DSparkWorker, __init__, _allocate_context_storage
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -14,9 +14,9 @@
-The worker owns separate per-stage sliding-window context KV. It seeds those
-windows from target layer-entry captures and back-fills all accepted positions;
-the draft block attends non-causally to its own positions. V4.1 differs from V4
+The CSA2 manager owns the per-stage draft KV pages. The worker seeds those
+pages from target layer-entry captures and back-fills accepted positions.
+The draft block attends non-causally to its own positions. V4.1 differs from V4
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1240,6 +1240,21 @@ def _mhc_split(
+    def _capture_pass_rows(self, residual: torch.Tensor, live: PassRows) -> None:
+        """Capture live decoder rows into this forward's speculative buffer."""
+        def capture(states: torch.Tensor) -> None:
+            metadata = live.spec_metadata
+            if not live.rows or metadata is None:
+                return
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_on_generation: bool)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +170/-7; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6; `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0; `tensorrt_llm/_torch/speculative/dspark_v41.py` added +776/-0
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py` added +449/-0; `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +175/-2; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +70/-3
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22880 - [https://nvbugs/7144939][fix] DeepSeek-V4.1: compile row-count-specialized kernels during warmup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22880
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `593014ea7d32`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+362/-43，可读 patch 663 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, prewarm_decode_kernels, _precompute_engram_kv，涉及 `__init__, prewarm_decode_kernels, _precompute_engram_kv`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, prewarm_decode_kernels, _precompute_engram_kv
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs)
+    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
+        """Compile the mHC boundary kernels eager forwards choose by their row count, which a
+        request would otherwise build at the first size that reaches one. ``verify_batches``
+        changes nothing: eager verify batches take the same BF16, non-deferred boundaries."""
+        return sum(
+            hc.prewarm_boundary(max_num_tokens)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23345 - [https://nvbugs/7191154][docs] Clarify support for DS v4.1 Flash

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23345
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `60960846d78d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+23/-34，可读 patch 97 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32 (53 lines); hunks: -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:; -3672,8 +3650,8 @@ def _candidate_source_ratio(text: PretrainedConfig, candid...; symbols: assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions, _candidate_source_ratio，涉及 `assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32 (53 lines); hunks: -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:; -3672,8 +3650,8 @@ def _candidate_source_ratio(text: PretrainedConfig, candid...; symbols: assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions, _candidate_source_ratio
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:
-def _candidate_prefilter_is_wired(model_config: ModelConfig[PretrainedConfig]) -> bool:
-    """Whether this build actually runs both prefilter levels for this config.
-    Inspect the lowered ``CSA2Params.layout`` rather than the checkpoint
-    config, because that is the ownership and candidate plan CSA2Indexer reads:
-    the two can disagree, and the interesting direction is a checkpoint that
-    carries the three fields against a ``to_sparse_params`` that does not forward
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23330 - [https://nvbugs/7191627][fix] Restrict CuteDSL NVFP4 FC1 output zeroing to dense all-to-all layouts

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23330
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`；关联提交 `2846327dc01f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+434/-7，可读 patch 655 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-0 (36 lines); hunks: -14,8 +14,11; -44,6 +47,7; symbols: _nvfp4_input, _preserve_env_var, _run_shared_moe，涉及 `_nvfp4_input, _preserve_env_var, _run_shared_moe`；`tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py` modified +46/-3 (49 lines); hunks: -14,6 +14,7; -66,6 +67,11; symbols: run_moe, run_moe_nvfp4，涉及 `run_moe, run_moe_nvfp4`；`tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` modified +6/-2 (8 lines); hunks: -155,6 +155,10 @@ def supports_post_quant_dispatch(self) -> bool:; -211,7 +215,7 @@ def dispatch(; symbols: supports_post_quant_dispatch, dispatch_output_is_compact, is_workload_feasible, dispatch，涉及 `supports_post_quant_dispatch, dispatch_output_is_compact, is_workload_feasible`；`tensorrt_llm/_torch/moe/fused_moe/communication/base.py` modified +4/-0 (4 lines); hunks: -172,6 +172,10 @@ def carries_unrouted_rows(self) -> bool:; symbols: carries_unrouted_rows, dispatch_output_is_compact, uses_internal_dispatch_quantization，涉及 `carries_unrouted_rows, dispatch_output_is_compact, uses_internal_dispatch_quantization`。
- 代码 diff 细节:
  - `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-0 (36 lines); hunks: -14,8 +14,11; -44,6 +47,7; symbols: _nvfp4_input, _preserve_env_var, _run_shared_moe
  - `tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py` modified +46/-3 (49 lines); hunks: -14,6 +14,7; -66,6 +67,11; symbols: run_moe, run_moe_nvfp4
  - `tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` modified +6/-2 (8 lines); hunks: -155,6 +155,10 @@ def supports_post_quant_dispatch(self) -> bool:; -211,7 +215,7 @@ def dispatch(; symbols: supports_post_quant_dispatch, dispatch_output_is_compact, is_workload_feasible, dispatch
  - `tensorrt_llm/_torch/moe/fused_moe/communication/base.py` modified +4/-0 (4 lines); hunks: -172,6 +172,10 @@ def carries_unrouted_rows(self) -> bool:; symbols: carries_unrouted_rows, dispatch_output_is_compact, uses_internal_dispatch_quantization
  - `tensorrt_llm/_torch/moe/fused_moe/impl_contract.py` modified +3/-0 (3 lines); hunks: -736,6 +736,9 @@ class MoECommPlan:; symbols: MoECommPlan
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py
@@ -14,8 +14,11 @@
+import os
+from collections.abc import Iterator
+from contextlib import contextmanager, nullcontext
@@ -44,6 +47,7 @@
+from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency import DeepEPLowLatency
@@ -154,6 +158,19 @@ def _nvfp4_input(x: torch.Tensor, scale: torch.Tensor) -> Fp4QuantizedTensor:
diff -- tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py
@@ -14,6 +14,7 @@
+import functools
@@ -66,6 +67,11 @@
+# Maximum moe_ep_size / effective_top_k ratio for FC1 whole-buffer zeroing on
+# padded all-to-all outputs; sparser layouts use moe_output_memset_inplace.
+# Measured on GB300 (SM103), DeepSeek-V4, balanced routing: EP 2-32 at top_k 6, EP 4 at top_k 3.
+FC1_ZERO_MAX_EP_PER_TOP_K = 2
diff -- tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py
@@ -155,6 +155,10 @@ def supports_post_quant_dispatch(self) -> bool:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-0
  - runtime: `tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py` modified +46/-3; `tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` modified +6/-2; `tensorrt_llm/_torch/moe/fused_moe/communication/base.py` modified +4/-0; `tensorrt_llm/_torch/moe/fused_moe/impl_contract.py` modified +3/-0; `tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22792 - [TRTLLM-18168][feat] DeepSeek-V4.1: Flash NVFP4 modeling_v2 targets

- 状态/时间: merged / 2026-12-07T07:53:24Z

这份 [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) 为 GB300 上的 Flash NVFP4 分离式部署增加三个手写 ModelingV2 target。完整 git 补丁共 221 个文件、43,819 行 diff（+42,381/−2）。本卡核对了路由、拒绝条件、权重格式、每步分支及精度测试调用方。其余各算子封装与数值用例仅计入文件清单，本次未复跑 GPU 数值验证。

路由识别文本模型，也能识别关闭视觉编码器后复合 checkpoint 的文本部分。它要求 SM103，核对 Flash 的 40 层、隐藏维度 5,120、384 个路由专家及 query LoRA rank 1,280，并逐层检查专家权重是否为 NVFP4。KV 缓存须为 FP8，稀疏注意力须为 CSA2。拒绝条件还检查每页 128 token 以及 candidate-source 层。auto 模式遇到不支持的设置会回到内置模型；测量特定 target 时用 `modeling_v2="require"`，配置不匹配就能在启动时发现。[路由](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py#L74-L159) · [拒绝条件](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py#L100-L160) · [引擎入口](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/_router_index.py#L382-L419)

| Target | 路由接受的并行布局 |
|---|---|
| `dep2` | 上下文端，2 个 rank，attention DP，MoE TP1/EP2。禁止投机解码。 |
| `dep` | 生成端，8 或 32 个 rank，attention DP，MoE TP1，EP 跨全部 rank。 |
| `tep8` | 生成端，8 个 rank，attention TP8 并关闭 attention DP，MoE TP4/EP2。 |

引擎启动时选 target。每个 step 还要按实际行数和请求类型选择注意力路径。`dep` 和 `tep8` 对只有生成请求的 eager step，即使各请求行数不同也可以走 paged decode。超过 4,096 行的 eager step 走通用路径；同宽度的生成 CUDA graph 预热与捕获仍走 paged decode。`dep2` 还要求各请求行数一致。`dep` 的判断如下。

```python
decode = getattr(attn_metadata, "num_contexts", 1) == 0 and (
    step.n <= _PAGED_MAX_ROWS or graph
)
```

[布局选择](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py#L167-L226) · [逐步分派](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py#L1354-L1370) · [分支用例](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_target_select.py)

上游精度测试指定 `require`，用聚合式引擎对每种布局跑 GSM8K。以 `2c9473ea8b8` 为基线时，作者报告 8-rank MegaMoE target 与内置模型的真实 DSpark 接受长度分别为 2.880 和 2.882。另行测量的设备步耗时和 AgentX 吞吐使用固定接受长度，其中 c7000 固定为 1.9。使用这些数字时应保留各自的测量口径和代码版本。下文的双节点 DEP4 压测覆盖另一种并行布局。[精度调用方](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py#L15-L40) · [PR 测量数据及基线](https://github.com/NVIDIA/TensorRT-LLM/pull/22792)

### PR #22971 - [TRTLLM-18337][test] Add multi-node DeepSeek V4.1 Flash stress coverage

- 状态/时间: merged / 2026-12-07T07:53:24Z

这份 [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) 加入双节点 QA，用持续负载检查跨机 KV 传输，并在压测后检查模型回答。完整 git 补丁共 13 个文件、1,738 行 diff（+1,323/−141）。本卡核对了 QA 注册项、两端 worker 配置、请求计数、节点间等待期限及 GSM8K/DSpark 验收。每个节点运行一组四卡 attention DP/EP worker，两端都启用五个 draft 的 DSpark，保证 KV 传输配置相容。每份模型占四个 rank，超出上一张卡的三种 ModelingV2 target 布局。[两端配置](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml) · [QA 注册](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/test_lists/qa/functional/llm_function_multinode.yml)

AIPerf 以并发 512 发起 50,000 次请求，每次输入 8,192 个 token，平均输出 1,024 个 token，取消率设为 10%。先剔除取消请求，计算其余请求的错误率，再从导出记录分别清点取消数和成功数。配置中的下限如下。

```yaml
  min_cancelled_requests: 2500
  # Require sustained decoding even if client cancellation behavior changes.
  min_successful_requests: 40000
```

大量取消时，即使报错率很低，也可能只剩下少量成功解码。合入的 CPU 测试会拒绝这种结果，还单独验证在 metadata 中标注取消的请求。压测结束后，同一组 worker 继续跑 GSM8K。接受长度取总生成 token 数除以重建的总迭代数，要求至少达到 3.0。作者在早期版本 `16e5ae851b` 测到 44,900 个成功请求、5,100 个取消请求；该次测量发生在两端统一启用 DSpark 之前。合入版本的端到端结果仍需双节点实测。[请求覆盖与压测后检查](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/stress_test/disaggregated/test_multinode.py#L395-L464) · [接受长度计算](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/deepseek_v41_gsm8k.py#L183-L222) · [CPU 回归用例](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/unittest/others/test_multinode_stress_gates.py)

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
