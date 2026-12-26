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
| `tensorrt_llm/_torch/configs/deepseek_v41.py` | [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727), [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438), [#22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414), [#22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866), [#23779](https://github.com/NVIDIA/TensorRT-LLM/pull/23779), [#24431](https://github.com/NVIDIA/TensorRT-LLM/pull/24431) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/a2a_experts.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/common.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/csrc/CMakeLists.txt` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/engram_hash.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629), [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.h` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouterOp.cpp` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/fake_ops.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/__init__.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/__init__.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188), [#24298](https://github.com/NVIDIA/TensorRT-LLM/pull/24298) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/shared_decode.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629), [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/moe_weights.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_fa2_attention.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/gemm/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/gemm/mxfp8_linear.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/cutlass_w4a8_mxfp4_moe.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/dsv4_gate_route.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/shared_expert_fp8_1x128.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/weights.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/__init__.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/cp_plan.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/weights.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23812](https://github.com/NVIDIA/TensorRT-LLM/pull/23812), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#24066](https://github.com/NVIDIA/TensorRT-LLM/pull/24066) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/weights.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23812](https://github.com/NVIDIA/TensorRT-LLM/pull/23812) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/weights.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23592](https://github.com/NVIDIA/TensorRT-LLM/pull/23592), [#23812](https://github.com/NVIDIA/TensorRT-LLM/pull/23812), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/megamoe.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#24066](https://github.com/NVIDIA/TensorRT-LLM/pull/24066) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291), [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23592](https://github.com/NVIDIA/TensorRT-LLM/pull/23592), [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806), [#23812](https://github.com/NVIDIA/TensorRT-LLM/pull/23812), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291), [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806), [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000), [#24136](https://github.com/NVIDIA/TensorRT-LLM/pull/24136) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23779](https://github.com/NVIDIA/TensorRT-LLM/pull/23779), [#24136](https://github.com/NVIDIA/TensorRT-LLM/pull/24136) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23812](https://github.com/NVIDIA/TensorRT-LLM/pull/23812) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py` | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291), [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/image_input.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629), [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806), [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000), [#24066](https://github.com/NVIDIA/TensorRT-LLM/pull/24066), [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/loaders.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/activation/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/activation/clamped_swiglu.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_bf16_lowm_proj.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_chunk_window.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compress.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compress_decode.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compressor.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_consumer_schedule.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_decoder_replay.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_gen_fmha.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#24069](https://github.com/NVIDIA/TensorRT-LLM/pull/24069) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_candidates.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23812](https://github.com/NVIDIA/TensorRT-LLM/pull/23812), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_descriptors.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| ... | 246 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f)（2026-12-26）
- git 追溯 PR 数: 95
- 原文档显式引用补充 PR 数: 2
- 当前文档总 PR 数: 97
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
| 2026-12-08 | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291) | merged | [None][feat] Refuse modeling_v2 step targets for engine features they do not declare | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` |
| 2026-12-08 | [#23187](https://github.com/NVIDIA/TensorRT-LLM/pull/23187) | merged | [None][perf] mHC: fuse lossless MoeSharedAdd and BF16 MoeCombinePlane into post-collapse norm | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-09 | [#23592](https://github.com/NVIDIA/TensorRT-LLM/pull/23592) | merged | [https://nvbugs/7125228][fix] Prewarm CSA2 query_gemm_rope and FP8 fixup kernels during decoder warmup | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` |
| 2026-12-09 | [#23296](https://github.com/NVIDIA/TensorRT-LLM/pull/23296) | merged | [None][perf] SM103 mHC/Norm: integrate deduplicated 256-bit Q-Norm 80T, TopkReduce, mHC Coef and Cluster PostCollapseNorm | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-12-10 | [#23124](https://github.com/NVIDIA/TensorRT-LLM/pull/23124) | merged | [None][perf] Shorten decode CUDA graph capture at startup | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-10 | [#23591](https://github.com/NVIDIA/TensorRT-LLM/pull/23591) | merged | [TRTLLM-18601][fix] Fix GB300 post-merge MPI root launch and _precision import in DeepSeek-V4.1 tests | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` |
| 2026-12-10 | [#23481](https://github.com/NVIDIA/TensorRT-LLM/pull/23481) | merged | [TRTLLM-18336][test] Add GLM-5.3-Flash multinode stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` |
| 2026-12-10 | [#22371](https://github.com/NVIDIA/TensorRT-LLM/pull/22371) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: DSpark draft with a vocabulary-split head, stage-0 token table, Markov chain and draft MoE | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py` |
| 2026-12-10 | [#23299](https://github.com/NVIDIA/TensorRT-LLM/pull/23299) | merged | [None][perf] Blackwell MoE: integrate SM103 Low-M tcgen05 FC1/FC2 kernels and M-way parallel Split-K route-quant | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` |
| 2026-12-11 | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) | merged | [TRTLLM-18168][feat] DeepSeek-V4.1 modeling_v2: multimodal, bounded replay on generation, and default target | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` |
| 2026-12-11 | [#23635](https://github.com/NVIDIA/TensorRT-LLM/pull/23635) | merged | [TRTLLM-18344][test] Add Muse Spark Open two-node stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` |
| 2026-12-12 | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) | merged | [None][feat] add modeling v2 support for dsv4.1 sm120 | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` |
| 2026-12-14 | [#23779](https://github.com/NVIDIA/TensorRT-LLM/pull/23779) | merged | [None][perf] DeepSeek-V4.1: use denser window-parameterized DecoderPassGraph buckets to reduce padding waste | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` |
| 2026-12-14 | [#22659](https://github.com/NVIDIA/TensorRT-LLM/pull/22659) | merged | [None][feat] DeepSeek-V4.1: CSA2 PrimTS sparse MLA provider, default on SM100/SM103/SM107 | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py` |
| 2026-12-14 | [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) | merged | [None][test] Enable Pyrefly missing-attribute checks in tests | `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-12-15 | [#23441](https://github.com/NVIDIA/TensorRT-LLM/pull/23441) | merged | [https://nvbugs/7174910][fix] Bound test subprocesses and restore CPU checks | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` |
| 2026-12-15 | [#23613](https://github.com/NVIDIA/TensorRT-LLM/pull/23613) | merged | [None][test] Add disaggregated stress coverage for recently added models | `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxdp4_gendp4_deepseek_v41_flash_nvfp4_dspark.yaml` |
| 2026-12-16 | [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000) | merged | [https://nvbugs/7244940][fix] [https://nvbugs/7244933] Check cross-host peer memory before DeepSeek-V4.1 startup | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py` |
| 2026-12-16 | [#23719](https://github.com/NVIDIA/TensorRT-LLM/pull/23719) | merged | [None][fix] Resolve production Pyrefly name and call diagnostics | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-16 | [#24026](https://github.com/NVIDIA/TensorRT-LLM/pull/24026) | merged | [None][perf] CSA2 SM103 CTX: add PrefixGather V5 256b, Dec20L O-B and RMSNorm/mHC MXFP8 fusions | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-12-16 | [#23951](https://github.com/NVIDIA/TensorRT-LLM/pull/23951) | merged | [None][perf] Blackwell mHC: add Exact-TF32 MhcCoefficientTcV2Kernel and MhcCoefV2TunableRunner | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_lagged_coefficients.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-12-16 | [#23812](https://github.com/NVIDIA/TensorRT-LLM/pull/23812) | merged | [None][perf] CSA2 SM103: add pure-FP32 BlockSelect L02/Slim-SMEM kernels and StageCD late-PDL | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_split_row.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_split_row.py` |
| 2026-12-17 | [#23510](https://github.com/NVIDIA/TensorRT-LLM/pull/23510) | merged | [None][feat] DeepSeek-V4/V4.1 RL support: deterministic mhc_pre_mapping and allow_partial_loading | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-12-17 | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) | merged | [None][feat] DeepSeek-V4.1: add opt-in CEP2 modeling_v2 context target | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_modeling_v2_cep2_attention_cp.py` |
| 2026-12-17 | [#23304](https://github.com/NVIDIA/TensorRT-LLM/pull/23304) | merged | [None][perf] Engram & EP2 P2P: add SM103 256-bit Grace C2C UVA gather, 1-ahead prefetch and zero-copy NVLink-5 P2P | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-12-17 | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) | merged | [None][perf] modeling_v2 deepseek_v41 sm_120: MoE decode ops at 1..128 rows | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py` |
| 2026-12-18 | [#23916](https://github.com/NVIDIA/TensorRT-LLM/pull/23916) | merged | [None][test] Refactor MegaMoE and Adaptive EPLB unit tests by functionality | `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py`, `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` |
| 2026-12-18 | [#23829](https://github.com/NVIDIA/TensorRT-LLM/pull/23829) | merged | [None][perf] PyExecutor & CSA2 GEN: add C++20 nanobind host decode metadata and scheduler accelerator | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py`, `tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py`, `cpp/tensorrt_llm/nanobind/genHost/genHost.cpp` |
| 2026-12-18 | [#24019](https://github.com/NVIDIA/TensorRT-LLM/pull/24019) | merged | [None][perf] Blackwell MoE: add SM103 Swap-AB FP8 fast_shared_fc2_ab kernel and SharedFc2FastCtasRunner | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-18 | [#24020](https://github.com/NVIDIA/TensorRT-LLM/pull/24020) | merged | [None][perf] Blackwell SM103: accelerate strict BF16 LMHead argmax with persistent tcgen05 and reuse exact Gumbel sampling | `tensorrt_llm/_torch/speculative/dspark_v41.py` |
| 2026-12-18 | [#23926](https://github.com/NVIDIA/TensorRT-LLM/pull/23926) | merged | [None][perf] Blackwell MXFP8: add Stream-K, O-B/mHC fusion and two-wave B-reuse | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-12-18 | [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) | merged | [None][fix] DeepSeek-V4.1: isolate Sinkhorn graph capture and bound indexer work | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_decode.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-18 | [#24298](https://github.com/NVIDIA/TensorRT-LLM/pull/24298) | merged | [https://nvbugs/7265040][fix] Remove personal fork branch reference from DeepSeek V4.1 routed_decode.py header | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` |
| 2026-12-18 | [#24021](https://github.com/NVIDIA/TensorRT-LLM/pull/24021) | merged | [TRTLLM-18345][test] Stress Mistral Large 4 across two GB300 nodes | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` |
| 2026-12-18 | [#23954](https://github.com/NVIDIA/TensorRT-LLM/pull/23954) | merged | [None][perf] MegaMoE: add lossless SM103 Mid/High scheduling, One-Round Router packed-sort/PDL and SM103 combine_dedup | `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/test_modeling_v2_megamoe_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_workspace.py` |
| 2026-12-19 | [#20781](https://github.com/NVIDIA/TensorRT-LLM/pull/20781) | merged | [TRTLLM-16725][feat] Add Model Streamer checkpoint loading | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/engram/engram_table/test_modeling_v2_engram_table.py`, `tensorrt_llm/_torch/models/checkpoints/model_streamer/model_loading.py`, `tensorrt_llm/_torch/models/checkpoints/model_streamer/__init__.py` |
| 2026-12-19 | [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934) | merged | [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage | `tensorrt_llm/serve/tool_parser/deepseekv41_parser.py`, `tensorrt_llm/llmapi/reasoning/deepseek_v41.py`, `tensorrt_llm/serve/parsers/tool/deepseekv41_parser.py` |
| 2026-12-19 | [#24130](https://github.com/NVIDIA/TensorRT-LLM/pull/24130) | merged | [TRTLLM-18820][feat] Accept prompt_embeds on DeepSeek-V4 and Qwen4-Exp | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-19 | [#24155](https://github.com/NVIDIA/TensorRT-LLM/pull/24155) | merged | [None][test] Refactor model-specific MoE unit tests by functionality | `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_parallel_moe.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py` |
| 2026-12-21 | [#24212](https://github.com/NVIDIA/TensorRT-LLM/pull/24212) | merged | [None][test] Run the DeepSeek-V4.1 1017 export in L0 and warm the checkpoint each case loads | `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__cep2/test_accuracy.py` |
| 2026-12-21 | [#23351](https://github.com/NVIDIA/TensorRT-LLM/pull/23351) | merged | [None][feat] Add runtime forward hot reload for PyTorch executor | `tensorrt_llm/_torch/speculative/dspark_v41.py` |
| 2026-12-21 | [#23818](https://github.com/NVIDIA/TensorRT-LLM/pull/23818) | merged | [None][perf] Extend SM103 CuTe CTA scoring, fix the FusedRouterV4 2-CTA deadlock and stage mHC folds with TMA | `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `cpp/tensorrt_llm/kernels/mhcKernels/sm103MhcKernels.cu` |
| 2026-12-21 | [#24069](https://github.com/NVIDIA/TensorRT-LLM/pull/24069) | merged | [None][perf] Add lossless MXFP8 decode kernels for CSA2 sliding-window and global attention on SM103 | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_sparse_decode.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_gen_fmha.py` |
| 2026-12-21 | [#24136](https://github.com/NVIDIA/TensorRT-LLM/pull/24136) | merged | [None][fix] Release DFlash arenas, DeepSeek-V4.1 pass graphs, H2D/staging caches, and Peft handles on teardown | `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` |
| 2026-12-21 | [#24144](https://github.com/NVIDIA/TensorRT-LLM/pull/24144) | merged | [None][perf] Add exact-dtype SM103 W4A8 kernels for DSpark draft MoE | `tests/unittest/_torch/moe/models/deepseek_v41/test_dspark_draft_moe_tables.py`, `tensorrt_llm/_torch/models/modeling_dspark_v41.py` |
| 2026-12-22 | [#23498](https://github.com/NVIDIA/TensorRT-LLM/pull/23498) | merged | [None][perf] KV cache v2: add C++ host fast paths, SWA deferred sync and MPOL_PREFERRED host tier | `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py` |
| 2026-12-22 | [#24066](https://github.com/NVIDIA/TensorRT-LLM/pull/24066) | merged | [None][feat] MegaMoE: wire MoeConfig.use_low_precision_moe_combine to 16e2m1xbf16 and keep speculative draft in BF16 | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_megamoe_config.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py` |
| 2026-12-22 | [#23932](https://github.com/NVIDIA/TensorRT-LLM/pull/23932) | merged | [None][perf] DSpark SM103: add Draft MoE fusion, M568 prologue and K=8 multistep graph | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/step_hooks.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` |
| 2026-12-22 | [#23337](https://github.com/NVIDIA/TensorRT-LLM/pull/23337) | merged | [https://nvbugs/7191571][fix] Initialize TRTLLM-Gen MoE route-map padding slots to -1 | `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/csrc/glmMoeFusedRouter.cu`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/csrc/fp8BlockScaleMoeFront.cu` |
| 2026-12-22 | [#24277](https://github.com/NVIDIA/TensorRT-LLM/pull/24277) | merged | [None][perf] Engram SM103: add O(1) ring token history and relaxed-spin posted-flag MNNVL exchange | `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/kernels/blackwell/engram/decode_hash.py` |
| 2026-12-22 | [#24286](https://github.com/NVIDIA/TensorRT-LLM/pull/24286) | merged | [None][perf] Engram SM103: add 1D-TMA FP4Fold, LL kernel, l0_post_attn W_KV gate and side_hash fence | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-22 | [#22579](https://github.com/NVIDIA/TensorRT-LLM/pull/22579) | merged | [None][perf] Faster checkpoint loading: node-aware read-ahead and faster weight copies | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/weights.py` |
| 2026-12-23 | [#24431](https://github.com/NVIDIA/TensorRT-LLM/pull/24431) | merged | [None][fix] Resolve Pyrefly diagnostics in production Python code | `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py` |
| 2026-12-23 | [#24533](https://github.com/NVIDIA/TensorRT-LLM/pull/24533) | merged | [TRTLLM-18423][refactor] Share the EPLB engine across Modeling V1 and V2 | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_placement.py` |
| 2026-12-23 | [#24278](https://github.com/NVIDIA/TensorRT-LLM/pull/24278) | merged | [None][feat] Engram: support opt-in GEN-to-CTX read-only Host Engram MNNVL Fabric sharing | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py` |
| 2026-12-24 | [#23754](https://github.com/NVIDIA/TensorRT-LLM/pull/23754) | merged | [None][fix] Reuse MpiPoolSession worker options via create_mpi_pool_executor | `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |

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

### PR #22291 - [None][feat] Refuse modeling_v2 step targets for engine features they do not declare

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22291
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py`；关联提交 `ec2bca8d523b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+1427/-130，可读 patch 2549 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +24/-14 (38 lines); hunks: -155,6 +155,7; -433,6 +434,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, mtp_forward，涉及 `_PrefillStep, _prefill_cuda_graph_supported, PrefillTarget`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py` modified +24/-13 (37 lines); hunks: -104,6 +104,7; -256,6 +257,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, _on_decode_stream，涉及 `_PrefillStep, _prefill_cuda_graph_supported, PrefillTarget`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +14/-4 (18 lines); hunks: -77,6 +77,7; -1674,6 +1675,15 @@ def _context_spans(step: "_Step", attn_metadata) -> list:; symbols: _context_spans, _static_eplb, PrefillTarget, forward，涉及 `_context_spans, _static_eplb, PrefillTarget`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +17/-0 (17 lines); hunks: -64,6 +64,7; -150,6 +151,7; symbols: _Step, _breakable_prefill_cuda_graph, PrefillTarget, forward，涉及 `_Step, _breakable_prefill_cuda_graph, PrefillTarget`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +24/-14 (38 lines); hunks: -155,6 +155,7; -433,6 +434,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, mtp_forward
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py` modified +24/-13 (37 lines); hunks: -104,6 +104,7; -256,6 +257,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, _on_decode_stream
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +14/-4 (18 lines); hunks: -77,6 +77,7; -1674,6 +1675,15 @@ def _context_spans(step: "_Step", attn_metadata) -> list:; symbols: _context_spans, _static_eplb, PrefillTarget, forward
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +17/-0 (17 lines); hunks: -64,6 +64,7; -150,6 +151,7; symbols: _Step, _breakable_prefill_cuda_graph, PrefillTarget, forward
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py` modified +16/-0 (16 lines); hunks: -12,14 +12,22; -46,6 +54,12 @@ def forward(; symbols: _breakable_prefill_cuda_graph, PrefillTarget, forward, _decode_left_uncompiled
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py
@@ -155,6 +155,7 @@
+from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
@@ -433,6 +434,7 @@
+from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
@@ -3826,6 +3828,18 @@ class _PrefillStep(NamedTuple):
+def _prefill_cuda_graph_supported(feature: PrefillCudaGraph) -> bool:
+    """The breakable prefill graph under attention TP.
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py
@@ -104,6 +104,7 @@
+from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
@@ -256,6 +257,7 @@
+from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
@@ -4163,6 +4165,18 @@ class _PrefillStep(NamedTuple):
+def _prefill_cuda_graph_supported(feature: PrefillCudaGraph) -> bool:
+    """The breakable prefill graph under attention TP.
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py
@@ -77,6 +77,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +24/-14; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py` modified +24/-13; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +14/-4; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +17/-0; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py` modified +16/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` modified +16/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23187 - [None][perf] mHC: fuse lossless MoeSharedAdd and BF16 MoeCombinePlane into post-collapse norm

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23187
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `b85fe6dd3bfc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1864/-73，可读 patch 2439 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +31/-0 (31 lines); hunks: -69,6 +69,8; -1156,6 +1158,10 @@ def __init__(self, *args, **kwargs):; symbols: __init__, forward, post_load_weights，涉及 `__init__, forward, post_load_weights`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +31/-0 (31 lines); hunks: -69,6 +69,8; -1156,6 +1158,10 @@ def __init__(self, *args, **kwargs):; symbols: __init__, forward, post_load_weights
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -69,6 +69,8 @@
+    MoeCombinePlane,
+    MoeSharedAdd,
@@ -1156,6 +1158,10 @@ def __init__(self, *args, **kwargs):
+        # Whether the immediate consumer of this layer's deferred MoE output can fold a
+        # lossless MoeCombinePlane / MoeSharedAdd directly into its split boundary.
+        self._v41_next_consumes_folded_moe = False
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +31/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23592 - [https://nvbugs/7125228][fix] Prewarm CSA2 query_gemm_rope and FP8 fixup kernels during decoder warmup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23592
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py`；关联提交 `3ed35a44490c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+424/-40，可读 patch 587 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py` modified +66/-0 (66 lines); hunks: -486,3 +486,69 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_non_shared_compile, spy_cute_compile, run_decode_prewarm，涉及 `inputs, test_query_gemm_rope_prewarm_avoids_non_shared_compile, spy_cute_compile`；`tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py` modified +61/-0 (61 lines); hunks: -462,3 +462,64 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_mixed_compile, spy_cute_compile, run_decode_prewarm，涉及 `inputs, test_query_gemm_rope_prewarm_avoids_mixed_compile, spy_cute_compile`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +11/-0 (11 lines); hunks: -67,6 +67,7; -703,6 +704,16 @@ def _prep_projections(self, dev):; symbols: _prep_projections, prewarm_decode_kernels, _index_desc，涉及 `_prep_projections, prewarm_decode_kernels, _index_desc`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +11/-0 (11 lines); hunks: -50,6 +50,7; -466,6 +467,16 @@ def prep_projections(self, dev):; symbols: prep_projections, prewarm_decode_kernels, _index_desc，涉及 `prep_projections, prewarm_decode_kernels, _index_desc`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py` modified +66/-0 (66 lines); hunks: -486,3 +486,69 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_non_shared_compile, spy_cute_compile, run_decode_prewarm
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py` modified +61/-0 (61 lines); hunks: -462,3 +462,64 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_mixed_compile, spy_cute_compile, run_decode_prewarm
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +11/-0 (11 lines); hunks: -67,6 +67,7; -703,6 +704,16 @@ def _prep_projections(self, dev):; symbols: _prep_projections, prewarm_decode_kernels, _index_desc
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +11/-0 (11 lines); hunks: -50,6 +50,7; -466,6 +467,16 @@ def prep_projections(self, dev):; symbols: prep_projections, prewarm_decode_kernels, _index_desc
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py` modified +9/-0 (9 lines); hunks: -111,6 +111,15 @@ def is_valid(self, x, norm, weight, weight_sw, alpha, pos,...; symbols: is_valid, csa2_query_gemm_rope_prewarm, Csa2QueryGemmFp8
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py
@@ -486,3 +486,69 @@ def inputs(seed):
+def test_query_gemm_rope_prewarm_avoids_non_shared_compile(
+    monkeypatch: pytest.MonkeyPatch,
+) -> None:
+    """DecoderWarmup's decode-kernel prewarm compiles dep2's BF16 query_gemm_rope variant so a
+    1024-row context step whose history naturally exceeds the shared-bank limit hits the cache."""
+    from typing import Any
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py
@@ -462,3 +462,64 @@ def inputs(seed):
+def test_query_gemm_rope_prewarm_avoids_mixed_compile(monkeypatch: pytest.MonkeyPatch) -> None:
+    """DecoderWarmup's decode-kernel prewarm compiles dep's BF16 query_gemm_rope variant so a
+    legal 1025-row mixed step (1024 context + 1 generation, shared=False) hits the cache."""
+    from typing import Any
+    import cutlass.cute as cute
+    from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, decoder_warmup
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py
@@ -67,6 +67,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py` modified +66/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py` modified +61/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +11/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +11/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py` modified +9/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23296 - [None][perf] SM103 mHC/Norm: integrate deduplicated 256-bit Q-Norm 80T, TopkReduce, mHC Coef and Cluster PostCollapseNorm

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23296
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `192bfdcfc3c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+5162/-40，可读 patch 5625 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +20/-0 (20 lines); hunks: -1212,6 +1212,16 @@ def apply(states: torch.Tensor) -> None:; -1410,6 +1420,7 @@ def forward(; symbols: apply, _can_skip_attn_bf16, _mhc_split, forward，涉及 `apply, _can_skip_attn_bf16, _mhc_split`；`tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +61/-0 (61 lines); hunks: -3705,3 +3705,64 @@ def test_hf_draft_loader_without_target_body_keeps_existi...; symbols: test_hf_draft_loader_without_target_body_keeps_existing_weight_path, test_decoder_skip_bf16_gated_to_decode_only_swa_reuse, fake_split, fake_fused，涉及 `test_hf_draft_loader_without_target_body_keeps_existing_weight_path, test_decoder_skip_bf16_gated_to_decode_only_swa_reuse, fake_split`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +20/-0 (20 lines); hunks: -1212,6 +1212,16 @@ def apply(states: torch.Tensor) -> None:; -1410,6 +1420,7 @@ def forward(; symbols: apply, _can_skip_attn_bf16, _mhc_split, forward
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +61/-0 (61 lines); hunks: -3705,3 +3705,64 @@ def test_hf_draft_loader_without_target_body_keeps_existi...; symbols: test_hf_draft_loader_without_target_body_keeps_existing_weight_path, test_decoder_skip_bf16_gated_to_decode_only_swa_reuse, fake_split, fake_fused
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1212,6 +1212,16 @@ def apply(states: torch.Tensor) -> None:
+    def _can_skip_attn_bf16(self, attn_metadata, kwargs: dict) -> bool:
+        """Whether SWA/REUSE attention consumes only ``hidden_states_mxfp8`` (safe to omit BF16)."""
+        return (
+            getattr(attn_metadata, "num_ctx_tokens", None) == 0
+            and kwargs.get("row_split") is None
+            and kwargs.get("live_rows") is None
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -3705,3 +3705,64 @@ def test_hf_draft_loader_without_target_body_keeps_existing_weight_path(monkeypa
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    "path,mode_name,num_ctx_tokens,extra_kw,breakable_cg,expected_skip",
+    [
+        ("split", "SWA", 0, {}, False, True),
+        ("deferred", "REUSE", 0, {}, False, True),
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +20/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +61/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23124 - [None][perf] Shorten decode CUDA graph capture at startup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23124
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py`；关联提交 `ef6f0449afa5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 86 个文件，+2174/-195，可读 patch 3601 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py` modified +22/-0 (22 lines); hunks: -21,6 +21,8; -184,6 +186,26 @@ def test_mega_boundary_cells(cell, certifying): # noqa: F811; symbols: mixes, test_mega_boundary_cells, test_mega_boundary_capture_after_eager_launches_before_any_graph, _post_collapse_args，涉及 `mixes, test_mega_boundary_cells, test_mega_boundary_capture_after_eager_launches_before_any_graph`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5 (15 lines); hunks: -75,10 +75,11 @@ class HcMegaBoundary(OpWrapper):; -150,8 +151,12 @@ def launch():; symbols: HcMegaBoundary, launch，涉及 `HcMegaBoundary, launch`；`tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2039,6 +2039,7 @@ def _compute_engram_hashes(; symbols: _compute_engram_hashes，涉及 `_compute_engram_hashes`；`tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +3/-1 (4 lines); hunks: -35,6 +35,7 @@ hardware:; -64,6 +65,7 @@ server_configs:。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py` modified +22/-0 (22 lines); hunks: -21,6 +21,8; -184,6 +186,26 @@ def test_mega_boundary_cells(cell, certifying): # noqa: F811; symbols: mixes, test_mega_boundary_cells, test_mega_boundary_capture_after_eager_launches_before_any_graph, _post_collapse_args
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5 (15 lines); hunks: -75,10 +75,11 @@ class HcMegaBoundary(OpWrapper):; -150,8 +151,12 @@ def launch():; symbols: HcMegaBoundary, launch
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2039,6 +2039,7 @@ def _compute_engram_hashes(; symbols: _compute_engram_hashes
  - `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +3/-1 (4 lines); hunks: -35,6 +35,7 @@ hardware:; -64,6 +65,7 @@ server_configs:
  - `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` modified +2/-2 (4 lines); hunks: -19,7 +19,7 @@ hardware:; -59,7 +59,7 @@ server_configs:
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py
@@ -21,6 +21,8 @@
+import importlib
@@ -184,6 +186,26 @@ def test_mega_boundary_cells(cell, certifying):  # noqa: F811
+@_SM103
+def test_mega_boundary_capture_after_eager_launches_before_any_graph(monkeypatch):
+    """A capture whose eager launches all ran before any CUDA graph existed takes the kernel: the first eager launch
+    also runs on `torch.cuda.graph`'s default capture stream, creating that stream."""
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py
@@ -75,10 +75,11 @@ class HcMegaBoundary(OpWrapper):
-    stream the kernel has not run on eagerly, and an eager launch also runs once on `torch.cuda.graph`'s default
-    capture stream (as stock does), so later captures there can take it. With `mxfp8` the same launch also writes `h`
-    in MXFP8 as `mxfp8_quantize(h, True)` gives it (E4M3 values, swizzled UE8M0 scales; the padding rows of the last
-    128-row scale tile are zeroed, as stock's fused lagged boundary leaves them), the q_a | kv GEMM's input.
+    stream the kernel has not run on eagerly, and the first eager launch also runs once on `torch.cuda.graph`'s
+    default capture stream, creating that stream when no graph has yet (as stock does), so captures there can take
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -2039,6 +2039,7 @@ def _compute_engram_hashes(
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py` modified +22/-0; `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +3/-1; `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` modified +2/-2
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py`, `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23591 - [TRTLLM-18601][fix] Fix GB300 post-merge MPI root launch and _precision import in DeepSeek-V4.1 tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23591
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`；关联提交 `84c1da9754ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+34/-8，可读 patch 81 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0 (26 lines); hunks: -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):; symbols: test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers，涉及 `test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers`；`tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2 (7 lines); hunks: -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:; symbols: check_trtllm_composition，涉及 `check_trtllm_composition`；`tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0 (1 lines); hunks: -245,6 +245,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks，涉及 `_spawn_ranks`；`tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks，涉及 `_spawn_ranks`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0 (26 lines); hunks: -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):; symbols: test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2 (7 lines); hunks: -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:; symbols: check_trtllm_composition
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0 (1 lines); hunks: -245,6 +245,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py
@@ -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):
+@pytest.mark.parametrize(
+    "launcher",
+    [
+        "flash_nvfp4__sm_103__dep/ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py",
+        "ops/moe/_moe_a2a_op_matrix.py",
+        "ops/moe/_moe_a2a_vs_stock.py",
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py
@@ -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:
-    # the MoE tests' helpers (`tests/unittest/_torch/modeling_v2/moe`)
-    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "moe"))
+    # the modeling_v2 test root (`_precision`, `_validating`) and MoE helpers (`_fp4_moe_test_utils`)
+    mv2_tests = Path(__file__).resolve().parents[4]
+    for helper_dir in (mv2_tests, mv2_tests / "moe"):
+        if str(helper_dir) not in sys.path:
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py
@@ -245,6 +245,7 @@ def _spawn_ranks() -> None:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23481 - [TRTLLM-18336][test] Add GLM-5.3-Flash multinode stress coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23481
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`；关联提交 `fd0b410c7a6a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+523/-268，可读 patch 1009 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +10/-5 (15 lines); hunks: -4,22 +4,22; -29,6 +29,7 @@ worker_config:。
- 代码 diff 细节:
  - `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +10/-5 (15 lines); hunks: -4,22 +4,22; -29,6 +29,7 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml
@@ -4,22 +4,22 @@
-# cleanup. The pytest safety limit leaves 30 minutes before the 4-hour job limit.
+# cleanup. CI controls the outer allocation timeout.
-  pytest: 12600
-  accuracy: 7200
+  accuracy: 1200
-# Overrides of deepseek_v41_serving.model_kwargs(attention_dp=True).
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +10/-5
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22371 - [TRTLLM-16622][perf] DeepSeek-V4.1: DSpark draft with a vocabulary-split head, stage-0 token table, Markov chain and draft MoE

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22371
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；关联提交 `6f690de0e3bc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+4638/-394，可读 patch 7084 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +32/-1 (33 lines); hunks: -38,8 +38,10; -292,11 +294,40 @@ def remap_dspark_v41_draft_keys(; symbols: remap_dspark_v41_draft_keys, _enable_dspark_draft_moe, DSv41DSparkBlock, __init__，涉及 `remap_dspark_v41_draft_keys, _enable_dspark_draft_moe, DSv41DSparkBlock`；`tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +296/-1 (297 lines); hunks: -35,6 +35,7; -52,6 +53,238 @@ def test_embedded_dspark_metadata_requires_resolved_capture_...; symbols: test_embedded_dspark_metadata_requires_resolved_capture_layers, test_split_head_requires_agreed_group_counts_within_capacity, test_stage0_table_allocation_requires_eligible_capture, test_v41_draft_stage_opts_into_mx_cute_fc2，涉及 `test_embedded_dspark_metadata_requires_resolved_capture_layers, test_split_head_requires_agreed_group_counts_within_capacity, test_stage0_table_allocation_requires_eligible_capture`；`tensorrt_llm/_torch/speculative/dspark_v41.py` modified +6/-2 (8 lines); hunks: -173,18 +173,20 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:; -641,6 +643,7 @@ def _draft_gen_block_batched(; symbols: _prewarm_draft_pages, _page_indices, _draft_gen_block_batched, write_backfill，涉及 `_prewarm_draft_pages, _page_indices, _draft_gen_block_batched`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +32/-1 (33 lines); hunks: -38,8 +38,10; -292,11 +294,40 @@ def remap_dspark_v41_draft_keys(; symbols: remap_dspark_v41_draft_keys, _enable_dspark_draft_moe, DSv41DSparkBlock, __init__
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +296/-1 (297 lines); hunks: -35,6 +35,7; -52,6 +53,238 @@ def test_embedded_dspark_metadata_requires_resolved_capture_...; symbols: test_embedded_dspark_metadata_requires_resolved_capture_layers, test_split_head_requires_agreed_group_counts_within_capacity, test_stage0_table_allocation_requires_eligible_capture, test_v41_draft_stage_opts_into_mx_cute_fc2
  - `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +6/-2 (8 lines); hunks: -173,18 +173,20 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:; -641,6 +643,7 @@ def _draft_gen_block_batched(; symbols: _prewarm_draft_pages, _page_indices, _draft_gen_block_batched, write_backfill
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -38,8 +38,10 @@
+from ..moe.fused_moe.trtllm_gen.trtllm_w4a8_mxfp4_mxfp8 import TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl
+    _MOE_CUTE_FC2_ROWS,
@@ -292,11 +294,40 @@ def remap_dspark_v41_draft_keys(
+def _enable_dspark_draft_moe(experts: nn.Module) -> None:
+    backend = getattr(experts, "backend", experts)
+    if isinstance(backend, TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl):
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -35,6 +35,7 @@
+from tensorrt_llm._torch.speculative.group_sharded_draft_head import GroupShardedDraftHead
@@ -52,6 +53,238 @@ def test_embedded_dspark_metadata_requires_resolved_capture_layers(layer_ids):
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    "rows, counts, supported",
+    [
diff -- tensorrt_llm/_torch/speculative/dspark_v41.py
@@ -173,18 +173,20 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +32/-1; `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +6/-2
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +296/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23299 - [None][perf] Blackwell MoE: integrate SM103 Low-M tcgen05 FC1/FC2 kernels and M-way parallel Split-K route-quant

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23299
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`；关联提交 `9622db89d1be`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+5460/-82，可读 patch 6055 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0 (6 lines); hunks: -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:; -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _AttentionDPEngramEmbeddings, __init__，涉及 `_AttentionDPEngramEmbeddings, __init__`；`tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2 (11 lines); hunks: -402,16 +402,23 @@ def _run_shared_moe(; symbols: _run_shared_moe, run_piece，涉及 `_run_shared_moe, run_piece`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0 (6 lines); hunks: -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:; -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _AttentionDPEngramEmbeddings, __init__
  - `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2 (11 lines); hunks: -402,16 +402,23 @@ def _run_shared_moe(; symbols: _run_shared_moe, run_piece
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:
+# On SM103, native low-M tcgen05 FC1/FC2 kernels serve un-finalized attention-TP MoE calls up to this many rows
+# (MoEDecodeOptions.sm103_lowm_moe_rows).
+_MOE_SM103_LOWM_ROWS = 48
@@ -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs)
+            sm103_lowm_moe_rows=_MOE_SM103_LOWM_ROWS,
+            sm103_lowm_route_quant=True,
diff -- tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py
@@ -402,16 +402,23 @@ def _run_shared_moe(
-                def run_piece(*args):
+                piece_kwargs = []
+                def run_piece(*args, **kwargs):
-                    return full_tp_shared_expert_forward(*args)
+                    piece_kwargs.append(kwargs)
+                    return full_tp_shared_expert_forward(*args, **kwargs)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0
  - tests: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23500 - [TRTLLM-18168][feat] DeepSeek-V4.1 modeling_v2: multimodal, bounded replay on generation, and default target

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23500
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/a2a_experts.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` 等 112 个文件；关联提交 `ddf97848ee65`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 121 个文件，+11928/-417，可读 patch 14107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0 (1886 lines); hunks: -0,0 +1,1886; symbols: _Engram, __init__, load, _lookup，涉及 `_Engram, __init__, load`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0 (1668 lines); hunks: -0,0 +1,1668; symbols: _Engram, __init__, load, _lookup，涉及 `_Engram, __init__, load`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0 (1326 lines); hunks: -0,0 +1,1326; symbols: _note, _sparse_workspace, StepCtx, _unpublished_history，涉及 `_note, _sparse_workspace, StepCtx`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0 (1109 lines); hunks: -0,0 +1,1109; symbols: _note, StepCtx, _unpublished_history, _swa_plan，涉及 `_note, StepCtx, _unpublished_history`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0 (1886 lines); hunks: -0,0 +1,1886; symbols: _Engram, __init__, load, _lookup
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0 (1668 lines); hunks: -0,0 +1,1668; symbols: _Engram, __init__, load, _lookup
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0 (1326 lines); hunks: -0,0 +1,1326; symbols: _note, _sparse_workspace, StepCtx, _unpublished_history
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0 (1109 lines); hunks: -0,0 +1,1109; symbols: _note, StepCtx, _unpublished_history, _swa_plan
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` added +404/-0 (404 lines); hunks: -0,0 +1,404; symbols: MegaMoeConfig, local_slots, resolve_megamoe_config, layer_assignments
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py
@@ -0,0 +1,1886 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / default (attention-TP path).
+DeepSeek-V4.1-Flash, modelopt MIXED_PRECISION export: 40 layers, hidden 5120,
+64 query heads of dim 512 (one shared KV head), q-LoRA 1280, 384 routed experts
+at top-6 plus one shared expert (intermediate 2304). Routed experts are NVFP4
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py
@@ -0,0 +1,1668 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / dep (the generation role at 8 or 32 ranks).
+DeepSeek-V4.1-Flash, modelopt MIXED_PRECISION export: 40 layers, hidden 5120,
+64 query heads of dim 512 (one shared KV head), q-LoRA 1280, 384 routed experts
+at top-6 plus one shared expert (intermediate 2304). Routed experts are NVFP4
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py
@@ -0,0 +1,1326 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` added +404/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +270/-31
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_remote_tail.py` added +356/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_remote_tail.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23635 - [TRTLLM-18344][test] Add Muse Spark Open two-node stress coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23635
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`；关联提交 `24bc9de94656`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+149/-16，可读 patch 258 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +2/-1 (3 lines); hunks: -79,6 +79,7 @@ stress:。
- 代码 diff 细节:
  - `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +2/-1 (3 lines); hunks: -79,6 +79,7 @@ stress:
- 关键代码摘录:

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml
@@ -79,6 +79,7 @@ stress:
-  quant_algo: MIXED_PRECISION
+  ref_accuracy: 91.96
+  threshold: 90.05
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23629 - [None][feat] add modeling v2 support for dsv4.1 sm120

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23629
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/moe_weights.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/__init__.py` 等 50 个文件；关联提交 `5d0bb30d8dc9`
- 自动提取（不是人工审计）: GitHub files API，54 个文件，+5500/-163，可读补丁 6238 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py` added +1445/-0 (1445 lines); hunks: -0,0 +1,1445; symbols: _Engram, __init__, load, _lookup
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py` added +903/-0 (903 lines); hunks: -0,0 +1,903; symbols: _note, StepCtx, _unpublished_history, _replay_compression_batch
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` added +494/-0 (494 lines); hunks: -0,0 +1,494; symbols: csa2_indexer_decode_plan, _run_group, _dequant_queries, _request_keys
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_fa2_attention.py` added +483/-0 (483 lines); hunks: -0,0 +1,483; symbols: Csa2Fa2Plan, csa2_fa2_workspace, csa2_fa2_plan, _pack_mask
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/cutlass_w4a8_mxfp4_moe.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: dequant_mxfp4_prepared, dequant_mxfp8_swizzled, CutlassW4a8Mxfp4Moe, __call__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/gemm/mxfp8_linear.py` added +184/-0 (184 lines); hunks: -0,0 +1,184; symbols: mxfp8_weight_scales, unswizzle_sf, Mxfp8Linear, __call__
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/test_modeling_v2_cutlass_w4a8_mxfp4_moe.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _swizzled, _weights, _call_args, test_cutlass_w4a8_mxfp4_moe_cells
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/test_modeling_v2_csa2_fa2_attention.py` added +124/-0 (124 lines); hunks: -0,0 +1,124; symbols: _step, _run, test_decode_certified_cells, test_context_certified_cells

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py
@@ -0,0 +1,1445 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash (the native release) / sm_120 / tp4, MoE tp2 x ep2.
+DeepSeek-V4.1-Flash as DeepSeek released it: 40 layers, hidden 5120, 64 query heads of dim 512 (one shared KV head),
+q-LoRA 1280, 384 routed experts at top-6 plus one shared expert (intermediate 2304). The routed experts are MXFP4
+(packed E2M1, one UE8M0 scale per 32); attention, the shared expert and the engram projections are block-32 FP8 with
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py
@@ -0,0 +1,903 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CSA2 attention of deepseek-v4.1-flash, assembled from catalog entries.
+Semantics are the checkpoint reference's `Attention` / `Compressor` / `Indexer` (HF `model.py`); the state
+lives in the engine's `CSA2CacheManager` pools (the allocator), in the row formats of `csa2_pack_rows`:
+* SWA pool, per layer: the last 128 rotated, fp8-quantized `kv` rows;
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py
@@ -0,0 +1,494 @@
```

### PR #23779 - [None][perf] DeepSeek-V4.1: use denser window-parameterized DecoderPassGraph buckets to reduce padding waste

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23779
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py`；关联提交 `ea9898d8ef49`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+79/-28，可读补丁 180 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py` modified +50/-10 (60 lines); hunks: -3,20 +3,43; -36,12 +59,29 @@ def test_encoder_select(counts, want):; symbols: test_decoder_pass_buckets, test_decoder_buckets_match_stock, test_decoder_pass_buckets_rejects_nonpositive_window, test_encoder_select
- `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +20/-0 (20 lines); hunks: -62,6 +62,7; -536,6 +537,25 @@ def bounded_replay_tokens(required_window: int) -> int:; symbols: bounded_replay_tokens, decoder_pass_buckets, encoder_replay_enabled
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` modified +1/-9 (10 lines); hunks: -32,6 +32,7; -57,15 +58,6 @@ def forks_in_capture() -> bool:; symbols: forks_in_capture, decoder_pass_buckets, PassLive
- `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +1/-9 (10 lines); hunks: -31,6 +31,7; -90,15 +91,6 @@ def live_counts(self) -> Iterator[None]:; symbols: live_counts, decoder_pass_buckets, PassGraphPool

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py
@@ -3,20 +3,43 @@
+from bisect import bisect_left
+from types import SimpleNamespace
+from typing import TYPE_CHECKING, cast
+from unittest.mock import Mock
+from tensorrt_llm._torch.configs.deepseek_v41 import decoder_pass_buckets
+if TYPE_CHECKING:
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -62,6 +62,7 @@
+    "decoder_pass_buckets",
@@ -536,6 +537,25 @@ def bounded_replay_tokens(required_window: int) -> int:
+def decoder_pass_buckets(window: int, max_rows: int) -> tuple[int, ...]:
+    """Return window-aligned decoder graph buckets and the exact row limit.
+    Small batches step by one window and midsize batches by two to limit
+    padding. Large batches use progressively wider gaps to limit captures.
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py
@@ -32,6 +32,7 @@
```

### PR #22659 - [None][feat] DeepSeek-V4.1: CSA2 PrimTS sparse MLA provider, default on SM100/SM103/SM107

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22659
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/test_accuracy.py` 等 13 个文件；关联提交 `e0375d72e685`
- 自动提取（不是人工审计）: GitHub files API，73 个文件，+15523/-1123，可读补丁 17968 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py` modified +14/-4 (18 lines); hunks: -137,12 +137,22 @@ def route(; symbols: route
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py` modified +5/-2 (7 lines); hunks: -51,13 +51,16 @@ def _backend(heads: int, device):; symbols: _backend
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py` modified +1/-1 (2 lines); hunks: -308,7 +308,7 @@ def _quantized_gemm(data, a_scale, weight, scale_sw, alpha,...; symbols: _quantized_gemm
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_mxfp8_linear.py` modified +0/-0 (0 lines)
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_sparse_decode.py` modified +0/-0 (0 lines)
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py` modified +0/-0 (0 lines)
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py` modified +2/-2 (4 lines); hunks: -166,7 +166,7 @@ def _run_mmmu(self, moe_config=None):; -201,7 +201,7 @@ def _run(self, mocker, dspark, moe_config=None, draft_moe_ba...; symbols: _run_mmmu, _run
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/test_accuracy.py` modified +2/-2 (4 lines); hunks: -61,7 +61,7 @@ def test_gsm8k(self, mocker):; -81,7 +81,7 @@ def test_block_reuse_encoder_recovery(self):; symbols: test_gsm8k, test_block_reuse_encoder_recovery

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py
@@ -137,12 +137,22 @@ def route(
-    # The pools are the engine's CSA2CacheManager's, in the byte formats the
-    # target's ops write (an fp8 sliding window, fp4 compressed rows).
-    if kv_cache_quant_algo != QuantAlgo.FP8:
+    # The pools are the engine's CSA2CacheManager's, in the byte formats the target's ops write:
+    # a sliding window of 528-byte fp8 records with a UE8M0 scale per 32 channels, and fp4
+    # compressed rows. The manager allocates those records for kv_cache_config.dtype
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py
@@ -51,13 +51,16 @@ def _backend(heads: int, device):
+        # The native provider by name: under auto selection a TRTLLM_CSA2_COMPUTE_BACKEND override would
+        # choose the provider, and this operator runs only native FP8 staging.
-            attn = _BACKENDS[key] = create_attention(
+            attn = create_attention(
-                sparse_params=CSA2Params(), kv_cache_dtype="fp8",
+                sparse_params=CSA2Params(compute_backend="trtllm"), kv_cache_dtype="fp8_ds_mla",
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py
@@ -308,7 +308,7 @@ def _quantized_gemm(data, a_scale, weight, scale_sw, alpha, out=None, native_eag
```

### PR #23630 - [None][test] Enable Pyrefly missing-attribute checks in tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23630
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；关联提交 `be0ef84367a5`
- 自动提取（不是人工审计）: GitHub files API，479 个文件，+3945/-2004，可读补丁 19216 行。

- `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +1/-0 (1 lines); hunks: -493,6 +493,7 @@ def test_server_chat_template_path_uses_v41_custom_tokenizer():; symbols: test_server_chat_template_path_uses_v41_custom_tokenizer
- `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +12/-6 (18 lines); hunks: -894,6 +894,7 @@ def admit(case: tuple, request_id: int, tokens: list[int]) -...; -1173,13 +1174,14 @@ def _run_dp_decoder_replay(scratch: bool = False) -> None:; symbols: admit, global_bytes, _run_dp_decoder_replay, test_attention_dp_decoder_bounded_replay
- `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +9/-0 (9 lines); hunks: -806,6 +806,7 @@ def test_composite_config_refuses_to_drop_the_quantization_p...; -1016,6 +1017,7 @@ def test_release_config_exposes_every_text_field_off_the_c...; symbols: test_composite_config_refuses_to_drop_the_quantization_policy, test_release_config_exposes_every_text_field_off_the_composite, shared_walk, _ReplayMetadata
- `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py` modified +3/-0 (3 lines); hunks: -23,6 +23,9 @@ class ConsumableWeightsDict:; symbols: ConsumableWeightsDict, __init__
- `tensorrt_llm/_torch/pyexecutor/py_executor.py` modified +85/-58 (143 lines); hunks: -19,7 +19,7; -58,6 +58,7; symbols: PyExecutor, _initialize_execution, on_detected, _maybe_record_hang_diagnostic_phase
- `tensorrt_llm/executor/zmq_wire/codec.py` modified +66/-55 (121 lines); hunks: -124,7 +124,7 @@ def put_blob(; -135,10 +135,10 @@ def get_blob(; symbols: put_blob, get_blob, track_shm
- `tensorrt_llm/llmapi/llm.py` modified +68/-9 (77 lines); hunks: -24,7 +24,7; -35,7 +35,8; symbols: RequestOutput, __init__, BaseLLM, _validate_prepared_media
- `tensorrt_llm/contracts/engine/v1/wire_codec.py` modified +42/-28 (70 lines); hunks: -148,11 +148,22 @@ class FrameRow:; -165,7 +176,7 @@ def encode_frame(; symbols: FrameRow, parsed_extra, encode_frame, _encode_frame_python

```diff
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -493,6 +493,7 @@ def test_server_chat_template_path_uses_v41_custom_tokenizer():
+    assert isinstance(prompt, str)
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -894,6 +894,7 @@ def admit(case: tuple, request_id: int, tokens: list[int]) -> LlmRequest:
+        assert isinstance(manager, CSA2CacheManager)
@@ -1173,13 +1174,14 @@ def _run_dp_decoder_replay(scratch: bool = False) -> None:
-    parallel_moe_executor: MPIPoolExecutor | None,
+    parallel_moe_executor: tuple[MPIPoolExecutor, int] | None,
-    results = [parallel_moe_executor.submit(_run_dp_decoder_replay, True) for _ in range(2)]
+    executor, world_size = parallel_moe_executor
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -806,6 +806,7 @@ def test_composite_config_refuses_to_drop_the_quantization_policy(monkeypatch):
+    assert isinstance(cfg.text_config, DeepseekV41TextConfig)
@@ -1016,6 +1017,7 @@ def test_release_config_exposes_every_text_field_off_the_composite():
+    assert isinstance(config.text_config, DeepseekV41TextConfig)
@@ -2005,6 +2007,13 @@ def shared_walk(self, weights, skip_modules):
+    begin_model_forward: Mock
```

### PR #23441 - [https://nvbugs/7174910][fix] Bound test subprocesses and restore CPU checks

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23441
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`；关联提交 `3010a82097a1`
- 自动提取（不是人工审计）: GitHub files API，19 个文件，+149/-22，可读补丁 403 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +3/-1 (4 lines); hunks: -130,5 +130,7 @@ def test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helper...; symbols: test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py
@@ -130,5 +130,7 @@ def test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers():
-    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
+    done = subprocess.run(
+        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60
+    )
```

### PR #23613 - [None][test] Add disaggregated stress coverage for recently added models

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23613
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxdp4_gendp4_deepseek_v41_flash_nvfp4_dspark.yaml`；关联提交 `bdae57e7c09f`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+767/-15，可读补丁 932 行。

- `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxdp4_gendp4_deepseek_v41_flash_nvfp4_dspark.yaml` added +94/-0 (94 lines); hunks: -0,0 +1,94

```diff
diff -- tests/integration/defs/disaggregated/test_configs/disagg_config_ctxdp4_gendp4_deepseek_v41_flash_nvfp4_dspark.yaml
@@ -0,0 +1,94 @@
+model: DeepSeek-V4.1-Flash-NVFP4
+hostname: localhost
+backend: pytorch
+context_servers:
+  num_instances: 1
+  max_num_tokens: 16640
```

### PR #24000 - [https://nvbugs/7244940][fix] [https://nvbugs/7244933] Check cross-host peer memory before DeepSeek-V4.1 startup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24000
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` 等 9 个文件；关联提交 `7678eda0ecef`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+478/-99，可读补丁 892 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +215/-4 (219 lines); hunks: -1,16 +1,15; -132,3 +131,215 @@ def test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_help...; symbols: test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers, test_accuracy_worker_placement, run, test_peer_memory_uses_worker_hosts
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` modified +72/-4 (76 lines); hunks: -143,6 +143,74 @@ def _is_megamoe(model_config: ModelConfig, llm_args: Option...; -344,7 +412,7 @@ def dep2_refused(model_config: ModelConfig, llm_args: Option...; symbols: _is_megamoe, require_peer_memory, _split_desc, dep2_refused
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py` modified +2/-1 (3 lines); hunks: -37,7 +37,7; -71,6 +71,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +2/-1 (3 lines); hunks: -217,7 +217,7; -1812,6 +1812,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +2/-1 (3 lines); hunks: -175,7 +175,7; -1515,6 +1515,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py` modified +2/-1 (3 lines); hunks: -202,7 +202,7; -2021,6 +2021,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_small_m_opt_in.py` modified +2/-0 (2 lines); hunks: -77,6 +77,8 @@ def shell_init(self, model, *args, **kwargs):; symbols: shell_init
- `tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py` modified +2/-26 (28 lines); hunks: -52,6 +52,7; -169,31 +170,6 @@ def _phase_timing(timings: dict, phase: str):; symbols: _phase_timing, _skip_unsupported_lamport_placement, _Nvfp4Target, serving

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py
@@ -1,16 +1,15 @@
-"""The family's multi-rank launchers (`_v41_launch`): the ranks get the checkout on PYTHONPATH only when it is the
-tensorrt_llm this process imports (CI runs an unbuilt checkout beside an installed wheel; the checkout first on the
-path broke every rank's import), and every launcher's deadline plus the grace stays below the CI timeouts around it."""
+"""DeepSeek-V4.1 multi-rank launch paths, timeouts and peer memory requirements."""
+from unittest.mock import MagicMock, Mock
-__extra_import_path__ = ["."]
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py
@@ -143,6 +143,74 @@ def _is_megamoe(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]) ->
+def require_peer_memory(model_config: ModelConfig) -> None:
+    """Check the actual TP placement collectively at construction, before creating workspaces."""
+    import torch
+    from cuda.bindings import driver as cuda
+    from tensorrt_llm._torch.distributed.communicator import Distributed
+    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py
@@ -37,7 +37,7 @@
```

### PR #23719 - [None][fix] Resolve production Pyrefly name and call diagnostics

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23719
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `7d15eaac32f9`
- 自动提取（不是人工审计）: GitHub files API，164 个文件，+1248/-801，可读补丁 4734 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +2/-1 (3 lines); hunks: -247,7 +247,7 @@ def _forward(; -3834,6 +3834,7 @@ class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):; symbols: _forward, attend_live_rows, DeepseekV41ForCausalLM

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -247,7 +247,7 @@ def _forward(
-                self.attend_rows(*args, row_split.attn_metadata, row_split.rows)
+                self.attend_rows(*args, attn_metadata=row_split.attn_metadata, rows=row_split.rows)
@@ -3834,6 +3834,7 @@ class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):
+    model: DeepseekV41Model
```

### PR #24026 - [None][perf] CSA2 SM103 CTX: add PrefixGather V5 256b, Dec20L O-B and RMSNorm/mHC MXFP8 fusions

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24026
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `9377847f384b`
- 自动提取（不是人工审计）: GitHub files API，15 个文件，+832/-136，可读补丁 1504 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +19/-1 (20 lines); hunks: -44,6 +44,7; -1460,11 +1461,22 @@ def forward(; symbols: forward
- `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +66/-0 (66 lines); hunks: -15,6 +15,7; -3775,3 +3776,68 @@ def fake_fused(*args, **kwargs):; symbols: fake_fused, test_decoder_prefill_mxfp8_boundary, boundary, attention

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -44,6 +44,7 @@
+from ..attention.backends.sparse.csa2.module import MhcPrefillInput
@@ -1460,11 +1461,22 @@ def forward(
+            del boundary
+            # The context indexer and compressor can still read the normalized BF16 rows.
+            prefill_mxfp8 = (
+                not mxfp8
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -15,6 +15,7 @@
+import weakref
@@ -3775,3 +3776,68 @@ def fake_fused(*args, **kwargs):
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    "case", ["pair", "fallback", "mixed", "row_split", "live_rows", "breakable"]
+)
```

### PR #23951 - [None][perf] Blackwell mHC: add Exact-TF32 MhcCoefficientTcV2Kernel and MhcCoefV2TunableRunner

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23951
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_lagged_coefficients.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `a274d8d3d415`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+551/-39，可读补丁 823 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-0 (22 lines); hunks: -45,6 +45,7; -1655,6 +1656,7 @@ class DeepseekV41Model(DeepseekV4Model):; symbols: DeepseekV41Model, __init__, _fork_prologue, forward
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_lagged_coefficients.py` modified +1/-1 (2 lines); hunks: -46,7 +46,7 @@ class HcLaggedCoefficients(OpWrapper):; symbols: HcLaggedCoefficients
- `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +37/-2 (39 lines); hunks: -59,7 +59,7; -104,9 +104,13 @@ def init_base(model: DeepseekV41Model, model_config: ModelC...; symbols: init_base, test_context_only_logits_do_not_call_omitted_output_head, test_mhc_grid_tuning_in_model_forward, test_context_only_forward_routes_warmup_to_source_and_refuses_destination

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -45,6 +45,7 @@
+from ..autotuner import AutoTuner
@@ -1655,6 +1656,7 @@ class DeepseekV41Model(DeepseekV4Model):
+    _mhc_graph_rows = 0
@@ -1707,6 +1709,10 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs)
+        if model_config.use_cuda_graph:
+            spec = model_config.spec_config
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_lagged_coefficients.py
@@ -46,7 +46,7 @@ class HcLaggedCoefficients(OpWrapper):
-    The engine's choice for an attention-DP boundary of `n` rows (`mHC.lagged_coefficients`, not TP-replicated):
+    This Modeling V2 op selects the following kernels for an attention-DP boundary of `n` rows.
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -59,7 +59,7 @@
-from tensorrt_llm.llmapi.llm_args import CSA2SparseAttentionConfig
+from tensorrt_llm.llmapi.llm_args import CSA2SparseAttentionConfig, DSparkDecodingConfig
@@ -104,9 +104,13 @@ def init_base(model: DeepseekV41Model, model_config: ModelConfig) -> None:
-        max_num_tokens=8,
```

### PR #23812 - [None][perf] CSA2 SM103: add pure-FP32 BlockSelect L02/Slim-SMEM kernels and StageCD late-PDL

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23812
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/attention.py` 等 8 个文件；关联提交 `c70431fa93cc`
- 自动提取（不是人工审计）: GitHub files API，24 个文件，+1239/-61，可读补丁 1720 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_split_row.py` modified +23/-11 (34 lines); hunks: -29,7 +29,13; -38,16 +44,18 @@ def split_row_heads(; symbols: split_row_heads, block_select_rows, consumer_block_topk
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` modified +12/-3 (15 lines); hunks: -329,7 +329,7 @@ class Csa2IndexerTopkDecode(OpWrapper):; -365,6 +365,15 @@ class Csa2IndexerTopkDecode(OpWrapper):; symbols: Csa2IndexerTopkDecode, prepare_block_select, __call__
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_split_row.py` modified +9/-2 (11 lines); hunks: -64,10 +64,17 @@ def _select_inputs(rows, width, gen):; symbols: _select_inputs, test_block_select_cells
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` modified +1/-0 (1 lines); hunks: -686,6 +686,7 @@ def _prep_projections(self, dev):; symbols: _prep_projections
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` modified +1/-0 (1 lines); hunks: -539,6 +539,7 @@ def post_load(self) -> None:; symbols: post_load, _prep_projections
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +1/-0 (1 lines); hunks: -776,6 +776,7 @@ def _prep_projections(self, dev):; symbols: _prep_projections
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +1/-0 (1 lines); hunks: -447,6 +447,7 @@ def buf(*shape, dtype=torch.bfloat16):; symbols: buf, prep_projections
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/attention.py` modified +1/-0 (1 lines); hunks: -529,6 +529,7 @@ def post_load(self) -> None:; symbols: post_load, _prep_projections

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_split_row.py
@@ -29,7 +29,13 @@
-    next_n: int, heads: int, requests: int, width: int, top_k: int, publish_k: int
+    next_n: int,
+    heads: int,
+    requests: int,
+    width: int,
+    top_k: int,
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py
@@ -329,7 +329,7 @@ class Csa2IndexerTopkDecode(OpWrapper):
-    (`block_select_rows`: the candidate source above 64 rows, other layers from 256, the kernel's widths), the picks,
+    (`block_select_rows` uses the engine's dispatch policy), the picks,
@@ -365,6 +365,15 @@ class Csa2IndexerTopkDecode(OpWrapper):
+    @staticmethod
+    def prepare_block_select(device: torch.device) -> None:
+        """Fix the native BlockSelect route when this device loads the model."""
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_split_row.py
@@ -64,10 +64,17 @@ def _select_inputs(rows, width, gen):
```

### PR #23510 - [None][feat] DeepSeek-V4/V4.1 RL support: deterministic mhc_pre_mapping and allow_partial_loading

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23510
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `10b407080418`
- 自动提取（不是人工审计）: GitHub files API，14 个文件，+1925/-204，可读补丁 2769 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +230/-24 (254 lines); hunks: -102,6 +102,7; -304,11 +305,10 @@ def forward_live_rows(states, positions, destination):; symbols: forward_live_rows, load_weights, _rename_and_validate_weights
- `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +54/-7 (61 lines); hunks: -3,7 +3,7; -161,8 +161,28 @@ def load_draft_weights(self, weights, weight_mapper=None) -...; symbols: load_draft_weights, post_load_weights, load_weights, load_image_weight
- `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +682/-0 (682 lines); hunks: -3876,3 +3876,685 @@ def after_attention():; symbols: after_attention, test_deepseek_v41_partial_loading_skips_missing_modules_and_keeps_unexpected_audit, _FakeNorm, __init__

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -102,6 +102,7 @@
+    _has_raw_deepseek_v4_keys,
@@ -304,11 +305,10 @@ def forward_live_rows(states, positions, destination):
-    def load_weights(self, weights):
-        """Load one complete attention subtree with exact key coverage."""
-        if len(weights) != 1:
-            raise ValueError("CSA2 attention expects one checkpoint weight dictionary")
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -3,7 +3,7 @@
-from typing import Sequence
+from typing import Any, Dict, Optional, Sequence
@@ -161,8 +161,28 @@ def load_draft_weights(self, weights, weight_mapper=None) -> None:
-    def load_weights(self, weights, weight_mapper=None) -> None:
-        if self.vision is not None:
+    def load_weights(
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -3876,3 +3876,685 @@ def after_attention():
```

### PR #23806 - [None][feat] DeepSeek-V4.1: add opt-in CEP2 modeling_v2 context target

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23806
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/cp_plan.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/weights.py` 等 28 个文件；关联提交 `103ef1603f0c`
- 自动提取（不是人工审计）: GitHub files API，33 个文件，+3968/-45，可读补丁 4304 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py` added +1475/-0 (1475 lines); hunks: -0,0 +1,1475; symbols: _Engram, __init__, load, _lookup
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py` added +1017/-0 (1017 lines); hunks: -0,0 +1,1017; symbols: _note, _sparse_workspace, StepCtx, _publish_mask
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_modeling_v2_cep2_attention_cp.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: _Kvm, __init__, pool, step_table
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/cp_plan.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: AttentionCpEntry, AttentionCpPlan, __post_init__, num_requests
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_cp_plan.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: _plan, _covered_rows, test_split_chunk_covers_every_row_once_with_aligned_interiors, test_split_rotates_tail_with_request_key
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/weights.py` added +142/-0 (142 lines); hunks: -0,0 +1,142; symbols: padded_inter, load_experts, scalar, load
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` modified +100/-0 (100 lines); hunks: -27,6 +27,8; -424,6 +426,104 @@ def dep2_refused(model_config: ModelConfig, llm_args: Opti...; symbols: dep2_refused, cep2_refused, dep_refused
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py` modified +57/-1 (58 lines); hunks: -44,6 +44,10; -71,6 +75,11; symbols: _sm120_vision_config, resolve

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py
@@ -0,0 +1,1475 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / cep2 (the context role, opt-in).
+DeepSeek-V4.1-Flash, modelopt MIXED_PRECISION export: 40 layers, hidden 5120,
+64 query heads of dim 512 (one shared KV head), q-LoRA 1280, 384 routed experts
+at top-6 plus one shared expert (intermediate 2304). Routed experts are NVFP4
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py
@@ -0,0 +1,1017 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CSA2 attention of deepseek-v4.1-flash, assembled from catalog entries.
+Semantics are the checkpoint reference's `Attention` / `Compressor` / `Indexer` (HF `model.py`); the state
+lives in the engine's `CSA2CacheManager` pools (the allocator), in the row formats of `csa2_pack_rows`:
+* SWA pool, per layer: the last 128 rotated, fp8-quantized `kv` rows;
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_modeling_v2_cep2_attention_cp.py
@@ -0,0 +1,536 @@
```

### PR #23304 - [None][perf] Engram & EP2 P2P: add SM103 256-bit Grace C2C UVA gather, 1-ahead prefetch and zero-copy NVLink-5 P2P

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23304
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `3c3efcfc9d07`
- 自动提取（不是人工审计）: GitHub files API，22 个文件，+7642/-321，可读补丁 8465 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +677/-199 (876 lines); hunks: -66,6 +66,7; -111,6 +112,7; symbols: _AttentionDPEngramEmbeddings, _StagedEngramLookup, _EngramKvShard, _ExchangedEngramLookup
- `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +28/-0 (28 lines); hunks: -1657,3 +1657,31 @@ def test_attention_dp_encoder_pass_graph(; symbols: test_attention_dp_encoder_pass_graph, _run_ep2_p2p_and_adp_v256_rank, test_ep2_engram_p2p_and_adp_v256

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -66,6 +66,7 @@
+from ..modules.engram import functional as engram_functional
@@ -111,6 +112,7 @@
+    from ..distributed.ep2_ctx_p2p import Ep2EngramDirectHandle
@@ -418,8 +420,9 @@ class _AttentionDPEngramEmbeddings:
-    rows: torch.Tensor
+    rows: Optional[torch.Tensor]
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -1657,3 +1657,31 @@ def test_attention_dp_encoder_pass_graph(
+def _run_ep2_p2p_and_adp_v256_rank(_worker: int = 0) -> str | None:
+    import importlib
+    worker_mod = importlib.import_module("_torch.multi_gpu._ep2_engram_p2p_worker")
+    with torch.inference_mode():
+        return worker_mod.run_ep2_p2p_and_adp_v256_rank(_worker)
+@skip_pre_blackwell
```

### PR #24188 - [None][perf] modeling_v2 deepseek_v41 sm_120: MoE decode ops at 1..128 rows

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24188
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.h`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouterOp.cpp` 等 18 个文件；关联提交 `424bd4fb0486`
- 自动提取（不是人工审计）: GitHub files API，18 个文件，+4486/-36，可读补丁 2265 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` added +2421/-0 (2421 lines)
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu` added +674/-0 (674 lines); hunks: -0,0 +1,674
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py` added +396/-0 (396 lines); hunks: -0,0 +1,396; symbols: _zeros, routed_scratch, route_memory, shared_counters
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/test_modeling_v2_moe_decode.py` added +279/-0 (279 lines); hunks: -0,0 +1,279; symbols: experts, weights, router, clear_rows
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/shared_decode.py` added +256/-0 (256 lines); hunks: -0,0 +1,256; symbols: _tm, _quant_rows_128, _xq_kernel, _gate_up_kernel
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouterOp.cpp` added +153/-0 (153 lines); hunks: -0,0 +1,153
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py` modified +64/-22 (86 lines); hunks: -21,11 +21,17; -143,6 +149,8; symbols: _SharedExpert, __init__, post_load, forward_decode
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.h` added +82/-0 (82 lines); hunks: -0,0 +1,82

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu
@@ -0,0 +1,674 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py
@@ -0,0 +1,396 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The MoE sub-layer's decode ops at 1..128 rows, the two units ``_Layer._ffn`` runs side by side:
+* ``dsv4_fused_router_sm12x_moe`` (main stream): the router and this rank's routed experts in two launches, the fused
+  router (``csrc/dsv4FusedRouter.cu``) and the persistent fc1 + fc2 kernel (``kernels/moe/routed_decode.py``).
+* ``shared_decode_fp8_1x128`` (side stream): this rank's piece of the shared expert in three small Triton launches
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/test_modeling_v2_moe_decode.py
@@ -0,0 +1,279 @@
```

### PR #23916 - [None][test] Refactor MegaMoE and Adaptive EPLB unit tests by functionality

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23916
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py`；关联提交 `3b35cc544219`
- 自动提取（不是人工审计）: GitHub files API，68 个文件，+5630/-5524，可读补丁 12131 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py` renamed +0/-0 (0 lines)
- `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` modified +37/-16 (53 lines); hunks: -598,6 +598,8 @@ live in `mega_moe/` regardless of the language used to write...; -606,22 +608,40 @@ not prove the loader passed it the right projections or ha...

```diff
diff -- tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md
@@ -598,6 +598,8 @@ live in `mega_moe/` regardless of the language used to write their kernels.
+**Test design**
@@ -606,22 +608,40 @@ not prove the loader passed it the right projections or handled optional
-In [V1 MoE tests](../../../../tests/unittest/_torch/moe/):
-- Use `test_moe_impl_identity.py` for selection, declarations and rejection,
-  `test_moe_impl.py` for shared execution contracts and `test_moe_module.py`
-  for integration. Keep shared matrices and skips aligned with eligibility.
```

### PR #23829 - [None][perf] PyExecutor & CSA2 GEN: add C++20 nanobind host decode metadata and scheduler accelerator

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23829
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py`；关联提交 `a8794e93ca8a`
- 自动提取（不是人工审计）: GitHub files API，19 个文件，+954/-36，可读补丁 1336 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py` modified +17/-1 (18 lines); hunks: -14,12 +14,17; -38,6 +43,16 @@ def test_hooks_are_the_builtin_models():; symbols: test_hooks_are_the_builtin_models, test_builtin_native_generation_admission_defaults_off, test_target_declares_the_builtin_hooks
- `tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py` modified +126/-13 (139 lines); hunks: -138,6 +138,11 @@ def commit(self, req: LlmRequest, num_tokens: int, peft_pag...; -267,6 +272,7 @@ class KVCacheV2Scheduler(RequestScheduler):; symbols: commit, commit_generation_prefix, hold, KVCacheV2Scheduler
- `cpp/tensorrt_llm/nanobind/genHost/genHost.cpp` added +91/-0 (91 lines); hunks: -0,0 +1,91
- `cpp/tensorrt_llm/nanobind/csa2HostPrep/csa2HostPrep.cpp` modified +87/-0 (87 lines); hunks: -29,6 +29,7; -54,6 +55,8 @@ constexpr size_t kPageScanChunk = 64U;
- `tensorrt_llm/_torch/attention/backends/sparse/csa2/host_prep.py` modified +50/-3 (53 lines); hunks: -3,21 +3,23; -26,6 +28,7; symbols: _resolve_module, batch_last_pages, decode_page_changes, intervals_mapped
- `tensorrt_llm/_torch/attention/backends/sparse/csa2/metadata.py` modified +26/-9 (35 lines); hunks: -2541,16 +2541,16 @@ def prepare_csa2(self, *, swa_publication=None) -> None:; -2944,9 +2944,10 @@ def _prepare_pending_owner_tables(self) -> None:; symbols: prepare_csa2, _prepare_pending_owner_tables, _steady_generation_step
- `cpp/tensorrt_llm/nanobind/genHost/genHost.h` added +29/-0 (29 lines); hunks: -0,0 +1,29; symbols: module_
- `tensorrt_llm/_torch/pyexecutor/runtime_hooks.py` modified +4/-0 (4 lines); hunks: -498,6 +498,10 @@ class RuntimeHooks:; symbols: RuntimeHooks

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py
@@ -14,12 +14,17 @@
+from tensorrt_llm._torch.models import modeling_deepseekv41 as v41
+    "tp4": (
+        "flash_mxfp4__sm_120__tp4_moe_tp2_ep2",
+        "ModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2",
+    ),
@@ -38,6 +43,16 @@ def test_hooks_are_the_builtin_models():
diff -- tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py
@@ -138,6 +138,11 @@ def commit(self, req: LlmRequest, num_tokens: int, peft_pages: int) -> None:
+    def commit_generation_prefix(self, num_tokens: int, num_requests: int) -> None:
+        """Charge a batch of single-beam generation requests without PEFT."""
+        self.num_tokens += num_tokens
+        self.num_requests += num_requests
@@ -267,6 +272,7 @@ class KVCacheV2Scheduler(RequestScheduler):
+    _schedule_generation_prefix: Callable | None = None
diff -- cpp/tensorrt_llm/nanobind/genHost/genHost.cpp
@@ -0,0 +1,91 @@
```

### PR #24019 - [None][perf] Blackwell MoE: add SM103 Swap-AB FP8 fast_shared_fc2_ab kernel and SharedFc2FastCtasRunner

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24019
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `023e22432053`
- 自动提取（不是人工审计）: GitHub files API，19 个文件，+872/-107，可读补丁 1273 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -1756,6 +1756,7 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: __init__

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1756,6 +1756,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs)
+            sm103_fast_shared_fc2=True,
```

### PR #24020 - [None][perf] Blackwell SM103: accelerate strict BF16 LMHead argmax with persistent tcgen05 and reuse exact Gumbel sampling

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24020
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/speculative/dspark_v41.py`；关联提交 `46d934be1305`
- 自动提取（不是人工审计）: GitHub files API，15 个文件，+886/-8，可读补丁 1033 行。

- `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +19/-0 (19 lines); hunks: -61,6 +61,25 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, prepare_vocab_sharded_sampling, _allocate_context_storage

```diff
diff -- tensorrt_llm/_torch/speculative/dspark_v41.py
@@ -61,6 +61,25 @@ def __init__(self, *args, **kwargs) -> None:
+    def prepare_vocab_sharded_sampling(self, lm_head: torch.nn.Module) -> None:
+        """Prepare native greedy keys for a replicated or group-sharded V4.1 target head.
+        Args:
+            lm_head: Loaded target projection with a BF16 [vocab, hidden] weight.
+        """
+        from ..modules.bf16_argmax_head import prepare_bf16_head
```

### PR #23926 - [None][perf] Blackwell MXFP8: add Stream-K, O-B/mHC fusion and two-wave B-reuse

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23926
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `b77fb33a6a87`
- 自动提取（不是人工审计）: GitHub files API，15 个文件，+1049/-148，可读补丁 1996 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +19/-1 (20 lines); hunks: -72,6 +72,7; -208,6 +209,7 @@ def forward(; symbols: forward, _forward, attend_live_rows, _apply_fused_engram
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py` modified +12/-7 (19 lines); hunks: -112,17 +112,22 @@ def _dense(m: int, n: int, k: int, graph: bool = False) ->...; -186,12 +191,12 @@ def _tune_weight(weight: torch.Tensor, scale_sw: torch.Ten...; symbols: _dense, _backends, _tune_weight, _quantized_gemm
- `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +33/-0 (33 lines); hunks: -4558,3 +4558,36 @@ def _raw_table(seed: int) -> dict[str, torch.Tensor]:; symbols: _raw_table, test_decoder_forwards_streamk_mhc_to_csa2, project, split

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -72,6 +72,7 @@
+    Csa2ObMhc,
@@ -208,6 +209,7 @@ def forward(
+        streamk_mhc: Csa2ObMhc | None = None,
@@ -225,6 +227,7 @@ def forward(
+                streamk_mhc,
@@ -240,6 +243,7 @@ def _forward(
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py
@@ -112,17 +112,22 @@ def _dense(m: int, n: int, k: int, graph: bool = False) -> bool:
-def _backends(m: int) -> Tuple[str, ...]:
-    """The autotuned GEMM's candidates for `m` rows."""
+def _backends(m: int, n: int, k: int) -> Tuple[str, ...]:
+    """The autotuned GEMM's candidates for an M-by-N-by-K projection."""
+    from tensorrt_llm._torch.modules.mxfp8_swapab import CSA2_STREAMK_ROWS
-        return ("cutedsl_swap_ab",)
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -4558,3 +4558,36 @@ def _raw_table(seed: int) -> dict[str, torch.Tensor]:
```

### PR #23935 - [None][fix] DeepSeek-V4.1: isolate Sinkhorn graph capture and bound indexer work

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23935
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` 等 11 个文件；关联提交 `3ff769a61bfe`
- 自动提取（不是人工审计）: GitHub files API，26 个文件，+462/-138，可读补丁 1387 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py` modified +15/-10 (25 lines); hunks: -10,7 +10,7; -22,6 +22,7; symbols: csa2_indexer_plan, tile_rows, _run_group
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_decode.py` modified +23/-0 (23 lines); hunks: -161,6 +161,29 @@ def test_prefill_certified_cells(cell, certifying): # noqa:...; symbols: test_prefill_certified_cells, test_paged_prefill_respects_logits_budget, track_tile, test_deepgemm_masked_table_replaces_the_mask_launch
- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +12/-3 (15 lines); hunks: -1533,7 +1533,6 @@ def forward(; -1843,21 +1842,28 @@ def _apply_fused_engram(; symbols: forward, _apply_fused_engram
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` modified +11/-3 (14 lines); hunks: -16,7 +16,9; -686,9 +688,9 @@ def is_valid(; symbols: is_valid, Csa2IndexerTopkPrefill, __call__, reference
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` modified +7/-4 (11 lines); hunks: -92,7 +92,7 @@ def _run_group(; -107,16 +107,19 @@ def _run_group(; symbols: _run_group
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_packed.py` modified +11/-0 (11 lines); hunks: -109,6 +109,17 @@ def test_unmapped_pages_are_never_picked():; symbols: test_unmapped_pages_are_never_picked, test_packed_plan_bounds_padded_storage, test_rejections
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +6/-4 (10 lines); hunks: -239,11 +239,11 @@ def _per_rows(ctx: StepCtx, key, make):; -380,6 +380,7 @@ def __init__(self, cfg, layer_idx: int, mapping):; symbols: _per_rows, _prefill_tile, _chunk_consts, __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` modified +3/-0 (3 lines); hunks: -21,6 +21,7; -571,6 +572,7 @@ def __init__(self, cfg, layer_idx: int, mapping):; symbols: __init__, _index_topk

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py
@@ -10,7 +10,7 @@
-rows): request pieces of at most `budget // columns(width)` rows, merged while a group stays within `chunk` rows
+rows): request pieces sized for the padded logits allocation, merged while a group stays within `chunk` rows
@@ -22,6 +22,7 @@
+from tensorrt_llm._torch.attention.backends.sparse.params import mqa_logits_tile_rows
@@ -49,24 +50,25 @@ def csa2_indexer_plan(
+    def tile_rows(width: int) -> int:
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_decode.py
@@ -161,6 +161,29 @@ def test_prefill_certified_cells(cell, certifying):  # noqa: F811
+def test_paged_prefill_respects_logits_budget(monkeypatch):
+    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention import (
+        csa2_indexer_decode,
+    )
+    pool, table, pos, rid, q, w = _inputs(1, [range(256, 289)], [289])
+    args = (q, w, pos, rid, pool, table, 1, TOPK, 296)
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1533,7 +1533,6 @@ def forward(
```

### PR #24298 - [https://nvbugs/7265040][fix] Remove personal fork branch reference from DeepSeek V4.1 routed_decode.py header

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24298
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py`；关联提交 `6cca60bf9511`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+1/-2，可读补丁 10 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` modified +1/-2 (3 lines); hunks: -17,8 +17,7

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py
@@ -17,8 +17,7 @@
-# Sections 2 and 4 are proposed upstream: https://github.com/nvchenghaoz/flashinfer, branch
-# chenghao/sm12x-moe-fc12-fused.
+# Sections 2 and 4 are proposed upstream to FlashInfer.
```

### PR #24021 - [TRTLLM-18345][test] Stress Mistral Large 4 across two GB300 nodes

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24021
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`；关联提交 `eabee821b3cb`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+238/-29，可读补丁 446 行。

- `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +3/-1 (4 lines); hunks: -35,6 +35,7 @@ worker_config:; -49,7 +50,8 @@ context_config:

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml
@@ -35,6 +35,7 @@ worker_config:
+    enable_block_reuse: false
@@ -49,7 +50,8 @@ context_config:
-generation_config: {}
+generation_config:
+  return_perf_metrics: true
```

### PR #23954 - [None][perf] MegaMoE: add lossless SM103 Mid/High scheduling, One-Round Router packed-sort/PDL and SM103 combine_dedup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23954
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_workspace.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/test_modeling_v2_megamoe_routing.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py`；关联提交 `90af84c8c9e1`
- 自动提取（不是人工审计）: GitHub files API，24 个文件，+1045/-221，可读补丁 2732 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py` modified +146/-40 (186 lines); hunks: -9,7 +9,7; -113,9 +113,9 @@ def _summed(partials: RouterLogitPartials) -> torch.Tensor:; symbols: _summed, _biases, _check_draft_bank, _run
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/test_modeling_v2_megamoe_routing.py` modified +3/-1 (4 lines); hunks: -179,7 +179,9 @@ def test_the_ladder_matches_the_engines():; symbols: test_the_ladder_matches_the_engines, test_pick_bucket_is_the_smallest_fit_and_raises_past_the_top
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_workspace.py` modified +1/-1 (2 lines); hunks: -54,7 +54,7 @@ class MegaMoeTokenBuckets(OpWrapper):; symbols: MegaMoeTokenBuckets, __call__

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py
@@ -9,7 +9,7 @@
-against the metadata push.
+against the SM103 packed pull or the metadata push.
@@ -113,9 +113,9 @@ def _summed(partials: RouterLogitPartials) -> torch.Tensor:
-def _biases(world_size: int) -> dict:
-    base = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05
-    per_rank = _NUM_EXPERTS // world_size
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/test_modeling_v2_megamoe_routing.py
@@ -179,7 +179,9 @@ def test_the_ladder_matches_the_engines():
-        assert megamoe_token_buckets(n, 103) == MegaMoECuteDsl._resolve_maxt_buckets(n)
+        assert megamoe_token_buckets(n, 103) == MegaMoECuteDsl._resolve_maxt_buckets(
+            n, flash_decode=False
+        )
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_workspace.py
@@ -54,7 +54,7 @@ class MegaMoeTokenBuckets(OpWrapper):
-    note = "The engine's own `MegaMoECuteDsl._resolve_maxt_buckets` is the same ladder; the test compares them."
+    note = "V2 keeps the coarse engine ladder. The finer SM103 Flash ladder requires V1 provider sizing."
```

### PR #20781 - [TRTLLM-16725][feat] Add Model Streamer checkpoint loading

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20781
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/engram/engram_table/test_modeling_v2_engram_table.py`；关联提交 `96498a3376bf`
- 自动提取（不是人工审计）: GitHub files API，30 个文件，+1616/-81，可读补丁 2157 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/engram/engram_table/test_modeling_v2_engram_table.py` modified +3/-3 (6 lines); hunks: -224,7 +224,7 @@ def test_targets_engram_module_requires_regular_checkpoint_l...; -235,6 +235,6 @@ def test_targets_engram_module_requires_regular_checkpoint_l...; symbols: test_targets_engram_module_requires_regular_checkpoint_loading
- `tensorrt_llm/_torch/models/checkpoints/model_streamer/model_loading.py` added +654/-0 (654 lines); hunks: -0,0 +1,654; symbols: ModelStreamerPlan, ModelStreamerMetricNames, _get_weight_source_map, _world_allgather
- `tensorrt_llm/_torch/models/checkpoints/model_streamer/__init__.py` added +14/-0 (14 lines); hunks: -0,0 +1,14
- `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py` modified +4/-1 (5 lines); hunks: -55,8 +55,11
- `tensorrt_llm/_torch/distributed/initialization.py` modified +71/-1 (72 lines); hunks: -5,24 +5,28; -520,6 +524,72 @@ def ensure_lamport_torch_distributed(; symbols: ensure_lamport_torch_distributed, model_streamer_torch_distributed, moe_ep_process_group
- `tensorrt_llm/_torch/pyexecutor/model_loader.py` modified +62/-9 (71 lines); hunks: -57,6 +57,8; -633,18 +635,28 @@ def _resolve_checkpoint_io_policy(; symbols: _resolve_checkpoint_io_policy, construct_checkpoint_loader, _checkpoint_startup_metadata, _check_post_init_model_compat
- `tensorrt_llm/llmapi/llm_args.py` modified +31/-3 (34 lines); hunks: -9264,6 +9264,7 @@ class CheckpointIOPolicy(StrEnum):; -10067,9 +10068,15 @@ def validate_mla_skip_correction_config(self) -> 'Torch...; symbols: CheckpointIOPolicy, LoadFormat, validate_mla_skip_correction_config, validate_checkpoint_format
- `cpp/tensorrt_llm/runtime/ipcNvlsMemory.cu` modified +28/-0 (28 lines); hunks: -30,6 +30,7; -785,6 +786,33 @@ bool ipcNvlsFabricUsable()

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/engram/engram_table/test_modeling_v2_engram_table.py
@@ -224,7 +224,7 @@ def test_targets_engram_module_requires_regular_checkpoint_loading(target):
-    from tensorrt_llm.llmapi.llm_args import LoadFormat
+    from tensorrt_llm.llmapi.llm_args import CheckpointIOPolicy, LoadFormat
@@ -235,6 +235,6 @@ def test_targets_engram_module_requires_regular_checkpoint_loading(target):
-    _check_post_init_model_compat(model, LoadFormat.AUTO, loader)
+    _check_post_init_model_compat(model, LoadFormat.AUTO, loader, CheckpointIOPolicy.NATIVE)
-        _check_post_init_model_compat(model, LoadFormat.DUMMY, loader)
diff -- tensorrt_llm/_torch/models/checkpoints/model_streamer/model_loading.py
@@ -0,0 +1,654 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Model Streamer helpers that `ModelLoader` calls for ``checkpoint_io_policy="model_streamer"``.
+Run:ai Model Streamer streams checkpoint data to CPU and GPU, faster than the TRTLLM native loader.
+It has several modes to load data to GPU:
+- Non-distributed mode: each rank streams its required tensors from storage into CPU, then to GPU.
diff -- tensorrt_llm/_torch/models/checkpoints/model_streamer/__init__.py
@@ -0,0 +1,14 @@
```

### PR #23934 - [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23934
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/llmapi/reasoning/deepseek_v41.py`, `tensorrt_llm/serve/parsers/tool/deepseekv41_parser.py`, `tensorrt_llm/serve/tool_parser/deepseekv41_parser.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py`；关联提交 `7f4a8c18431e`
- 自动提取（不是人工审计）: GitHub files API，137 个文件，+12170/-8599，可读补丁 22610 行。

- `tensorrt_llm/serve/tool_parser/deepseekv41_parser.py` modified +10/-21 (31 lines); hunks: -1,27 +1,16; symbols: DeepSeekV41Parser, __init__
- `tensorrt_llm/llmapi/reasoning/deepseek_v41.py` added +28/-0 (28 lines); hunks: -0,0 +1,28; symbols: DeepSeekV41ReasoningParser
- `tensorrt_llm/serve/parsers/tool/deepseekv41_parser.py` added +29/-0 (29 lines); hunks: -0,0 +1,29; symbols: DeepSeekV41Parser, __init__
- `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` modified +1/-1 (2 lines); hunks: -31,11 +31,11

```diff
diff -- tensorrt_llm/serve/tool_parser/deepseekv41_parser.py
@@ -1,27 +1,16 @@
+"""Compatibility shim for tensorrt_llm.serve.parsers.tool.deepseekv41_parser. Add new code there."""
-from .deepseekv32_parser import DeepSeekV32Parser
+import warnings
+from tensorrt_llm.serve.parsers.tool.deepseekv41_parser import DeepSeekV41Parser
-class DeepSeekV41Parser(DeepSeekV32Parser):
-    """Tool parser for the DeepSeek V4.1 spaced DSML format.
diff -- tensorrt_llm/llmapi/reasoning/deepseek_v41.py
@@ -0,0 +1,28 @@
+# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/serve/parsers/tool/deepseekv41_parser.py
@@ -0,0 +1,29 @@
```

### PR #24130 - [TRTLLM-18820][feat] Accept prompt_embeds on DeepSeek-V4 and Qwen4-Exp

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24130
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `5bfcc1c93279`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+222/-18，可读补丁 428 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -4528,6 +4528,8 @@ class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):; symbols: DeepseekV41ForCausalLM

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -4528,6 +4528,8 @@ class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):
+    # Not validated with prompt_embeds, with or without Engram.
+    supports_prompt_embeds = False
```

### PR #24155 - [None][test] Refactor model-specific MoE unit tests by functionality

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24155
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/models/deepseek_v41/__init__.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/__init__.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/dsv4_router_test_utils.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py` 等 11 个文件；关联提交 `30daa873030d`
- 自动提取（不是人工审计）: GitHub files API，48 个文件，+2288/-2614，可读补丁 5924 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py` renamed +74/-121 (195 lines); hunks: -4,6 +4,13; -14,23 +21,6; symbols: _make_inputs, _stock_logits, _alloc_bundle, _check_staged_live_rows
- `tests/unittest/_torch/moe/models/deepseek_v41/test_parallel_moe.py` renamed +171/-14 (185 lines); hunks: -12,7 +12,11; -27,7 +31,20; symbols: _RoutedExperts, _shared_fp8_reference, dequantize_weight, _nvfp4_input
- `tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py` added +98/-0 (98 lines); hunks: -0,0 +1,98; symbols: _init_worker, _local_mpi_topology, parallel_moe_executor
- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_moe_gate.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: test_deepseek_v4_gate_defers_to_fused_router_quant, _spy
- `tests/unittest/_torch/moe/models/kimi_k3/general/test_moe_gate.py` renamed +6/-71 (77 lines); hunks: -1,48 +1,28; -103,48 +83,3 @@ def test_fused_route_quant_matches_unfused_chain(num_tokens):; symbols: _GateConfig, _dense_weights, test_fused_routing_matches_eager_reference, test_fused_route_quant_matches_unfused_chain
- `tests/unittest/_torch/moe/models/deepseek_v41/test_deepseek_v41_moe_reference.py` added +44/-0 (44 lines); hunks: -0,0 +1,44; symbols: _ReferenceRouting, __init__, apply, _nvfp4_input
- `tests/unittest/_torch/moe/models/deepseek_v41/routing/dsv4_router_test_utils.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: _make_inputs
- `tests/unittest/_torch/moe/models/deepseek_v41/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py
@@ -4,6 +4,13 @@
+from _torch.moe.models.deepseek_v41.routing.dsv4_router_test_utils import (
+    HIDDEN_SIZE,
+    NUM_EXPERTS,
+    ROUTED_SCALING_FACTOR,
+    TOP_K,
+    _make_inputs,
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_parallel_moe.py
@@ -12,7 +12,11 @@
-"""Quantized DS-V4.1 routed/shared MoE parity with real MPI reductions."""
+"""Check DeepSeek V4.1 native expert parallelism and shared expert reduction.
+Use pytest to spawn local workers. For external MPI, select cases that match the
+world size and use node-major rank placement. Each rank needs all local GPUs.
+"""
@@ -27,7 +31,20 @@
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py
@@ -0,0 +1,98 @@
```

### PR #24212 - [None][test] Run the DeepSeek-V4.1 1017 export in L0 and warm the checkpoint each case loads

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24212
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__cep2/test_accuracy.py`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`；关联提交 `ae7bedf43b80`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+144/-93，可读补丁 808 行。

- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py` modified +7/-8 (15 lines); hunks: -12,8 +12,10; -23,11 +25,8; symbols: _DeepseekV41Gate
- `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` modified +6/-6 (12 lines); hunks: -3,15 +3,15; -20,7 +20,7 @@ server_configs:
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__cep2/test_accuracy.py` modified +6/-1 (7 lines); hunks: -24,6 +24,7; -84,7 +85,11 @@ def _check_split_long_context(llm: LLM) -> None:; symbols: _check_split_long_context, TestModelingV2DeepseekV41FlashNvfp4Sm103Cep2

```diff
diff -- tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py
@@ -12,8 +12,10 @@
-"""Shared harness for the deepseek_v41 modeling_v2 accuracy targets (DeepSeek-V4.1-Flash-NVFP4 on GB300, and the
-native DeepSeek-V4.1-Flash release on RTX PRO 6000).
+"""Shared harness for the DeepSeek-V4.1 modeling_v2 accuracy targets.
+GB300 uses DeepSeek-V4.1-Flash-1017-NVFP4, except cep2, which uses DeepSeek-V4.1-Flash-NVFP4. RTX PRO 6000
+uses the native DeepSeek-V4.1-Flash release.
@@ -23,11 +25,8 @@
diff -- tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml
@@ -3,15 +3,15 @@
-# TestDeepSeekV41::test_gsm8k_dspark[nvfp4-tp4 / nvfp4-dp4] runs: TEP4
+# TestDeepSeekV41::test_gsm8k_dspark runs with the 1017 checkpoint: TEP4
-  model_name: deepseek_v41_flash_nvfp4_dspark
+  model_name: deepseek_v41_flash_1017_nvfp4_dspark
@@ -20,7 +20,7 @@ server_configs:
-    model_name: "deepseek_v41_flash_nvfp4_dspark"
diff -- tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__cep2/test_accuracy.py
@@ -24,6 +24,7 @@
```

### PR #23351 - [None][feat] Add runtime forward hot reload for PyTorch executor

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23351
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/speculative/dspark_v41.py`；关联提交 `27d41493befa`
- 自动提取（不是人工审计）: GitHub files API，37 个文件，+9277/-34，可读补丁 7320 行。

- `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +19/-0 (19 lines); hunks: -80,6 +80,25 @@ def prepare_vocab_sharded_sampling(self, lm_head: torch.nn.Mo...; symbols: prepare_vocab_sharded_sampling, reset_forward_hot_reload_state, _allocate_context_storage

```diff
diff -- tensorrt_llm/_torch/speculative/dspark_v41.py
@@ -80,6 +80,25 @@ def prepare_vocab_sharded_sampling(self, lm_head: torch.nn.Module) -> None:
+    def reset_forward_hot_reload_state(self) -> None:
+        """Clear managed draft page/residency caches alongside base DSpark rolling state."""
+        super().reset_forward_hot_reload_state()
+        self._draft_page_versions.clear()
+        self._draft_page_indices.clear()
+        self._draft_prepared_batch = None
```

### PR #23818 - [None][perf] Extend SM103 CuTe CTA scoring, fix the FusedRouterV4 2-CTA deadlock and stage mHC folds with TMA

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23818
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`；关联提交 `826e1af1a917`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+805/-236，可读补丁 1620 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py` modified +86/-2 (88 lines); hunks: -2,8 +2,11; -69,6 +72,80 @@ def _assert_equal(actual, expected):; symbols: _assert_equal, test_sm103_high_m_cta_scoring_graph, run, test_large_batch_pdl_warp_scoring_has_no_exit_barrier
- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py` modified +30/-14 (44 lines); hunks: -2,6 +2,8; -11,6 +13,7; symbols: test_fused_router_quant_shared_sf_replicas_and_unrouted, test_fused_router_quant_cuda_graph_replay_pdl_no_deadlock, _alloc_staged
- `cpp/tensorrt_llm/kernels/mhcKernels/sm103MhcKernels.cu` modified +376/-143 (519 lines); hunks: -578,9 +578,91 @@ struct PcnKernelArgs; -589,15 +671,19 @@ __device__ __forceinline__ void storeMxfp8Vec8(int tok, in...
- `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_fused_router_quant.py` modified +69/-66 (135 lines); hunks: -25,6 +25,7; -36,8 +37,6; symbols: _atomic_add_global_i32, _tcgen05_before_sync, _tmem_ld32, _mapa_u32
- `tensorrt_llm/_torch/modules/mhc/mhc_lowm.py` modified +13/-5 (18 lines); hunks: -1058,10 +1058,18 @@ def mhc_post_collapse_norm(; -1092,7 +1100,7 @@ def mhc_post_collapse_norm(; symbols: mhc_post_collapse_norm
- `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +9/-4 (13 lines); hunks: -47,8 +47,7; -1465,6 +1464,12 @@ def dsv4_route_nvfp4_quant(; symbols: dsv4_route_nvfp4_quant
- `cpp/tensorrt_llm/kernels/mhcKernels/sm103MhcKernels.h` modified +2/-2 (4 lines); hunks: -81,11 +81,11 @@ struct MhcPostCollapseNormSm103Params

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py
@@ -2,8 +2,11 @@
+from unittest.mock import patch
+from utils.quantized_activation import assert_mxfp8_close, assert_nvfp4_close
@@ -69,6 +72,80 @@ def _assert_equal(actual, expected):
+@pytest.mark.parametrize("num_tokens", [1281, 8191])
+@torch.inference_mode()
+def test_sm103_high_m_cta_scoring_graph(num_tokens: int) -> None:
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py
@@ -2,6 +2,8 @@
+from typing import Any
@@ -11,6 +13,7 @@
+from utils.quantized_activation import assert_nvfp4_close
@@ -382,16 +385,18 @@ def test_fused_router_quant_shared_sf_replicas_and_unrouted() -> None:
+@pytest.mark.timeout(120, method="thread")
-    """Back-to-back CUDA Graph replay at >74 clusters with chained PDL-to-PDL launches.
diff -- cpp/tensorrt_llm/kernels/mhcKernels/sm103MhcKernels.cu
@@ -578,9 +578,91 @@ struct PcnKernelArgs
```

### PR #24069 - [None][perf] Add lossless MXFP8 decode kernels for CSA2 sliding-window and global attention on SM103

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24069
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_gen_fmha.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_sparse_decode.py`；关联提交 `c74c2ee02329`
- 自动提取（不是人工审计）: GitHub files API，11 个文件，+1734/-129，可读补丁 2083 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_sparse_decode.py` modified +10/-1 (11 lines); hunks: -461,7 +461,9 @@ def test_bf16_query_of_an_eager_step():; -470,17 +472,24 @@ def test_mxfp8_output_is_inverse_rope_mxfp8_of_the_bf16_ou...; symbols: test_bf16_query_of_an_eager_step, test_mxfp8_output_is_inverse_rope_mxfp8_of_the_bf16_output
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_gen_fmha.py` modified +1/-0 (1 lines); hunks: -88,6 +88,7 @@ def __init__(self, capacity: int, extra_width: int, device):; symbols: __init__

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_sparse_decode.py
@@ -461,7 +461,9 @@ def test_bf16_query_of_an_eager_step():
-def test_mxfp8_output_is_inverse_rope_mxfp8_of_the_bf16_output():
+@pytest.mark.parametrize("force_cute", [False, True])
+def test_mxfp8_output_is_inverse_rope_mxfp8_of_the_bf16_output(monkeypatch, force_cute):
+    from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha
@@ -470,17 +472,24 @@ def test_mxfp8_output_is_inverse_rope_mxfp8_of_the_bf16_output():
+    if force_cute:
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_gen_fmha.py
@@ -88,6 +88,7 @@ def __init__(self, capacity: int, extra_width: int, device):
+        # Bank staging clears this counter before each dynamic gen_fmha launch, including graph replay.
```

### PR #24136 - [None][fix] Release DFlash arenas, DeepSeek-V4.1 pass graphs, H2D/staging caches, and Peft handles on teardown

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24136
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `232ed0865c57`
- 自动提取（不是人工审计）: GitHub files API，12 个文件，+351/-19，可读补丁 549 行。

- `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +47/-5 (52 lines); hunks: -99,18 +99,48 @@ class PassGraphPool:; -153,14 +183,25 @@ def __init__(self, body: Callable[..., HCState], pool: Pas...; symbols: PassGraphPool, __init__, acquire, release
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` modified +46/-5 (51 lines); hunks: -80,16 +80,46 @@ class PassGraphPool:; -140,13 +170,24 @@ def __init__(; symbols: PassGraphPool, __init__, acquire, release
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +11/-0 (11 lines); hunks: -1335,6 +1335,17 @@ def _forward_bcg(; symbols: _forward_bcg, clear_blocks_cuda_graph, _encoder_body
- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -2249,6 +2249,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, clear_blocks_cuda_graph, prewarm_decode_kernels

```diff
diff -- tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py
@@ -99,18 +99,48 @@ class PassGraphPool:
+        self._abandoned = False
+            self._abandoned = False
-    def release(self) -> None:
+    def release(
+        self, *, release_nccl_window_owners: bool = True, abandon_nccl_window_owners: bool = False
+    ) -> None:
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py
@@ -80,16 +80,46 @@ class PassGraphPool:
+        self._abandoned = False
+            self._abandoned = False
-    def release(self) -> None:
+    def release(
+        self, *, release_nccl_window_owners: bool = True, abandon_nccl_window_owners: bool = False
+    ) -> None:
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py
@@ -1335,6 +1335,17 @@ def _forward_bcg(
```

### PR #24144 - [None][perf] Add exact-dtype SM103 W4A8 kernels for DSpark draft MoE

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24144
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_dspark_draft_moe_tables.py`；关联提交 `b66fc5f7a43e`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+1913/-17，可读补丁 2177 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/test_dspark_draft_moe_tables.py` modified +13/-2 (15 lines); hunks: -39,9 +39,14 @@ def _combined(parts, rows):; -54,6 +59,7 @@ def recording(self, inputs, tactic=[-1, -1], routing_tables=No...; symbols: _combined, test_draft_moe_on_route_kernel_tables, recording, recording_fc2
- `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +1/-0 (1 lines); hunks: -298,6 +298,7 @@ def _enable_dspark_draft_moe(experts: nn.Module) -> None:; symbols: _enable_dspark_draft_moe

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_dspark_draft_moe_tables.py
@@ -39,9 +39,14 @@ def _combined(parts, rows):
+    from tensorrt_llm._torch.models.modeling_deepseekv41 import _MOE_CUTE_FC2_ROWS
+    other = torch.nn.Identity()
+    _enable_dspark_draft_moe(other)
+    assert not getattr(other, "sm103_draft_moe", False)
@@ -54,6 +59,7 @@ def recording(self, inputs, tactic=[-1, -1], routing_tables=None, **kw):  # noqa
+                self.sm103_draft_moe,
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -298,6 +298,7 @@ def _enable_dspark_draft_moe(experts: nn.Module) -> None:
+        backend.sm103_draft_moe = True
```

### PR #23498 - [None][perf] KV cache v2: add C++ host fast paths, SWA deferred sync and MPOL_PREFERRED host tier

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23498
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/speculative/dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py`；关联提交 `b1a35834359c`
- 自动提取（不是人工审计）: GitHub files API，37 个文件，+4629/-235，可读补丁 3413 行。

- `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py` modified +80/-1 (81 lines); hunks: -167,7 +167,7 @@ def test_private_page_tables_follow_request_lifetime_and_bat...; -447,3 +447,82 @@ def write(hidden, frames, mask, _, tables, capacities):; symbols: test_private_page_tables_follow_request_lifetime_and_batch_order, write, test_prepare_page_tables_uses_deferred_logical_history_on_slot_reentry
- `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +21/-6 (27 lines); hunks: -227,9 +227,22 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:; -346,6 +359,7 @@ def _prepare_page_tables(; symbols: _prewarm_draft_pages, _page_indices, _cache_history_length, _prepare_page_tables

```diff
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py
@@ -167,7 +167,7 @@ def test_private_page_tables_follow_request_lifetime_and_batch_order(monkeypatch
-    worker._page_indices = lambda cache, _: tables[id(cache)]
+    worker._page_indices = lambda cache, *_: tables[id(cache)]
@@ -447,3 +447,82 @@ def write(hidden, frames, mask, _, tables, capacities):
+def test_prepare_page_tables_uses_deferred_logical_history_on_slot_reentry(monkeypatch):
+    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
+    indices = [7, 8]
diff -- tensorrt_llm/_torch/speculative/dspark_v41.py
@@ -227,9 +227,22 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:
-    def _page_indices(self, cache, is_context: bool) -> tuple[int, tuple[int, ...]]:
+    def _cache_history_length(self, rid: int, cache) -> int:
-        first = max(0, cache.history_length - self._win) // manager.tokens_per_block
+        getter = getattr(manager, "get_history_length_by_id", None)
+        if getter is not None:
+            history = getter(rid)
```

### PR #24066 - [None][feat] MegaMoE: wire MoeConfig.use_low_precision_moe_combine to 16e2m1xbf16 and keep speculative draft in BF16

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24066
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/megamoe.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/cute_dsl_megamoe_nvfp4.py`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__dep/test_accuracy.py` 等 7 个文件；关联提交 `1aa305487392`
- 自动提取（不是人工审计）: GitHub files API，30 个文件，+215/-60，可读补丁 680 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` modified +34/-8 (42 lines); hunks: -559,10 +559,36 @@ def dep_refused(model_config: ModelConfig, llm_args: Optio...; -594,21 +620,21 @@ def _megamoe_refused(model_config: ModelConfig, llm_args:...; symbols: dep_refused, megamoe_combine_format, _megamoe_refused
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_megamoe_config.py` modified +23/-4 (27 lines); hunks: -40,8 +40,9; -224,10 +225,28 @@ def test_the_fused_shared_expert_follows_the_engine_switch...; symbols: deployment, test_the_fused_shared_expert_follows_the_engine_switch_and_its_conditions, test_target_combine_controls_shared_expert_fusion
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py` modified +15/-2 (17 lines); hunks: -283,6 +283,12 @@ def _sm120_vision_config():; -407,8 +413,14 @@ def _sm120_vision_config():; symbols: _sm120_vision_config, test_routing
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` modified +5/-4 (9 lines); hunks: -39,6 +39,7; -73,9 +74,6; symbols: resolve_megamoe_config
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/megamoe.py` modified +5/-4 (9 lines); hunks: -39,6 +39,7; -76,9 +77,6; symbols: resolve_megamoe_config
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/cute_dsl_megamoe_nvfp4.py` modified +5/-4 (9 lines); hunks: -13,8 +13,9; -96,8 +97,8 @@ class CuteDslMegaMoeNvfp4(OpWrapper):; symbols: _swiglu, CuteDslMegaMoeNvfp4
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__dep/test_accuracy.py` modified +1/-2 (3 lines); hunks: -24,12 +24,11

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py
@@ -559,10 +559,36 @@ def dep_refused(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = No
+def megamoe_combine_format(
+    model_config: ModelConfig, cfg, llm_args: Optional[TorchLlmArgs] = None
+) -> str:
+    from tensorrt_llm._torch.model_config import resolve_megamoe_combine_format
+    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
+    from tensorrt_llm._torch.moe.core.mega_moe.workspace import SUPPORTED_COMBINE_FORMATS
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_megamoe_config.py
@@ -40,8 +40,9 @@
-def deployment(request):
+def deployment(request, monkeypatch):
+    monkeypatch.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
@@ -224,10 +225,28 @@ def test_the_fused_shared_expert_follows_the_engine_switch_and_its_conditions(mo
-    # the combine wire format is the production one (bf16, which the fused shared expert needs); no environment switch
+@pytest.mark.parametrize("path", ["dep", "default.attention_dp"])
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py
@@ -283,6 +283,12 @@ def _sm120_vision_config():
```

### PR #23932 - [None][perf] DSpark SM103: add Draft MoE fusion, M568 prologue and K=8 multistep graph

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23932
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/step_hooks.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`；关联提交 `edcc1b2a6ad5`
- 自动提取（不是人工审计）: GitHub files API，36 个文件，+2812/-88，可读补丁 3586 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py` modified +32/-0 (32 lines); hunks: -8,6 +8,7; -36,6 +37,31; symbols: _clear_multistep_env, test_multistep_requires_opted_in_embedded_dspark, test_hooks_are_the_builtin_models, test_builtin_native_generation_admission_defaults_off
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/step_hooks.py` modified +17/-0 (17 lines); hunks: -26,6 +26,8; -42,4 +44,19; symbols: step_hooks
- `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +34/-0 (34 lines); hunks: -879,6 +879,40 @@ def test_v41_stage_collapses_with_previous_not_current_mix(...; symbols: test_v41_stage_collapses_with_previous_not_current_mix, test_v41_deferred_head_selects_residual_store_by_architecture, test_v41_attention_query_has_no_per_head_rmsnorm

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_step_hooks.py
@@ -8,6 +8,7 @@
+from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
@@ -36,6 +37,31 @@
+@pytest.fixture(autouse=True)
+def _clear_multistep_env(monkeypatch):
+    monkeypatch.delenv("TRTLLM_DSPARK_MULTISTEP_GRAPH", raising=False)
+def test_multistep_requires_opted_in_embedded_dspark(monkeypatch):
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/step_hooks.py
@@ -26,6 +26,8 @@
+from tensorrt_llm._utils import env_switch, get_sm_version
+from tensorrt_llm.logger import logger
@@ -42,4 +44,19 @@
+    # Multi-step replay trades scheduling flexibility for fewer host launches.
+    # Keep it off by default. Enable it for dedicated single-request decode.
+    if (
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -879,6 +879,40 @@ def test_v41_stage_collapses_with_previous_not_current_mix(monkeypatch, batched)
```

### PR #23337 - [https://nvbugs/7191571][fix] Initialize TRTLLM-Gen MoE route-map padding slots to -1

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23337
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`；关联提交 `7ff0010b0ac3`
- 自动提取（不是人工审计）: GitHub files API，29 个文件，+1188/-80，可读补丁 1863 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py` modified +8/-0 (8 lines); hunks: -127,6 +127,9 @@ def _assert_trtllm_gen_layout(ids: torch.Tensor, tables: tor...; -228,6 +231,11 @@ def _assert_same_tables(got, want, ids, top_k, local_start,...; symbols: _assert_trtllm_gen_layout, _clustered_inputs, _assert_same_tables
- `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/csrc/glmMoeFusedRouter.cu` modified +11/-3 (14 lines); hunks: -415,8 +415,11 @@ __global__ void __launch_bounds__(kNumThreads, 1) routingFu...; -909,9 +912,14 @@ __device__ __forceinline__ void routingClusterTail(FusedRou...
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/csrc/fp8BlockScaleMoeFront.cu` modified +7/-1 (8 lines); hunks: -271,7 +271,8 @@ __global__ void __launch_bounds__(kNumThreads) moeFrontKerne...; -282,6 +283,11 @@ __global__ void __launch_bounds__(kNumThreads) moeFrontKern...
- `tensorrt_llm/_torch/moe/fused_moe/trtllm_gen/decode_front.py` modified +144/-15 (159 lines); hunks: -321,6 +321,7 @@ def _route_tables_kernel(; -363,6 +364,7 @@ def _route_tables_kernel(; symbols: _route_tables_kernel, _route_token, __call__
- `tensorrt_llm/_torch/moe/fused_moe/trtllm_gen/decode_moe.py` modified +39/-23 (62 lines); hunks: -240,6 +240,44 @@ def takes_engine(; -271,29 +309,7 @@ def engine_routes(; symbols: takes_engine, backend_takes_engine, engine_routes, select
- `tensorrt_llm/_torch/kernels/blackwell/moe_route_front.py` modified +20/-3 (23 lines); hunks: -455,7 +455,8 @@ class MoeRouteFrontKernel:; -497,8 +498,8 @@ class MoeRouteFrontKernel:; symbols: MoeRouteFrontKernel, supports, __init__
- `cpp/tensorrt_llm/kernels/moe/trtllmGen/routing/RoutingKernel.h` modified +17/-2 (19 lines); hunks: -58,8 +58,8 @@ struct DataBase; -402,6 +402,21 @@ void launchSmallTokenBlockKernel(Data const& data, uint32_t...
- `tensorrt_llm/_torch/kernels/blackwell/moe_decode_front.py` modified +19/-0 (19 lines); hunks: -659,7 +659,14 @@ def __init__(; -690,6 +697,7 @@ def __init__(; symbols: __init__, _tables_warp, _quant_cta

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py
@@ -127,6 +127,9 @@ def _assert_trtllm_gen_layout(ids: torch.Tensor, tables: torch.Tensor):
+        for c in range(num_ctas):
+            pad = p2t[t, limits[c] : (c + 1) * tile]
+            assert pad.numel() == 0 or torch.all(pad == -1)
@@ -228,6 +231,11 @@ def _assert_same_tables(got, want, ids, top_k, local_start, routing_tiles):
+            limits = tables[t, 3, :num_ctas].cpu().tolist()
+            p2t_cpu = tables[t, 1].cpu()
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/csrc/glmMoeFusedRouter.cu
@@ -415,8 +415,11 @@ __global__ void __launch_bounds__(kNumThreads, 1) routingFusedRouterKernel(Fused
+            int32_t const mnLimit1 = tileRows(rank + 1);
+            int32_t const mnLimit2 = tileRows(rank) + count;
-            params.mPtrCtaIdxXyToMnLimit[rank] = min(tileRows(rank + 1), tileRows(rank) + count);
+            params.mPtrCtaIdxXyToMnLimit[rank] = min(mnLimit1, mnLimit2);
+            fillPermutedIdxPadding(params.mPtrPermutedIdxToTokenIdx, mnLimit2, mnLimit1);
@@ -909,9 +912,14 @@ __device__ __forceinline__ void routingClusterTail(FusedRouterParams const& p, u
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/csrc/fp8BlockScaleMoeFront.cu
@@ -271,7 +271,8 @@ __global__ void __launch_bounds__(kNumThreads) moeFrontKernel(Data params, int32
```

### PR #24277 - [None][perf] Engram SM103: add O(1) ring token history and relaxed-spin posted-flag MNNVL exchange

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24277
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `5e42406c7bd1`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+797/-180，可读补丁 1689 行。

- `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +174/-1 (175 lines); hunks: -9,11 +9,12; -30,6 +31,7; symbols: _hash_provider, test_ep2_engram_p2p_and_adp_v256, _check_engram_ranks, _supports_engram_fabric
- `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +6/-1 (7 lines); hunks: -3750,7 +3750,12 @@ def __init__(; symbols: __init__
- `tensorrt_llm/_torch/kernels/blackwell/engram/decode_hash.py` modified +154/-66 (220 lines); hunks: -17,15 +17,48; -92,16 +125,11 @@ def kernel(; symbols: _load_history, _store_history, EngramDecodeHashKernel, kernel
- `tensorrt_llm/_torch/modules/engram/engram.py` modified +128/-26 (154 lines); hunks: -42,6 +42,7; -68,9 +69,6; symbols: EngramHashProvider, __init__, for_model
- `cpp/tensorrt_llm/kernels/engramKernels/engramZeroKernels.cu` modified +52/-38 (90 lines); hunks: -53,6 +53,44 @@ __device__ __forceinline__ uint32_t prevAdpEpoch(uint32_t sta...; -207,7 +245,8 @@ __launch_bounds__(kNumThreads, 1) __global__ void adpOwnerPu...
- `tensorrt_llm/_torch/modules/engram/functional.py` modified +37/-13 (50 lines); hunks: -376,41 +376,65 @@ def _history_scatter_kernel(; -422,7 +446,7 @@ def engram_history_scatter(; symbols: _history_scatter_kernel, engram_history_scatter
- `tensorrt_llm/_torch/custom_ops/cpp_custom_ops.py` modified +28/-9 (37 lines); hunks: -553,17 +553,35 @@ def _(h0: torch.Tensor,; -575,7 +593,8 @@ def _(state: torch.Tensor,; symbols: _
- `cpp/tensorrt_llm/thop/engramOp.cpp` modified +10/-6 (16 lines); hunks: -43,7 +43,7 @@ bool engramSm103Supported(); -104,6 +104,7 @@ void engramAdpHashExchange(at::Tensor const& h0, at::Tensor...

```diff
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -9,11 +9,12 @@
+import traceback
-from unittest.mock import patch
+from unittest.mock import MagicMock, patch
@@ -30,6 +31,7 @@
+from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport
@@ -114,6 +116,7 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -3750,7 +3750,12 @@ def __init__(
-            self.engram_hash_provider = EngramHashProvider(engram_config)
+            self.engram_hash_provider = EngramHashProvider.for_model(
+                engram_config,
+                attention_dp=model_config.mapping.enable_attention_dp,
+                max_num_tokens=model_config.max_num_tokens or 0,
+                max_seq_len=model_config.max_seq_len,
diff -- tensorrt_llm/_torch/kernels/blackwell/engram/decode_hash.py
@@ -17,15 +17,48 @@
```

### PR #24286 - [None][perf] Engram SM103: add 1D-TMA FP4Fold, LL kernel, l0_post_attn W_KV gate and side_hash fence

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24286
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `e4c9d72d2e1f`
- 自动提取（不是人工审计）: GitHub files API，13 个文件，+982/-76，可读补丁 1525 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +125/-12 (137 lines); hunks: -411,6 +411,14 @@ class _AttentionDPEngramEmbeddings:; -1301,6 +1309,7 @@ class DeepseekV41DecoderLayer(DeepseekV4DecoderLayer):; symbols: _AttentionDPEngramEmbeddings, DeepseekV41DecoderLayer, _make_mhc, forward

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -411,6 +411,14 @@ class _AttentionDPEngramEmbeddings:
+# Native attention DP, measured with TP8/EP8 on eight GB300s. Each lookup
+# starts at the listed layer and projects just after the preceding attention.
+_ENGRAM_ADP_SCHEDULE = {1: 0, 14: 6}
+_ENGRAM_ADP_MIN_ROWS = 24
+_ENGRAM_ADP_HASH_MAX_ROWS = 192
+_ENGRAM_ADP_MAX_ROWS = 512
```

### PR #22579 - [None][perf] Faster checkpoint loading: node-aware read-ahead and faster weight copies

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22579
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `990156391a29`
- 自动提取（不是人工审计）: GitHub files API，30 个文件，+1083/-207，可读补丁 2106 行。

- `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +63/-0 (63 lines); hunks: -25,6 +25,7; -48,6 +49,7; symbols: items, _is_mapped_from, test_context_only_load_maps_retained_tensors_and_reads_no_decoder_tensor, RecordedSlice
- `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py` modified +202/-34 (236 lines); hunks: -12,10 +12,12; -31,7 +33,12; symbols: _first_layer, _gc_paused, _rank_read_set, _node_read_extents
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/weights.py` modified +5/-15 (20 lines); hunks: -31,9 +31,9; -1230,21 +1230,13 @@ def checkpoint_key(key: str) -> str:; symbols: checkpoint_key, drop_file_pages, load_expert_file, load_split_file_expert
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix8_moeep8/weights.py` modified +5/-15 (20 lines); hunks: -31,9 +31,9; -983,21 +983,13 @@ def checkpoint_key(key: str) -> str:; symbols: checkpoint_key, drop_file_pages, load_expert_file, load_split_file_expert
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix8_moetp2ep4/weights.py` modified +5/-15 (20 lines); hunks: -31,9 +31,9; -983,21 +983,13 @@ def checkpoint_key(key: str) -> str:; symbols: checkpoint_key, drop_file_pages, load_expert_file, load_split_file_expert
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__tp1/weights.py` modified +5/-15 (20 lines); hunks: -28,9 +28,9; -931,21 +931,13 @@ def checkpoint_key(key: str) -> str:; symbols: checkpoint_key, drop_file_pages, load_expert_file, load_split_file_expert
- `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py` modified +12/-4 (16 lines); hunks: -119,10 +119,18 @@ def filter_prefix(self, prefix: str) -> Dict[str, Any]:; symbols: filter_prefix, _keys_with_prefix_locked
- `tensorrt_llm/_torch/models/checkpoints/hf/rank_striped_read_ahead.py` modified +6/-6 (12 lines); hunks: -81,20 +81,20 @@ def distribute_worker_budget(local_size: int) -> tuple[int,...; symbols: distribute_worker_budget, build_local_plan

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -25,6 +25,7 @@
+from safetensors.torch import save_file
@@ -48,6 +49,7 @@
+from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
@@ -1521,6 +1523,67 @@ def items(self):
+def _is_mapped_from(tensor: torch.Tensor, path: Path) -> bool:
+    """Whether the memory of `tensor` is in a mapping of the file `path`."""
diff -- tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py
@@ -12,10 +12,12 @@
+import gc
+import re
@@ -31,7 +33,12 @@
-from tensorrt_llm._torch.mmap_utils import populate_file_pages
+from tensorrt_llm._torch.mmap_utils import (SafetensorsPreader,
+                                            populate_file_pages,
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/weights.py
@@ -31,9 +31,9 @@
```

### PR #24431 - [None][fix] Resolve Pyrefly diagnostics in production Python code

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24431
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py`；关联提交 `e47847e670ca`
- 自动提取（不是人工审计）: GitHub files API，281 个文件，+3095/-1319，可读补丁 11841 行。

- `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -1340,7 +1340,7 @@ def __init__(; symbols: __init__
- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-1 (2 lines); hunks: -2709,7 +2709,7 @@ def _precompute_engram_exchange(; symbols: _precompute_engram_exchange
- `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +9/-2 (11 lines); hunks: -7,6 +7,7; -22,6 +23,12; symbols: _DraftMetadataHostBuffer, DSparkCopySite, __init__, _prepare_page_tables

```diff
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -1340,7 +1340,7 @@ def __init__(
-        self.text_config = text_config
+        self.text_config: DeepseekV41TextConfig = text_config
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -2709,7 +2709,7 @@ def _precompute_engram_exchange(
-        engram = self.layers[layer_id].engram
+        engram: DeepseekV41Engram = self.layers[layer_id].engram
diff -- tensorrt_llm/_torch/speculative/dspark_v41.py
@@ -7,6 +7,7 @@
+from typing_extensions import NotRequired, TypedDict
@@ -22,6 +23,12 @@
+class _DraftMetadataHostBuffer(TypedDict):
+    event: torch.cuda.Event
+    indices: NotRequired[torch.Tensor]
+    values: NotRequired[torch.Tensor]
```

### PR #24533 - [TRTLLM-18423][refactor] Share the EPLB engine across Modeling V1 and V2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24533
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_placement.py`；关联提交 `f38adbfdbcaf`
- 自动提取（不是人工审计）: GitHub files API，43 个文件，+2891/-2042，可读补丁 6112 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_placement.py` modified +1/-1 (2 lines); hunks: -47,7 +47,7; symbols: megamoe_placement_controller

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/moe/megamoe_placement.py
@@ -47,7 +47,7 @@
-    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import get_moe_load_balancer
+    from tensorrt_llm._torch.moe.core.eplb import get_moe_load_balancer
```

### PR #24278 - [None][feat] Engram: support opt-in GEN-to-CTX read-only Host Engram MNNVL Fabric sharing

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24278
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py`；关联提交 `751e8859db5f`
- 自动提取（不是人工审计）: GitHub files API，18 个文件，+1787/-72，可读补丁 2359 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +28/-5 (33 lines); hunks: -26,7 +26,12; -67,6 +72,7; symbols: _engram_table_share_key, DeepseekV41Engram, __init__, _make_multi_head_embedding
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py` modified +5/-0 (5 lines); hunks: -254,6 +254,11 @@ def _sm120_vision_config():; symbols: _sm120_vision_config
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py` modified +2/-0 (2 lines); hunks: -94,6 +94,8 @@ def route(; symbols: route
- `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +2/-0 (2 lines); hunks: -47,6 +47,8 @@ class DeepseekV41ForConditionalGeneration(MultimodalModelMixin...; symbols: DeepseekV41ForConditionalGeneration

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -26,7 +26,12 @@
-from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, mpi_disabled
+from tensorrt_llm._utils import (
+    get_sm_version,
+    is_blackwell_datacenter,
+    mpi_disabled,
+    normalize_disagg_role,
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py
@@ -254,6 +254,11 @@ def _sm120_vision_config():
+    _case("empty-engram-config", "dep2", args=dict(engram_config={})),
+    _case("engram-fabric-context", "dep2", "engram_config.fabric_sharing",
+          args=dict(engram_config=dict(fabric_sharing=dict(role="ctx_import", directory="/shared/run")))),
+    _case("engram-fabric-generation", "dep8", "engram_config.fabric_sharing",
+          args=dict(engram_config=dict(fabric_sharing=dict(role="gen_export", directory="/shared/run")))),
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py
@@ -94,6 +94,8 @@ def route(
+    if llm_args.engram_config is not None and llm_args.engram_config.fabric_sharing is not None:
```

### PR #23754 - [None][fix] Reuse MpiPoolSession worker options via create_mpi_pool_executor

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23754
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `c137f5f888a7`
- 自动提取（不是人工审计）: GitHub files API，33 个文件，+718/-173，可读补丁 1603 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py` modified +2/-2 (4 lines); hunks: -27,7 +27,6; -41,6 +40,7; symbols: test_megamoe_e2e
- `tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py` modified +2/-1 (3 lines); hunks: -28,6 +28,7; -92,7 +93,7 @@ def parallel_moe_executor(; symbols: parallel_moe_executor
- `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +3/-2 (5 lines); hunks: -38,6 +38,7; -398,7 +399,7 @@ def test_attention_dp_engram(world_size: int, num_heads: int...; symbols: test_attention_dp_engram, test_ep2_engram_p2p_and_adp_v256
- `tensorrt_llm/executor/mpi_session.py` modified +112/-67 (179 lines); hunks: -11,13 +11,15; -28,18 +30,16; symbols: _is_forwarded_env, _mpi_pool_worker_options, create_mpi_pool_executor, MPINodeState

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_megamoe_layer.py
@@ -27,7 +27,6 @@
-from mpi4py.futures import MPIPoolExecutor
@@ -41,6 +40,7 @@
+from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor
@@ -925,7 +925,7 @@ def test_megamoe_e2e(worker) -> None:
-        with MPIPoolExecutor(
+        with create_mpi_pool_executor(
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py
@@ -28,6 +28,7 @@
+from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor
@@ -92,7 +93,7 @@ def parallel_moe_executor(
-    with MPIPoolExecutor(
+    with create_mpi_pool_executor(
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -38,6 +38,7 @@
+from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor
@@ -398,7 +399,7 @@ def test_attention_dp_engram(world_size: int, num_heads: int, mxfp4: bool) -> No
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
